package com.facefusion.mobile

import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Decodes a video clip frame-by-frame, runs the swap/edit/lip-sync pipeline on upright BGR
 * frames, re-encodes to H.264 MP4, and preserves or transcodes the audio track.
 */
class VideoSwapper(
    private val outputFps: Int = 0,
    private val outputMaxShortEdge: Int = 0,
    private val trimStartUs: Long = 0L,
    private val trimEndUs: Long = Long.MAX_VALUE,
    private val onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    private val onFrame: (bgr: ByteArray, w: Int, h: Int) -> Unit = { _, _, _ -> },
    private val onLog: (String) -> Unit = {},
    private val isCancelled: () -> Boolean = { false },
    private val trackPeriod: Int = 0,
    private val lipSync: Boolean = false,
    private val voicePath: String? = null,
    private val voiceTrimStartUs: Long = 0L,
    private val voiceTrimEndUs: Long = Long.MAX_VALUE,
) {

    private var encTrack = -1

    fun swap(inputPath: String, outputPath: String): Result<String> = runCatching {
        val voicePath = if (lipSync) voicePath else null
        val extractor = MediaExtractor().apply { setDataSource(inputPath) }
        var videoTrack = -1
        var audioTrack = -1
        var format: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val f = extractor.getTrackFormat(i)
            val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
            if (mime.startsWith("video/") && videoTrack < 0) {
                videoTrack = i
                format = f
            } else if (mime.startsWith("audio/") && audioTrack < 0) {
                audioTrack = i
            }
        }
        val vf = format ?: error("no video track in $inputPath")

        var audioExtractor = extractor
        if (voicePath != null) {
            val ve = MediaExtractor().apply { setDataSource(voicePath) }
            var vTrack = -1
            for (i in 0 until ve.trackCount) {
                if (ve.getTrackFormat(i).getString(MediaFormat.KEY_MIME)
                        ?.startsWith("audio/") == true
                ) {
                    vTrack = i
                    break
                }
            }
            if (vTrack >= 0) {
                audioTrack = vTrack
                audioExtractor = ve
            } else {
                ve.release()
            }
        }

        val width = vf.getInteger(MediaFormat.KEY_WIDTH)
        val height = vf.getInteger(MediaFormat.KEY_HEIGHT)

        val rotation = when {
            vf.containsKey(MediaFormat.KEY_ROTATION) -> vf.getInteger(MediaFormat.KEY_ROTATION)
            else -> runCatching {
                val r = MediaMetadataRetriever().apply { setDataSource(inputPath) }
                val d = r.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION
                )?.toIntOrNull() ?: 0
                r.release()
                d
            }.getOrDefault(0)
        }.let { ((it % 360) + 360) % 360 }

        val uprightW = if (rotation == 90 || rotation == 270) height else width
        val uprightH = if (rotation == 90 || rotation == 270) width else height

        val inFps = if (vf.containsKey(MediaFormat.KEY_FRAME_RATE)) {
            vf.getInteger(MediaFormat.KEY_FRAME_RATE)
        } else {
            30
        }
        val fps = if (outputFps in 1..inFps) outputFps else inFps
        val spanUs = (if (trimEndUs == Long.MAX_VALUE) durationUs(vf) else trimEndUs) - trimStartUs
        val expected = ((spanUs / 1_000_000.0) * fps).toInt().coerceAtLeast(1)

        val shortEdge = minOf(uprightW, uprightH)
        val vcaps = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC).let {
            try {
                it.codecInfo.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
                    .videoCapabilities
            } finally {
                it.release()
            }
        }

        fun outAt(s: Int): Pair<Int, Int> =
            if (s >= shortEdge) {
                uprightW to uprightH
            } else {
                ((uprightW.toLong() * s / shortEdge).toInt() and 1.inv()) to
                    ((uprightH.toLong() * s / shortEdge).toInt() and 1.inv())
            }

        fun encAt(o: Pair<Int, Int>): Pair<Int, Int> =
            (o.first / vcaps.widthAlignment * vcaps.widthAlignment) to
                (o.second / vcaps.heightAlignment * vcaps.heightAlignment)

        fun takes(s: Int): Boolean {
            val (w, h) = encAt(outAt(s))
            return w >= vcaps.supportedWidths.lower && h >= vcaps.supportedHeights.lower &&
                runCatching { vcaps.areSizeAndRateSupported(w, h, fps.toDouble()) }
                    .getOrDefault(false)
        }

        val wanted = if (outputMaxShortEdge in 1 until shortEdge) outputMaxShortEdge else shortEdge
        val sizeStep = maxOf(vcaps.widthAlignment, vcaps.heightAlignment, 2)
        var shortOut = wanted
        while (shortOut >= sizeStep && !takes(shortOut)) shortOut -= sizeStep
        if (shortOut < sizeStep) {
            error(
                "this device's video encoder cannot take ${uprightW}x$uprightH at " +
                    "${fps}fps -- it accepts ${vcaps.supportedWidths} by ${vcaps.supportedHeights}"
            )
        }
        val capped = shortOut < shortEdge
        val (outW, outH) = outAt(shortOut)
        val (encW, encH) = encAt(outW to outH)
        if (shortOut < wanted) {
            val (wantW, wantH) = outAt(wanted)
            onLog("encoder will not encode ${wantW}x$wantH: output is ${outW}x$outH")
        } else if (capped) {
            onLog("output capped to ${outW}x$outH from ${uprightW}x$uprightH")
        }
        if (encW != outW || encH != outH) {
            onLog(
                "encoder wants multiples of ${vcaps.widthAlignment}x" +
                    "${vcaps.heightAlignment}: cropping ${outW}x$outH to ${encW}x$encH"
            )
        }

        NativePipe.setTrackPeriod(trackPeriod)
        if (trackPeriod > 0) onLog("fast video: re-detecting every $trackPeriod frames")
        onLog(
            "${width}x$height @ ${inFps}fps" +
                (if (rotation != 0) " rot $rotation -> ${outW}x$outH" else "") +
                (if (fps != inFps) " -> ${fps}fps" else "") + ", ~$expected frames"
        )

        var syncing = false
        if (lipSync && NativePipe.hasLipSyncer()) {
            val pcm = if (voicePath != null) {
                AudioDecoder.decode(voicePath, voiceTrimStartUs, voiceTrimEndUs)
            } else {
                AudioDecoder.decode(inputPath, trimStartUs, trimEndUs)
            }
            when {
                pcm == null || pcm.frames == 0 ->
                    onLog("lip sync: no audio track, skipping")
                !NativePipe.setAudio(pcm.samples, pcm.channels, pcm.sampleRate, fps.toDouble()) ->
                    onLog("lip sync: ${NativePipe.lastError()}, skipping")
                else -> {
                    syncing = true
                    onLog(
                        "lip sync: %.1fs of audio at %d Hz, %d windows"
                            .format(pcm.seconds, pcm.sampleRate, NativePipe.melWindowTotal())
                    )
                }
            }
        } else if (lipSync) {
            onLog("lip sync: unavailable, skipping")
        }

        extractor.selectTrack(videoTrack)
        if (trimStartUs > 0) extractor.seekTo(trimStartUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

        val decoder = MediaCodec.createDecoderByType(vf.getString(MediaFormat.KEY_MIME)!!)
        vf.setInteger(
            MediaFormat.KEY_COLOR_FORMAT,
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
        )
        decoder.configure(vf, null, null, 0)
        decoder.start()

        val encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        val bitrate = (encW.toLong() * encH * fps / 4L)
            .coerceIn(64_000L, Int.MAX_VALUE.toLong()).toInt()
            .coerceIn(vcaps.bitrateRange.lower, vcaps.bitrateRange.upper)
        val encFormat = MediaFormat.createVideoFormat(
            MediaFormat.MIMETYPE_VIDEO_AVC, encW, encH
        ).apply {
            setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
        }
        runCatching {
            encoder.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            encoder.start()
        }.onFailure { e ->
            val name = runCatching { encoder.codecInfo.name }.getOrDefault("encoder")
            encoder.release()
            decoder.stop()
            decoder.release()
            error(
                codecWhy(
                    e,
                    "$name refused ${encW}x$encH @ ${fps}fps, ${bitrate / 1000} kbps"
                )
            )
        }

        val runStartMs = System.currentTimeMillis()
        val muxer = MediaMuxer(outputPath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var muxAudio = -1
        var muxing = false
        var muxerStarted = false
        try {
            val copyStartUs = if (voicePath != null) voiceTrimStartUs else trimStartUs
            val copyEndUs = if (voicePath != null) {
                minOf(voiceTrimEndUs, voiceTrimStartUs + spanUs)
            } else {
                trimEndUs
            }
            var aacPackets: List<AacPacket>? = null
            val addTracks: (MediaFormat) -> Int = { fmt ->
                val v = muxer.addTrack(fmt)
                if (audioTrack >= 0) {
                    val af = audioExtractor.getTrackFormat(audioTrack)
                    val amime = af.getString(MediaFormat.KEY_MIME) ?: "?"
                    muxAudio = runCatching { muxer.addTrack(af) }.getOrElse {
                        val t = runCatching {
                            transcodeToAac(voicePath ?: inputPath, copyStartUs, copyEndUs)
                        }.getOrNull()
                        if (t == null) {
                            onLog("audio: MP4 will not carry $amime and it would not transcode, writing video only")
                            -1
                        } else {
                            runCatching { muxer.addTrack(t.first) }.getOrElse {
                                onLog("audio: $amime transcoded but the AAC track was refused too, writing video only")
                                -1
                            }.also { ix ->
                                if (ix >= 0) {
                                    aacPackets = t.second
                                    onLog("audio: MP4 will not carry $amime -- transcoded to AAC")
                                }
                            }
                        }
                    }
                }
                muxer.start()
                muxerStarted = true
                v
            }

            val info = MediaCodec.BufferInfo()
            var sawInputEOS = false
            var sawDecodeEOS = false
            var swapped = 0
            NativePipe.resetStats()
            var cancelled = false
            var lastSlot = -1L

            while (!sawDecodeEOS) {
                if (isCancelled()) {
                    onLog("cancelled after $swapped frames -- keeping them")
                    cancelled = true
                    signalEncoderEOS(encoder)
                    sawInputEOS = true
                    sawDecodeEOS = true
                    break
                }
                if (!sawInputEOS) {
                    val inIx = decoder.dequeueInputBuffer(10_000)
                    if (inIx >= 0) {
                        val inBuf = decoder.getInputBuffer(inIx)
                        if (inBuf == null) {
                            decoder.queueInputBuffer(
                                inIx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            sawInputEOS = true
                        } else {
                            val n = extractor.readSampleData(inBuf, 0)
                            val pts = extractor.sampleTime
                            if (n < 0 || pts > trimEndUs) {
                                decoder.queueInputBuffer(
                                    inIx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                )
                                sawInputEOS = true
                            } else {
                                decoder.queueInputBuffer(inIx, 0, n, pts, 0)
                                extractor.advance()
                            }
                        }
                    }
                }
                val outIx = decoder.dequeueOutputBuffer(info, 10_000)
                if (outIx >= 0) {
                    val pts = info.presentationTimeUs
                    var inRange = info.size > 0 && pts >= trimStartUs && pts <= trimEndUs
                    if (inRange && fps != inFps) {
                        val slot = ((pts - trimStartUs) * fps) / 1_000_000L
                        if (slot <= lastSlot) inRange = false else lastSlot = slot
                    }
                    if (inRange) {
                        val image = runCatching { decoder.getOutputImage(outIx) }.getOrNull()
                        if (image != null) {
                            val decoded = try {
                                imageToBgr(image, width, height)
                            } finally {
                                image.close()
                            }
                            val upright = if (rotation == 0) decoded
                            else NativePipe.rotateBgr(decoded, width, height, rotation)
                            val bgr = if (!capped) {
                                upright
                            } else {
                                NativePipe.resizeBgr(upright, uprightW, uprightH, outW, outH)
                                    ?: error("resize to ${outW}x$outH failed")
                            }
                            val faces = NativePipe.processFrameAt(
                                bgr, outW, outH, if (syncing) swapped else -1
                            )
                            if (faces < 0) error("pipeline: ${NativePipe.lastError()}")
                            onFrame(bgr, outW, outH)
                            feedEncoder(
                                encoder,
                                cropBgr(bgr, outW, outH, encW, encH),
                                encW,
                                encH,
                                pts - trimStartUs
                            )
                            swapped++
                            onProgress(swapped, expected)
                        }
                    }
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    decoder.releaseOutputBuffer(outIx, false)
                    if (eos) {
                        sawDecodeEOS = true
                        signalEncoderEOS(encoder)
                    }
                }
                muxing = drainEncoder(encoder, muxer, muxing, addTracks = addTracks)
            }
            var flushed = false
            var flushIters = 0
            while (!flushed && flushIters < 200) {
                flushIters++
                muxing = drainEncoder(encoder, muxer, muxing, addTracks = addTracks) { flushed = true }
            }

            if (!muxing) {
                File(outputPath).delete()
                error(if (cancelled) "cancelled before any frame was written" else "no frames encoded")
            }

            val pending = aacPackets
            if (audioTrack >= 0 && muxAudio >= 0 && pending != null) {
                runCatching {
                    val ai = MediaCodec.BufferInfo()
                    for (p in pending) {
                        ai.offset = 0
                        ai.size = p.bytes.size
                        ai.presentationTimeUs = p.ptsUs
                        ai.flags = MediaCodec.BUFFER_FLAG_KEY_FRAME
                        muxer.writeSampleData(muxAudio, ByteBuffer.wrap(p.bytes), ai)
                    }
                    onLog(
                        "audio: ${pending.size} AAC packets written" +
                            (if (voicePath != null) " (from the voice track)" else "")
                    )
                }.onFailure {
                    onLog("audio: writing the transcode failed (${it.javaClass.simpleName}), video kept")
                }
            } else if (audioTrack >= 0 && muxAudio >= 0) {
                runCatching {
                    val ae = MediaExtractor().apply {
                        setDataSource(voicePath ?: inputPath)
                        selectTrack(audioTrack)
                    }
                    try {
                        if (copyStartUs > 0) {
                            ae.seekTo(copyStartUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                        }
                        val buf = ByteBuffer.allocate(512 * 1024)
                        val ai = MediaCodec.BufferInfo()
                        var copied = 0
                        while (true) {
                            val n = ae.readSampleData(buf, 0)
                            val pts = ae.sampleTime
                            if (n < 0 || pts > copyEndUs) break
                            if (pts >= copyStartUs) {
                                ai.offset = 0
                                ai.size = n
                                ai.presentationTimeUs = pts - copyStartUs
                                ai.flags = if (ae.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) {
                                    MediaCodec.BUFFER_FLAG_KEY_FRAME
                                } else {
                                    0
                                }
                                muxer.writeSampleData(muxAudio, buf, ai)
                                copied++
                            }
                            ae.advance()
                        }
                        onLog(
                            "audio: $copied packets copied" +
                                (if (voicePath != null) " (from the voice track)" else "")
                        )
                    } finally {
                        ae.release()
                    }
                }.onFailure {
                    onLog("audio: copy-through failed (${it.javaClass.simpleName}), video kept")
                }
            }

            onLog(
                (if (cancelled) "partial: " else "") +
                    "wrote ${File(outputPath).length() / 1024} KB, $swapped frames"
            )
            val elapsedMs = System.currentTimeMillis() - runStartMs
            if (swapped > 0 && elapsedMs > 0) {
                onLog(
                    "%.1f fps  (%.1f ms/frame, %d frames in %.1fs)"
                        .format(swapped * 1000.0 / elapsedMs, elapsedMs.toDouble() / swapped, swapped, elapsedMs / 1000.0)
                )
            }
            NativePipe.stageMillis().takeIf { it.isNotEmpty() }?.let(onLog)
            outputPath
        } finally {
            runCatching { decoder.stop() }
            runCatching { decoder.release() }
            runCatching { encoder.stop() }
            runCatching { encoder.release() }
            if (muxerStarted) runCatching { muxer.stop() }
            runCatching { muxer.release() }
            runCatching { extractor.release() }
            if (audioExtractor !== extractor) runCatching { audioExtractor.release() }
            NativePipe.setTrackPeriod(0)
        }
    }

    internal class AacPacket(val bytes: ByteArray, val ptsUs: Long)

    internal fun transcodeToAac(
        path: String,
        startUs: Long,
        endUs: Long,
    ): Pair<MediaFormat, List<AacPacket>>? {
        val pcm = AudioDecoder.decode(path, startUs, endUs) ?: return null
        if (pcm.samples.isEmpty() || pcm.channels < 1) return null

        val fmt = MediaFormat.createAudioFormat(
            MediaFormat.MIMETYPE_AUDIO_AAC, pcm.sampleRate, pcm.channels
        ).apply {
            setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
            setInteger(MediaFormat.KEY_BIT_RATE, 128_000)
            setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 64 * 1024)
        }
        val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
        try {
            enc.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            enc.start()

            val packets = ArrayList<AacPacket>()
            var outFormat: MediaFormat? = null
            val info = MediaCodec.BufferInfo()
            var ix = 0
            var fed = false
            while (true) {
                if (!fed) {
                    val inIx = enc.dequeueInputBuffer(10_000)
                    if (inIx >= 0) {
                        val ib = enc.getInputBuffer(inIx)!!
                        ib.clear()
                        ib.order(ByteOrder.nativeOrder())
                        val room = ib.capacity() / 2
                        val n = minOf(room, pcm.samples.size - ix)
                        val ptsUs = ix.toLong() * 1_000_000L / (pcm.sampleRate.toLong() * pcm.channels)
                        if (n <= 0) {
                            enc.queueInputBuffer(
                                inIx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            fed = true
                        } else {
                            ib.asShortBuffer().put(pcm.samples, ix, n)
                            enc.queueInputBuffer(inIx, 0, n * 2, ptsUs, 0)
                            ix += n
                        }
                    }
                }
                val oIx = enc.dequeueOutputBuffer(info, 10_000)
                if (oIx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    outFormat = enc.outputFormat
                } else if (oIx >= 0) {
                    if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) {
                        val ob = enc.getOutputBuffer(oIx)!!
                        val arr = ByteArray(info.size)
                        ob.position(info.offset)
                        ob.get(arr)
                        packets.add(AacPacket(arr, info.presentationTimeUs))
                    }
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    enc.releaseOutputBuffer(oIx, false)
                    if (eos) break
                }
            }
            val f = outFormat
            return if (f != null && packets.isNotEmpty()) f to packets else null
        } catch (_: Throwable) {
            return null
        } finally {
            runCatching { enc.stop() }
            enc.release()
        }
    }

    private fun drainEncoder(
        encoder: MediaCodec,
        muxer: MediaMuxer,
        started: Boolean,
        addTracks: (MediaFormat) -> Int,
        onEOS: (() -> Unit)? = null,
    ): Boolean {
        var muxing = started
        val info = MediaCodec.BufferInfo()
        while (true) {
            val ix = encoder.dequeueOutputBuffer(info, 0)
            when {
                ix == MediaCodec.INFO_TRY_AGAIN_LATER -> return muxing
                ix == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    encTrack = addTracks(encoder.outputFormat)
                    muxing = true
                }
                ix >= 0 -> {
                    val out = encoder.getOutputBuffer(ix)!!
                    if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) info.size = 0
                    if (info.size > 0 && muxing) {
                        out.position(info.offset)
                        out.limit(info.offset + info.size)
                        muxer.writeSampleData(encTrack, out, info)
                    }
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    encoder.releaseOutputBuffer(ix, false)
                    if (eos) {
                        onEOS?.invoke()
                        return muxing
                    }
                }
            }
        }
    }

    private fun feedEncoder(encoder: MediaCodec, bgr: ByteArray, w: Int, h: Int, ptsUs: Long) {
        val ix = encoder.dequeueInputBuffer(100_000)
        if (ix < 0) {
            onLog("encoder took no input for 100 ms: one frame dropped")
            return
        }
        runCatching { queueBgrFrame(encoder, ix, bgr, w, h, ptsUs, onLog) }.onFailure { e ->
            val name = runCatching { encoder.codecInfo.name }.getOrDefault("encoder")
            error(codecWhy(e, "$name would not take a ${w}x$h frame at ${ptsUs / 1000} ms"))
        }
    }

    private fun cropBgr(src: ByteArray, w: Int, h: Int, dw: Int, dh: Int): ByteArray {
        if (dw == w && dh == h) return src
        val x0 = ((w - dw) / 2) and 1.inv()
        val y0 = ((h - dh) / 2) and 1.inv()
        val out = ByteArray(dw * dh * 3)
        for (y in 0 until dh) {
            System.arraycopy(src, ((y0 + y) * w + x0) * 3, out, y * dw * 3, dw * 3)
        }
        return out
    }

    private fun signalEncoderEOS(encoder: MediaCodec) {
        val ix = encoder.dequeueInputBuffer(100_000)
        if (ix >= 0) encoder.queueInputBuffer(ix, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
    }

    private fun imageToBgr(image: Image, w: Int, h: Int): ByteArray {
        val p = image.planes
        fun bytes(b: ByteBuffer): ByteArray {
            val a = ByteArray(b.remaining())
            b.get(a)
            return a
        }
        return NativePipe.yuvToBgr(
            bytes(p[0].buffer), p[0].rowStride,
            bytes(p[1].buffer), p[1].rowStride, p[1].pixelStride,
            bytes(p[2].buffer), p[2].rowStride, p[2].pixelStride,
            w, h,
        )
    }

    private fun durationUs(f: MediaFormat) =
        if (f.containsKey(MediaFormat.KEY_DURATION)) f.getLong(MediaFormat.KEY_DURATION) else 0L
}
