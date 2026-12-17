package com.facefusion.mobile

import android.graphics.Bitmap
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaPlayer
import android.os.SystemClock
import java.nio.ByteBuffer

/**
 * Plays a target video clip while swapping each rendered frame on the fly in sync with the
 * file's audio clock.
 */
class LivePlayer {

    data class Shot(
        val bitmap: Bitmap?,
        val positionMs: Int,
        val fps: Double,
        val faces: Int,
        val dropped: Int,
        val error: String? = null,
        val ended: Boolean = false,
        val seeking: Boolean = false,
    )

    @Volatile var durationMs: Int = 0
        private set

    @Volatile var active: Boolean = false
        private set

    @Volatile private var playing = false
    @Volatile private var stopping = false
    @Volatile private var seekTargetMs = -1
    private var thread: Thread? = null

    private var audio: MediaPlayer? = null
    private var audioOk = false

    @Volatile private var audioSeeking = false
    @Volatile private var audioEnded = false
    @Volatile private var endReached = false
    @Volatile private var startAudioWhenSeeked = false

    @Volatile private var baseMs = 0
    @Volatile private var baseWall = 0L

    private fun clockMs(): Int {
        audioClockMs()?.let { a ->
            baseMs = a
            baseWall = SystemClock.elapsedRealtime()
            return a
        }
        return if (playing) (baseMs + (SystemClock.elapsedRealtime() - baseWall)).toInt()
        else baseMs
    }

    private fun audioClockMs(): Int? {
        if (!audioOk || audioSeeking || audioEnded) return null
        return runCatching { audio?.currentPosition }.getOrNull()
    }

    val positionMs: Int get() = clockMs().coerceIn(0, durationMs.coerceAtLeast(0))

    val isPlaying: Boolean get() = playing

    fun start(path: String, onShot: (Shot) -> Unit) {
        stop()
        stopping = false
        seekTargetMs = -1
        appliedSeek = -1
        audioSeeking = false
        audioEnded = false
        endReached = false
        startAudioWhenSeeked = false
        baseMs = 0
        baseWall = SystemClock.elapsedRealtime()
        durationMs = durationOf(path)
        audioOk = openAudio(path)
        active = true
        thread = Thread({ pump(path, onShot) }, "ffplayer").apply { start() }
    }

    fun play() {
        if (!active) return
        if (endReached) seekTo(0)
        baseMs = clockMs()
        baseWall = SystemClock.elapsedRealtime()
        playing = true
        if (!audioOk) return
        if (audioSeeking) startAudioWhenSeeked = true
        else runCatching { audio?.start() }
    }

    fun pause() {
        if (!active) return
        baseMs = clockMs()
        playing = false
        startAudioWhenSeeked = false
        if (audioOk) runCatching { audio?.pause() }
    }

    fun seekTo(ms: Int) {
        if (!active) return
        val t = ms.coerceIn(0, durationMs.coerceAtLeast(0))
        baseMs = t
        baseWall = SystemClock.elapsedRealtime()
        endReached = false
        if (audioOk) {
            audioSeeking = true
            audioEnded = false
            startAudioWhenSeeked = false
            runCatching { audio?.pause() }
        }
        seekTargetMs = t
    }

    private fun settleAudioAt(shownPtsMs: Int) {
        baseMs = shownPtsMs
        baseWall = SystemClock.elapsedRealtime()
        if (!audioOk) {
            audioSeeking = false
            return
        }
        startAudioWhenSeeked = playing
        runCatching { audio?.seekTo(shownPtsMs) }.onFailure {
            audioSeeking = false
            startAudioWhenSeeked = false
        }
    }

    fun stop() {
        stopping = true
        playing = false
        audioSeeking = false
        audioEnded = false
        endReached = false
        startAudioWhenSeeked = false
        thread?.let { t -> runCatching { t.join(1500) } }
        thread = null
        runCatching { audio?.stop() }
        runCatching { audio?.release() }
        audio = null
        audioOk = false
        active = false
    }

    private fun pump(path: String, onShot: (Shot) -> Unit) {
        var extractor: MediaExtractor? = null
        var decoder: MediaCodec? = null
        try {
            extractor = MediaExtractor().apply { setDataSource(path) }
            var track = -1
            var fmt: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                    track = i
                    fmt = f
                    break
                }
            }
            val vf = fmt ?: run {
                onShot(Shot(null, 0, 0.0, 0, 0, "no video track"))
                return
            }
            extractor.selectTrack(track)

            val width = vf.getInteger(MediaFormat.KEY_WIDTH)
            val height = vf.getInteger(MediaFormat.KEY_HEIGHT)
            val rotation = when {
                vf.containsKey(MediaFormat.KEY_ROTATION) -> vf.getInteger(MediaFormat.KEY_ROTATION)
                else -> runCatching {
                    val r = MediaMetadataRetriever().apply { setDataSource(path) }
                    val d = r.extractMetadata(
                        MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION
                    )?.toIntOrNull() ?: 0
                    r.release()
                    d
                }.getOrDefault(0)
            }
            val outW = if (rotation == 90 || rotation == 270) height else width
            val outH = if (rotation == 90 || rotation == 270) width else height

            val scale = maxOf(outW, outH).let { if (it > MAX_DRAW) MAX_DRAW.toFloat() / it else 1f }
            val drawW = (outW * scale).toInt().coerceAtLeast(2)
            val drawH = (outH * scale).toInt().coerceAtLeast(2)

            vf.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )
            decoder = MediaCodec.createDecoderByType(vf.getString(MediaFormat.KEY_MIME)!!)
            decoder.configure(vf, null, null, 0)
            decoder.start()

            val bmps = arrayOf(
                Bitmap.createBitmap(drawW, drawH, Bitmap.Config.ARGB_8888),
                Bitmap.createBitmap(drawW, drawH, Bitmap.Config.ARGB_8888),
            )
            var bmpIx = 0

            val info = MediaCodec.BufferInfo()
            var sawInputEOS = false
            var sawOutputEOS = false
            var dropped = 0
            var faces = 0
            var fps = 0.0
            var swapCostMs = 0.0
            var fpsN = 0
            var fpsT0 = SystemClock.elapsedRealtime()

            while (!stopping) {
                val want = seekTargetMs
                if (want >= 0 && !sawSeekApplied(want)) {
                    extractor.seekTo(want * 1000L, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                    runCatching { decoder.flush() }
                    sawInputEOS = false
                    sawOutputEOS = false
                    appliedSeek = want
                    continue
                }

                if (!playing && seekTargetMs < 0) {
                    Thread.sleep(20)
                    continue
                }

                if (sawOutputEOS) {
                    if (seekTargetMs >= 0 && appliedSeek == seekTargetMs) {
                        seekTargetMs = -1
                        appliedSeek = -1
                    }
                    playing = false
                    endReached = true
                    audioSeeking = false
                    startAudioWhenSeeked = false
                    if (audioOk) runCatching { audio?.pause() }
                    onShot(Shot(null, durationMs, fps, faces, dropped, ended = true))
                    while (!stopping && seekTargetMs < 0) Thread.sleep(20)
                    continue
                }

                if (!sawInputEOS) {
                    val inIx = decoder.dequeueInputBuffer(TIMEOUT_US)
                    if (inIx >= 0) {
                        val buf = decoder.getInputBuffer(inIx)!!
                        val n = extractor.readSampleData(buf, 0)
                        if (n < 0) {
                            decoder.queueInputBuffer(
                                inIx, 0, 0, 0,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            sawInputEOS = true
                        } else {
                            decoder.queueInputBuffer(inIx, 0, n, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIx = decoder.dequeueOutputBuffer(info, TIMEOUT_US)
                if (outIx < 0) continue

                val ptsMs = (info.presentationTimeUs / 1000L).toInt()
                var render = info.size > 0
                val target = seekTargetMs
                var fastForwarding = false

                if (render && target >= 0) {
                    if (ptsMs + SEEK_SLACK_MS < target) {
                        render = false
                        fastForwarding = true
                    } else {
                        seekTargetMs = -1
                        appliedSeek = -1
                        settleAudioAt(ptsMs)
                    }
                } else if (render && playing) {
                    val clock = clockMs()
                    val lead = swapCostMs.toInt().coerceIn(0, MAX_LEAD_MS)
                    val due = ptsMs - lead
                    if (ptsMs < clock - LATE_MS) {
                        render = false
                        dropped++
                    } else if (due > clock + EARLY_MS) {
                        var waited = 0
                        while (!stopping && playing && seekTargetMs < 0 &&
                            due > clockMs() + EARLY_MS && waited < MAX_WAIT_MS
                        ) {
                            Thread.sleep(4)
                            waited += 4
                        }
                    }
                }

                if (render) {
                    val frameT0 = SystemClock.elapsedRealtime()
                    val img = decoder.getOutputImage(outIx)
                    if (img == null) {
                        render = false
                    } else {
                        val bgr = imageToBgr(img, width, height)
                        img.close()
                        val up = if (rotation == 0) bgr
                        else NativePipe.rotateBgr(bgr, width, height, rotation)
                        val n = NativePipe.processFrame(up, outW, outH)
                        if (n < 0) {
                            onShot(Shot(null, ptsMs, fps, 0, dropped, NativePipe.lastError()))
                        } else {
                            faces = n
                            val argb = NativePipe.bgrToArgb(up, outW, outH, drawW, drawH)
                            val bmp = bmps[bmpIx]
                            bmpIx = 1 - bmpIx
                            bmp.setPixels(argb, 0, drawW, 0, 0, drawW, drawH)
                            fpsN++
                            val now = SystemClock.elapsedRealtime()
                            if (now - fpsT0 >= 1000) {
                                fps = fpsN * 1000.0 / (now - fpsT0)
                                fpsN = 0
                                fpsT0 = now
                            }
                            onShot(Shot(bmp, ptsMs, fps, faces, dropped))
                        }
                        val cost = (SystemClock.elapsedRealtime() - frameT0).toDouble()
                        swapCostMs = if (swapCostMs <= 0.0) cost
                        else swapCostMs * 0.8 + cost * 0.2
                    }
                }
                if (!render) {
                    onShot(
                        Shot(
                            null,
                            if (fastForwarding) target else ptsMs,
                            fps,
                            faces,
                            dropped,
                            seeking = fastForwarding
                        )
                    )
                }

                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) sawOutputEOS = true
                decoder.releaseOutputBuffer(outIx, false)
            }
        } catch (t: Throwable) {
            if (!stopping) {
                onShot(Shot(null, 0, 0.0, 0, 0, t.message ?: t.javaClass.simpleName))
            }
            android.util.Log.w("ffplayer", "pump failed for $path", t)
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { extractor?.release() }
        }
    }

    @Volatile private var appliedSeek = -1
    private fun sawSeekApplied(want: Int) = appliedSeek == want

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

    private fun openAudio(path: String): Boolean = runCatching {
        val ex = MediaExtractor().apply { setDataSource(path) }
        var has = false
        for (i in 0 until ex.trackCount) {
            if (ex.getTrackFormat(i).getString(MediaFormat.KEY_MIME)
                    ?.startsWith("audio/") == true
            ) {
                has = true
            }
        }
        ex.release()
        if (!has) return false
        audio = MediaPlayer().apply {
            setDataSource(path)
            setOnErrorListener { _, _, _ -> audioOk = false; true }
            setOnSeekCompleteListener {
                audioSeeking = false
                if (startAudioWhenSeeked && playing) runCatching { audio?.start() }
                startAudioWhenSeeked = false
            }
            setOnCompletionListener { audioEnded = true }
            prepare()
        }
        true
    }.getOrElse {
        android.util.Log.w("ffplayer", "no audio for $path", it)
        runCatching { audio?.release() }
        audio = null
        false
    }

    private fun durationOf(path: String): Int = runCatching {
        val r = MediaMetadataRetriever().apply { setDataSource(path) }
        val d = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toIntOrNull() ?: 0
        r.release()
        d
    }.getOrDefault(0)

    private companion object {
        const val TIMEOUT_US = 10_000L
        const val LATE_MS = 60
        const val EARLY_MS = 8
        const val MAX_WAIT_MS = 500
        const val MAX_LEAD_MS = 70
        const val SEEK_SLACK_MS = 2
        const val MAX_DRAW = 1280
    }
}
