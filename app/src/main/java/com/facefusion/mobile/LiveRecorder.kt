package com.facefusion.mobile

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import java.io.File

/**
 * Encodes swapped camera frames from LiveEngine into an H.264 MP4 using wall-clock
 * timestamps and optionally merges captured microphone audio.
 */
class LiveRecorder(
    private val out: File,
    private val microphone: LiveMicrophone? = null,
    private val onLog: (String) -> Unit = {},
) {

    private var encoder: MediaCodec? = null
    private var muxer: MediaMuxer? = null
    private var track = -1
    private var muxing = false
    private var startNs = 0L
    private var frames = 0
    private val lock = Any()

    @Volatile private var failed: String? = null
    val error: String? get() = failed

    @Volatile private var stopped = false
    private var encW = 0
    private var encH = 0
    private var muxingEverStarted = false

    val frameCount: Int get() = frames

    private fun ensure(w: Int, h: Int): Boolean {
        if (encoder != null) {
            if (w == encW && h == encH) return true
            failed = "frame size changed mid-recording (${encW}x$encH -> ${w}x$h)"
            onLog("recorder: $failed")
            return false
        }
        if (failed != null || stopped) return false
        return runCatching {
            val ew = w and 1.inv()
            val eh = h and 1.inv()
            val fmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, ew, eh)
            fmt.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )
            fmt.setInteger(MediaFormat.KEY_BIT_RATE, (ew * eh * 8).coerceAtLeast(2_000_000))
            fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 30)
            fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder = enc
            enc.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            enc.start()
            encW = w
            encH = h
            muxer = MediaMuxer(out.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            startNs = System.nanoTime()
            microphone?.start(startNs)
            onLog("recording ${ew}x${eh} -> ${out.name}")
            true
        }.getOrElse {
            microphone?.close()
            failed = codecWhy(it, "encoder failed")
            onLog("recorder: $failed")
            false
        }
    }

    fun frame(bgr: ByteArray, w: Int, h: Int) {
        synchronized(lock) {
            if (stopped || failed != null) return
            if (!ensure(w, h)) return
            val enc = encoder ?: return
            runCatching {
                drain(false)
                val ix = enc.dequeueInputBuffer(0)
                if (ix < 0) return@runCatching
                val ptsUs = (System.nanoTime() - startNs) / 1000
                queueBgrFrame(enc, ix, bgr, w, h, ptsUs) { onLog("recorder: $it") }
                frames++
            }.onFailure {
                microphone?.close()
                failed = codecWhy(it, "encode failed")
                onLog("recorder: $failed")
            }
        }
    }

    fun stop(): File? = synchronized(lock) {
        stopped = true
        runCatching { microphone?.stop() }.onFailure { failed = it.message ?: "microphone failed" }
        val enc = encoder ?: run {
            microphone?.close()
            cleanupFailed()
            return null
        }
        runCatching {
            val ix = enc.dequeueInputBuffer(100_000)
            if (ix >= 0) {
                enc.queueInputBuffer(ix, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            }
            drain(true)
        }.onFailure { failed = codecWhy(it, "encoder finalization failed") }
        runCatching { enc.stop() }
        runCatching { enc.release() }
        encoder = null
        if (muxing) {
            runCatching { muxer?.stop() }
                .onFailure { failed = codecWhy(it, "muxer finalization failed") }
        }
        runCatching { muxer?.release() }
        muxer = null
        muxing = false
        try {
            if (failed != null || frames == 0 || !muxingEverStarted) {
                cleanupFailed()
                return null
            }
            microphone?.mergeInto(out)
            return out
        } catch (e: Exception) {
            failed = e.message ?: "audio mux failed"
            cleanupFailed()
            return null
        } finally {
            microphone?.close()
        }
    }

    private fun cleanupFailed() {
        runCatching { out.delete() }
    }

    private fun drain(toEnd: Boolean) {
        val enc = encoder ?: return
        val info = MediaCodec.BufferInfo()
        while (true) {
            val ix = enc.dequeueOutputBuffer(info, if (toEnd) 100_000 else 0)
            when {
                ix == MediaCodec.INFO_TRY_AGAIN_LATER -> return
                ix == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxing) {
                        track = muxer!!.addTrack(enc.outputFormat)
                        muxer!!.start()
                        muxing = true
                        muxingEverStarted = true
                    }
                }
                ix >= 0 -> {
                    val buf = enc.getOutputBuffer(ix)
                    val cfg = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                    if (buf != null && info.size > 0 && muxing && !cfg) {
                        buf.position(info.offset)
                        buf.limit(info.offset + info.size)
                        muxer!!.writeSampleData(track, buf, info)
                    }
                    enc.releaseOutputBuffer(ix, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                }
                else -> return
            }
        }
    }
}

internal fun codecWhy(t: Throwable, what: String): String =
    what + ": " + ((t as? MediaCodec.CodecException)?.let {
        "error ${it.errorCode}, ${it.diagnosticInfo}"
    } ?: t.message?.ifBlank { null } ?: t.javaClass.simpleName)
