package com.facefusion.mobile

import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.os.SystemClock
import java.io.Closeable
import java.nio.ByteBuffer

/**
 * Decodes an exact video frame at a target timestamp via MediaExtractor + MediaCodec, ensuring
 * scrub previews match the exact decoded frame used during video swapping.
 */
class FrameSeeker private constructor(
    private val extractor: MediaExtractor,
    private val decoder: MediaCodec,
    val width: Int,
    val height: Int,
    val rotation: Int,
) : Closeable {

    val outWidth: Int get() = if (rotation == 90 || rotation == 270) height else width
    val outHeight: Int get() = if (rotation == 90 || rotation == 270) width else height

    fun frameAt(timeUs: Long): ByteArray? {
        extractor.seekTo(timeUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        runCatching { decoder.flush() }.getOrElse { return null }

        var best: ByteArray? = null
        var inputDone = false
        val info = MediaCodec.BufferInfo()
        val deadline = SystemClock.uptimeMillis() + DEADLINE_MS

        while (SystemClock.uptimeMillis() < deadline) {
            if (!inputDone) {
                val inIx = decoder.dequeueInputBuffer(TIMEOUT_US)
                if (inIx >= 0) {
                    val buf = decoder.getInputBuffer(inIx)
                    val n = if (buf == null) -1 else extractor.readSampleData(buf, 0)
                    if (n < 0) {
                        decoder.queueInputBuffer(
                            inIx, 0, 0, 0,
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                        )
                        inputDone = true
                    } else {
                        decoder.queueInputBuffer(inIx, 0, n, extractor.sampleTime, 0)
                        extractor.advance()
                    }
                }
            }

            when (val outIx = decoder.dequeueOutputBuffer(info, TIMEOUT_US)) {
                MediaCodec.INFO_TRY_AGAIN_LATER -> if (inputDone) return upright(best)
                MediaCodec.INFO_OUTPUT_FORMAT_CHANGED, MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED -> {}
                else -> if (outIx >= 0) {
                    val eos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                    val reached = info.presentationTimeUs >= timeUs - SLACK_US
                    if (info.size > 0 && (reached || best == null)) {
                        runCatching { decoder.getOutputImage(outIx) }.getOrNull()?.let { img ->
                            best = imageToBgr(img)
                            img.close()
                        }
                    }
                    decoder.releaseOutputBuffer(outIx, false)
                    if (reached || eos) return upright(best)
                }
            }
        }
        return upright(best)
    }

    private fun upright(bgr: ByteArray?): ByteArray? {
        if (bgr == null || rotation == 0) return bgr
        return NativePipe.rotateBgr(bgr, width, height, rotation)
    }

    private fun imageToBgr(image: Image): ByteArray {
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
            width, height,
        )
    }

    override fun close() {
        runCatching { decoder.stop() }
        runCatching { decoder.release() }
        runCatching { extractor.release() }
    }

    companion object {
        private const val TIMEOUT_US = 10_000L
        private const val DEADLINE_MS = 4_000L
        private const val SLACK_US = 2_000L

        fun open(path: String): FrameSeeker? = runCatching {
            val extractor = MediaExtractor().apply { setDataSource(path) }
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
            val vf = fmt
            if (track < 0 || vf == null) {
                extractor.release()
                return null
            }
            extractor.selectTrack(track)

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

            val decoder = MediaCodec.createDecoderByType(vf.getString(MediaFormat.KEY_MIME)!!)
            vf.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )
            decoder.configure(vf, null, null, 0)
            decoder.start()
            FrameSeeker(
                extractor,
                decoder,
                vf.getInteger(MediaFormat.KEY_WIDTH),
                vf.getInteger(MediaFormat.KEY_HEIGHT),
                rotation,
            )
        }.getOrNull()
    }
}
