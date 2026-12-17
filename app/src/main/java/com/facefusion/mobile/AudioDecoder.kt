package com.facefusion.mobile

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Decodes the first audio track of a media file to interleaved 16-bit PCM within an optional
 * trim window so the lip-sync analyzer aligns frame-for-frame with the video output.
 */
object AudioDecoder {

    class Pcm(val samples: ShortArray, val sampleRate: Int, val channels: Int) {
        val frames: Int get() = if (channels > 0) samples.size / channels else 0
        val seconds: Double get() = if (sampleRate > 0) frames.toDouble() / sampleRate else 0.0
    }

    private const val TIMEOUT_US = 10_000L

    fun decode(path: String, trimStartUs: Long = 0L, trimEndUs: Long = Long.MAX_VALUE): Pcm? {
        val extractor = MediaExtractor().apply { setDataSource(path) }
        try {
            var track = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    track = i
                    format = f
                    break
                }
            }
            val af = format ?: return null
            extractor.selectTrack(track)
            if (trimStartUs > 0) {
                extractor.seekTo(trimStartUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
            }

            val mime = af.getString(MediaFormat.KEY_MIME)!!
            val codec = MediaCodec.createDecoderByType(mime)
            codec.configure(af, null, null, 0)
            codec.start()

            val out = ArrayList<ShortArray>()
            var totalShorts = 0
            var sampleRate = af.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = af.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            var pcmEncoding = if (af.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                af.getInteger(MediaFormat.KEY_PCM_ENCODING)
            } else {
                AudioFormat.ENCODING_PCM_16BIT
            }

            val info = MediaCodec.BufferInfo()
            var sawInputEnd = false
            var sawOutputEnd = false

            while (!sawOutputEnd) {
                if (!sawInputEnd) {
                    val inIndex = codec.dequeueInputBuffer(TIMEOUT_US)
                    if (inIndex >= 0) {
                        val buf = codec.getInputBuffer(inIndex)!!
                        val n = extractor.readSampleData(buf, 0)
                        val pts = extractor.sampleTime
                        if (n < 0 || (pts > trimEndUs && trimEndUs != Long.MAX_VALUE)) {
                            codec.queueInputBuffer(
                                inIndex, 0, 0, 0,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            sawInputEnd = true
                        } else {
                            codec.queueInputBuffer(inIndex, 0, n, pts, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIndex = codec.dequeueOutputBuffer(info, TIMEOUT_US)
                when {
                    outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val of = codec.outputFormat
                        sampleRate = of.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        channels = of.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        if (of.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                            pcmEncoding = of.getInteger(MediaFormat.KEY_PCM_ENCODING)
                        }
                    }
                    outIndex >= 0 -> {
                        if (info.size > 0 && info.presentationTimeUs >= trimStartUs) {
                            val buf = codec.getOutputBuffer(outIndex)!!
                            buf.position(info.offset)
                            buf.limit(info.offset + info.size)
                            val chunk = toShorts(buf, info.size, pcmEncoding)
                            out.add(chunk)
                            totalShorts += chunk.size
                        }
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                            sawOutputEnd = true
                        }
                        codec.releaseOutputBuffer(outIndex, false)
                    }
                }
            }
            codec.stop()
            codec.release()

            val merged = ShortArray(totalShorts)
            var at = 0
            for (chunk in out) {
                System.arraycopy(chunk, 0, merged, at, chunk.size)
                at += chunk.size
            }
            return Pcm(merged, sampleRate, channels)
        } finally {
            extractor.release()
        }
    }

    private fun toShorts(buf: ByteBuffer, size: Int, pcmEncoding: Int): ShortArray {
        buf.order(ByteOrder.nativeOrder())
        return when (pcmEncoding) {
            AudioFormat.ENCODING_PCM_FLOAT -> {
                val fb = buf.asFloatBuffer()
                ShortArray(fb.remaining()) {
                    val v = fb.get(it).coerceIn(-1f, 1f)
                    (v * 32767f).toInt().toShort()
                }
            }
            AudioFormat.ENCODING_PCM_8BIT -> {
                ShortArray(size) { (((buf.get(it).toInt() and 0xFF) - 128) * 256).toShort() }
            }
            else -> {
                val sb = buf.asShortBuffer()
                ShortArray(sb.remaining()) { sb.get(it) }
            }
        }
    }
}
