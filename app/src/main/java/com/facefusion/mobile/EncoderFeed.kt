package com.facefusion.mobile

import android.media.MediaCodec

/**
 * Feeds one BGR frame into a MediaCodec video encoder input buffer via getInputImage planes
 * with a packed I420 fallback.
 */
internal fun queueBgrFrame(
    enc: MediaCodec,
    ix: Int,
    bgr: ByteArray,
    w: Int,
    h: Int,
    ptsUs: Long,
    onLog: (String) -> Unit = {},
) {
    val img = runCatching { enc.getInputImage(ix) }.getOrNull()
    if (img != null) {
        val ok = try {
            val p = img.planes
            if (p.size >= 3) {
                NativePipe.bgrToImagePlanes(
                    bgr, w, h,
                    p[0].buffer, p[0].rowStride, p[0].pixelStride,
                    p[1].buffer, p[1].rowStride, p[1].pixelStride,
                    p[2].buffer, p[2].rowStride, p[2].pixelStride,
                )
            } else {
                false
            }
        } finally {
            img.close()
        }
        if (ok) {
            val packedSize = (w and 1.inv()).toLong() * (h and 1.inv()).toLong() * 3L / 2L
            enc.queueInputBuffer(ix, 0, packedSize.toInt(), ptsUs.coerceAtLeast(0), 0)
            return
        }
        onLog("encoder planes are not direct buffers -- packing I420 instead")
    }
    val i420 = NativePipe.bgrToI420(bgr, w, h)
    val buf = enc.getInputBuffer(ix)
        ?: error("encoder input $ix is neither an Image nor a buffer")
    if (i420.size > buf.capacity()) {
        error(
            "encoder input buffer holds ${buf.capacity()} bytes, " +
                "and an I420 ${w}x$h needs ${i420.size}"
        )
    }
    buf.clear()
    buf.put(i420)
    enc.queueInputBuffer(ix, 0, i420.size, ptsUs.coerceAtLeast(0), 0)
}
