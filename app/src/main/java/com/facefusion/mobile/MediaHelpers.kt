package com.facefusion.mobile

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import androidx.core.content.FileProvider
import java.io.File

/**
 * Shared bitmap decode, thumbnail cropping, cache staging, and formatting utilities.
 */
object MediaHelpers {

    const val MAX_SOURCE_EDGE = 2048
    const val MAX_TARGET_EDGE = 4096

    fun decodeOriented(resolver: ContentResolver, uri: Uri, maxEdge: Int = MAX_SOURCE_EDGE): Bitmap? =
        runCatching {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri)) { d, info, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                d.isMutableRequired = true
                sampleFor(info.size.width, info.size.height, maxEdge)?.let { d.setTargetSampleSize(it) }
            }
        }.getOrNull()

    fun decodeOriented(file: File, maxEdge: Int = MAX_SOURCE_EDGE): Bitmap? =
        runCatching {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(file)) { d, info, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                d.isMutableRequired = true
                sampleFor(info.size.width, info.size.height, maxEdge)?.let { d.setTargetSampleSize(it) }
            }
        }.getOrNull()

    private fun sampleFor(w: Int, h: Int, maxEdge: Int): Int? {
        var s = 1
        while (maxOf(w, h) / s > maxEdge) s *= 2
        return if (s > 1) s else null
    }

    fun displayName(resolver: ContentResolver, uri: Uri): String? {
        val queried = runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
        return queried ?: uri.lastPathSegment?.substringAfterLast('/')
    }

    fun isImageUri(resolver: ContentResolver, uri: Uri): Boolean {
        val mime = resolver.getType(uri)
        if (mime != null) return mime.startsWith("image/")
        val ext = (displayName(resolver, uri) ?: uri.toString()).substringAfterLast('.', "").lowercase()
        return ext in setOf("jpg", "jpeg", "png", "webp", "heic", "heif", "bmp")
    }

    fun copyToCache(resolver: ContentResolver, cacheDir: File, uri: Uri, name: String): File? =
        runCatching {
            val f = File(cacheDir, name)
            resolver.openInputStream(uri)?.use { i ->
                f.outputStream().use { o -> i.copyTo(o) }
            } ?: return null
            f
        }.getOrNull()

    fun newCaptureUri(context: Context, ext: String): Uri {
        val dir = File(context.filesDir, "captures").apply { mkdirs() }
        val f = File(dir, "cap_${System.currentTimeMillis()}.$ext")
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", f)
    }

    fun scaleKeepAspect(bmp: Bitmap, maxEdge: Int): Bitmap {
        val w = bmp.width
        val h = bmp.height
        val maxDim = maxOf(w, h)
        if (w <= 0 || h <= 0 || maxDim <= maxEdge) return bmp
        val scale = maxEdge.toFloat() / maxDim.toFloat()
        val dstW = (w * scale).toInt().coerceAtLeast(1)
        val dstH = (h * scale).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(bmp, dstW, dstH, true)
    }

    fun cropPersonThumb(frame: Bitmap, box: List<Float>): Bitmap? = runCatching {
        if (box.size < 4 || frame.width < 2 || frame.height < 2) return@runCatching null
        val x0 = box[0].toInt().coerceIn(0, frame.width - 1)
        val y0 = box[1].toInt().coerceIn(0, frame.height - 1)
        val x1 = box[2].toInt().coerceIn(x0 + 1, frame.width)
        val y1 = box[3].toInt().coerceIn(y0 + 1, frame.height)
        val crop = Bitmap.createBitmap(frame, x0, y0, x1 - x0, y1 - y0)
        val scaled = scaleKeepAspect(crop, 160)
        if (scaled !== crop) crop.recycle()
        scaled
    }.getOrNull()

    fun batchThumb(file: File): Bitmap? = runCatching {
        MediaMetadataRetriever().use { r ->
            r.setDataSource(file.absolutePath)
            val full = r.getFrameAtTime(0) ?: return@use null
            val w = 160
            val h = (full.height.toLong() * w / full.width).toInt().coerceAtLeast(1)
            Bitmap.createScaledBitmap(full, w, h, true).also {
                if (it !== full) full.recycle()
            }
        }
    }.getOrNull()

    fun batchThumb(context: Context, uri: Uri): Bitmap? = runCatching {
        MediaMetadataRetriever().use { r ->
            r.setDataSource(context, uri)
            val full = r.getFrameAtTime(0) ?: return@use null
            val w = 160
            val h = (full.height.toLong() * w / full.width).toInt().coerceAtLeast(1)
            Bitmap.createScaledBitmap(full, w, h, true).also {
                if (it !== full) full.recycle()
            }
        }
    }.getOrNull()

    fun cosineDist(a: FloatArray, b: FloatArray): Float {
        var dot = 0.0
        for (i in 0 until minOf(a.size, b.size)) dot += a[i] * b[i]
        return ((1.0 - dot) * 0.5).toFloat()
    }

    fun fmtMs(ms: Float): String {
        val t = (ms / 1000f)
        return "%d:%04.1f".format((t / 60).toInt(), t % 60)
    }
}
