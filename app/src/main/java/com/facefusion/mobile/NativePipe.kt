package com.facefusion.mobile

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.Rect
import android.graphics.RectF
import android.os.Build
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import java.nio.ByteBuffer
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure Kotlin + Google ML Kit on-device face processing pipeline.
 *
 * Replaces the legacy native C++/QNN/NCNN JNI library while preserving the full
 * session contract (multi-source slots, per-person assignment & selection tracking,
 * lip-sync face selection & audio mel/energy driving, portrait animation, live camera
 * frame pump, and YUV/BGR/ARGB color conversions).
 */
object NativePipe {

    private data class DetectedFace(
        val box: RectF,
        val score: Float,
        val leftEye: PointF,
        val rightEye: PointF,
        val nose: PointF,
        val mouthCenter: PointF,
        val mouthLeft: PointF,
        val mouthRight: PointF,
        val mouthBottom: PointF,
        val leftCheek: PointF,
        val rightCheek: PointF,
        val chin: PointF,
        val forehead: PointF,
        val faceContour: List<PointF>,
        val rollDeg: Float,
        val pitchDeg: Float,
        val yawDeg: Float,
        val embedding: FloatArray,
        val detectedRotDeg: Int = 0,
    )

    private data class SourceFace(
        val patch: Bitmap,      // 256x256 upright aligned face crop
        val leftEye: PointF,    // in 256x256 coordinates
        val rightEye: PointF,   // in 256x256 coordinates
        val nose: PointF,
        val mouthLeft: PointF,
        val mouthRight: PointF,
        val mouthBottom: PointF,
        val leftCheek: PointF,
        val rightCheek: PointF,
        val chin: PointF,
        val forehead: PointF,
        val embedding: FloatArray,
        val mesh: OfflineVisionEngine.MeshData? = null,
        @Volatile var arcFaceEmb: FloatArray? = null,
    )

    private data class FaceAssignment(
        val embedding: FloatArray,
        val sourceSlot: Int,
        val keepOriginal: Boolean,
    )

    private data class PendingAssign(
        val dispX: Float,
        val dispY: Float,
        val sourceSlot: Int,
        val keepOriginal: Boolean,
    )

    private val lock = Any()
    private var accurateDetector: FaceDetector? = null
    private var fastDetector: FaceDetector? = null
    private var initialized = false
    private var currentOpts = SwapOptions()
    private var errorMsg = ""

    private val sourceFaces = mutableListOf<SourceFace>()
    private var activeSourceIndex = 0
    private var swapEnabled = true
    private var swapLargestOnly = false
    private var faceAssignEnabled = false

    private val assignments = mutableListOf<FaceAssignment>()
    private var referenceEmbedding: FloatArray? = null
    private val lipReferenceEmbeddings = mutableListOf<FloatArray>()

    private var trackPeriod = 0
    private var liveFrameCounter = 0
    private var cachedLiveFaces: List<DetectedFace> = emptyList()
    private var cachedLiveMeshes: List<OfflineVisionEngine.MeshData> = emptyList()
    private var cachedLiveSeg: OfflineVisionEngine.SegMask? = null

    private var pendingAssign: PendingAssign? = null
    private var lastAssignResult = FloatArray(0)
    private var selectedEmbedding: FloatArray? = null
    private var lastSelectionBox = FloatArray(0)

    private var portraitSourceBgr: ByteArray? = null
    private var portraitSourceW = 0
    private var portraitSourceH = 0
    private var portraitSourceFaces: List<DetectedFace> = emptyList()

    private var audioFrameEnergy = FloatArray(0)
    private var audioTotalFrames = 0

    private var lastTimingLine = "detect=0ms swap=0ms"
    @Volatile private var lastSourceNotice = ""
    @Volatile private var lastTargetNotice = ""

    private fun getDetector(fast: Boolean = false): FaceDetector {
        if (fast) {
            val existingFast = fastDetector
            if (existingFast != null) return existingFast
            val opts = FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .setMinFaceSize(0.06f)
                .build()
            return FaceDetection.getClient(opts).also { fastDetector = it }
        }
        val existing = accurateDetector
        if (existing != null) return existing
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.03f)
            .build()
        return FaceDetection.getClient(opts).also { accurateDetector = it }
    }

    fun ensureLoaded() {
        getDetector(fast = false)
        getDetector(fast = true)
        OfflineVisionEngine.warmUp()
    }

    fun init(nativeLibDir: String, qnnDir: String, modelDir: String, opts: SwapOptions): Boolean =
        synchronized(lock) {
            getDetector(fast = false)
            getDetector(fast = true)
            OfflineVisionEngine.warmUp()
            if (modelDir.isNotBlank()) {
                OnnxVisionEngine.setModelDir(java.io.File(modelDir))
            } else if (qnnDir.isNotBlank()) {
                OnnxVisionEngine.setModelDir(java.io.File(qnnDir))
            }
            currentOpts = opts
            swapEnabled = opts.swapsFace
            swapLargestOnly = opts.largestOnly
            trackPeriod = opts.trackPeriod
            liveFrameCounter = 0
            cachedLiveFaces = emptyList()
            cachedLiveMeshes = emptyList()
            cachedLiveSeg = null
            initialized = true
            errorMsg = ""
            true
        }

    fun initEx(nativeLibDir: String, qnnDir: String, modelDir: String, opts: SwapOptions): Boolean =
        init(nativeLibDir, qnnDir, modelDir, opts)

    fun release() {
        synchronized(lock) {
            initialized = false
            sourceFaces.clear()
            assignments.clear()
            referenceEmbedding = null
            lipReferenceEmbeddings.clear()
            cachedLiveFaces = emptyList()
            cachedLiveMeshes = emptyList()
            cachedLiveSeg = null
            pendingAssign = null
            lastAssignResult = FloatArray(0)
            selectedEmbedding = null
            lastSelectionBox = FloatArray(0)
            portraitSourceBgr = null
            portraitSourceFaces = emptyList()
            audioFrameEnergy = FloatArray(0)
            audioTotalFrames = 0
            lastTimingLine = "detect=0ms swap=0ms"
            lastSourceNotice = ""
            lastTargetNotice = ""
            OnnxVisionEngine.release()
        }
    }

    fun setOptions(opts: SwapOptions): Boolean = synchronized(lock) {
        currentOpts = opts
        swapEnabled = opts.swapsFace
        swapLargestOnly = opts.largestOnly
        trackPeriod = opts.trackPeriod
        true
    }

    fun setOptionsEx(opts: SwapOptions): Boolean = setOptions(opts)

    fun lastError(): String = errorMsg

    fun lastDetectionNotice(): String {
        val parts = linkedSetOf<String>()
        if (lastSourceNotice.isNotBlank()) {
            lastSourceNotice.split(" · ").filter { it.isNotBlank() }.forEach { parts.add(it) }
        }
        if (lastTargetNotice.isNotBlank()) {
            lastTargetNotice.split(" · ").filter { it.isNotBlank() }.forEach { parts.add(it) }
        }
        return parts.joinToString(" · ")
    }

    fun setTrackPeriod(period: Int) {
        synchronized(lock) { trackPeriod = period.coerceAtLeast(0) }
    }

    fun setSkipTiers(tiers: String) {}
    fun rejectedTier(): String = ""
    fun rejectedReason(): String = ""

    fun hasEnhancer(): Boolean = true
    fun hasLipSyncer(): Boolean = true
    fun hasFaceEditor(): Boolean = true
    fun faceEditorError(): String = ""
    fun hasNcnnBackend(): Boolean = false

    fun probeBackend(libDir: String, qnnDir: String): String =
        if (OnnxVisionEngine.hasAnyNeuralModel()) "onnx+mlkit3d" else "mlkit3d"
    fun probeTier(libDir: String, qnnDir: String): String =
        if (OnnxVisionEngine.hasAnyNeuralModel()) "onnx" else "mlkit"
    fun probeTierChain(libDir: String, qnnDir: String): String = probeTier(libDir, qnnDir)
    fun probeFp16(libDir: String, qnnDir: String, canaryDir: String): String = "yes"
    fun invalidateModelCache() {
        synchronized(lock) {
            sourceFaces.forEach { it.arcFaceEmb = null }
        }
        OnnxVisionEngine.release()
    }

    fun setForcedBackend(backend: String) {}
    fun setNcnnGpu(unit: String) {}
    fun setNcnnLowMemory(low: String) {}
    fun runtimeNote(): String = OnnxVisionEngine.statusSummary(synchronized(lock) { currentOpts.swapper })

    fun probeDeviceInfo(libDir: String, qnnDir: String): String {
        val socModel = Build.SOC_MODEL.takeIf { it.isNotBlank() && it != "unknown" } ?: Build.HARDWARE
        val backendTag = if (OnnxVisionEngine.hasAnyNeuralModel()) "onnx" else "mlkit"
        return "ok=1;arch=0;vtcm=0;soc=${socModel.hashCode()};tier=$backendTag;backend=$backendTag;gpu=1"
    }

    // -------------------------------------------------------------------------
    // Pixel & Geometry Utilities
    // -------------------------------------------------------------------------

    fun argbToBgr(px: IntArray, w: Int, h: Int): ByteArray {
        val count = minOf(px.size, w * h)
        val out = ByteArray(w * h * 3)
        var j = 0
        for (i in 0 until count) {
            val c = px[i]
            out[j++] = (c and 0xFF).toByte()
            out[j++] = ((c shr 8) and 0xFF).toByte()
            out[j++] = ((c shr 16) and 0xFF).toByte()
        }
        return out
    }

    fun bgrToArgb(bgr: ByteArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): IntArray {
        if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || bgr.size < srcW * srcH * 3) {
            return IntArray(max(0, dstW * dstH))
        }
        val out = IntArray(dstW * dstH)
        if (srcW == dstW && srcH == dstH) {
            var si = 0
            for (i in out.indices) {
                val b = bgr[si++].toInt() and 0xFF
                val g = bgr[si++].toInt() and 0xFF
                val r = bgr[si++].toInt() and 0xFF
                out[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            return out
        }
        val scaleX = srcW.toFloat() / dstW
        val scaleY = srcH.toFloat() / dstH
        for (dy in 0 until dstH) {
            val sy = ((dy + 0.5f) * scaleY - 0.5f).roundToInt().coerceIn(0, srcH - 1)
            val rowOff = sy * srcW
            val outRow = dy * dstW
            for (dx in 0 until dstW) {
                val sx = ((dx + 0.5f) * scaleX - 0.5f).roundToInt().coerceIn(0, srcW - 1)
                val si = (rowOff + sx) * 3
                val b = bgr[si].toInt() and 0xFF
                val g = bgr[si + 1].toInt() and 0xFF
                val r = bgr[si + 2].toInt() and 0xFF
                out[outRow + dx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return out
    }

    fun yuvToBgr(
        yBytes: ByteArray, yRowStride: Int,
        uBytes: ByteArray, uRowStride: Int, uPixelStride: Int,
        vBytes: ByteArray, vRowStride: Int, vPixelStride: Int,
        w: Int, h: Int,
    ): ByteArray {
        val out = ByteArray(w * h * 3)
        for (y in 0 until h) {
            val yRow = y * yRowStride
            val uvRow = (y shr 1) * uRowStride
            val vRow = (y shr 1) * vRowStride
            var di = y * w * 3
            for (x in 0 until w) {
                val yIdx = yRow + x
                val uvCol = x shr 1
                val uIdx = uvRow + uvCol * uPixelStride
                val vIdx = vRow + uvCol * vPixelStride
                val yy = (if (yIdx < yBytes.size) yBytes[yIdx].toInt() and 0xFF else 0)
                val uu = (if (uIdx < uBytes.size) uBytes[uIdx].toInt() and 0xFF else 128) - 128
                val vv = (if (vIdx < vBytes.size) vBytes[vIdx].toInt() and 0xFF else 128) - 128
                val c = yy - 16
                val r = ((298 * c + 409 * vv + 128) shr 8).coerceIn(0, 255)
                val g = ((298 * c - 100 * uu - 208 * vv + 128) shr 8).coerceIn(0, 255)
                val b = ((298 * c + 516 * uu + 128) shr 8).coerceIn(0, 255)
                out[di++] = b.toByte()
                out[di++] = g.toByte()
                out[di++] = r.toByte()
            }
        }
        return out
    }

    private fun yuvBuffersToRotatedBgr(
        yBuf: ByteBuffer, yStride: Int,
        uBuf: ByteBuffer, uStride: Int, uPix: Int,
        vBuf: ByteBuffer, vStride: Int, vPix: Int,
        w: Int, h: Int,
        rotationDeg: Int,
    ): Pair<ByteArray, Pair<Int, Int>> {
        val yArr = ByteArray(yBuf.remaining()).also { yBuf.duplicate().get(it) }
        val uArr = ByteArray(uBuf.remaining()).also { uBuf.duplicate().get(it) }
        val vArr = ByteArray(vBuf.remaining()).also { vBuf.duplicate().get(it) }
        val bgr = yuvToBgr(yArr, yStride, uArr, uStride, uPix, vArr, vStride, vPix, w, h)
        val deg = ((rotationDeg % 360) + 360) % 360
        if (deg == 0) return bgr to (w to h)
        val rotated = rotateBgr(bgr, w, h, deg)
        val rw = if (deg == 90 || deg == 270) h else w
        val rh = if (deg == 90 || deg == 270) w else h
        return rotated to (rw to rh)
    }

    fun rotateBgr(bgr: ByteArray, w: Int, h: Int, deg: Int): ByteArray {
        val norm = ((deg % 360) + 360) % 360
        if (norm == 0 || bgr.size < w * h * 3) return bgr.copyOf()
        val out = ByteArray(w * h * 3)
        when (norm) {
            90 -> {
                val outW = h
                for (y in 0 until h) {
                    val dstX = h - 1 - y
                    for (x in 0 until w) {
                        val si = (y * w + x) * 3
                        val di = (x * outW + dstX) * 3
                        out[di] = bgr[si]
                        out[di + 1] = bgr[si + 1]
                        out[di + 2] = bgr[si + 2]
                    }
                }
            }
            180 -> {
                val total = w * h
                for (i in 0 until total) {
                    val si = i * 3
                    val di = (total - 1 - i) * 3
                    out[di] = bgr[si]
                    out[di + 1] = bgr[si + 1]
                    out[di + 2] = bgr[si + 2]
                }
            }
            270 -> {
                val outW = h
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val dstY = w - 1 - x
                        val si = (y * w + x) * 3
                        val di = (dstY * outW + y) * 3
                        out[di] = bgr[si]
                        out[di + 1] = bgr[si + 1]
                        out[di + 2] = bgr[si + 2]
                    }
                }
            }
            else -> return bgr.copyOf()
        }
        return out
    }

    fun resizeBgr(bgr: ByteArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): ByteArray? {
        if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || bgr.size < srcW * srcH * 3) {
            return null
        }
        if (srcW == dstW && srcH == dstH) return bgr.copyOf()
        val out = ByteArray(dstW * dstH * 3)
        val scaleX = srcW.toFloat() / dstW
        val scaleY = srcH.toFloat() / dstH
        for (dy in 0 until dstH) {
            val sy = (dy * scaleY).coerceIn(0f, (srcH - 1).toFloat())
            val y0 = sy.toInt()
            val y1 = min(y0 + 1, srcH - 1)
            val wy = sy - y0
            for (dx in 0 until dstW) {
                val sx = (dx * scaleX).coerceIn(0f, (srcW - 1).toFloat())
                val x0 = sx.toInt()
                val x1 = min(x0 + 1, srcW - 1)
                val wx = sx - x0
                val i00 = (y0 * srcW + x0) * 3
                val i10 = (y0 * srcW + x1) * 3
                val i01 = (y1 * srcW + x0) * 3
                val i11 = (y1 * srcW + x1) * 3
                val di = (dy * dstW + dx) * 3
                for (c in 0..2) {
                    val v0 = (bgr[i00 + c].toInt() and 0xFF) * (1f - wx) +
                        (bgr[i10 + c].toInt() and 0xFF) * wx
                    val v1 = (bgr[i01 + c].toInt() and 0xFF) * (1f - wx) +
                        (bgr[i11 + c].toInt() and 0xFF) * wx
                    out[di + c] = (v0 * (1f - wy) + v1 * wy).roundToInt().coerceIn(0, 255).toByte()
                }
            }
        }
        return out
    }

    fun bgrToI420(bgr: ByteArray, w: Int, h: Int): ByteArray {
        val ew = w and 1.inv()
        val eh = h and 1.inv()
        val ySize = ew * eh
        val uvSize = ySize / 4
        val out = ByteArray(ySize + uvSize * 2)
        for (y in 0 until eh) {
            for (x in 0 until ew) {
                val si = (y * w + x) * 3
                val b = bgr[si].toInt() and 0xFF
                val g = bgr[si + 1].toInt() and 0xFF
                val r = bgr[si + 2].toInt() and 0xFF
                val luma = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                out[y * ew + x] = luma.coerceIn(0, 255).toByte()
                if ((x and 1) == 0 && (y and 1) == 0) {
                    val uvIdx = (y shr 1) * (ew shr 1) + (x shr 1)
                    val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                    val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                    out[ySize + uvIdx] = u.coerceIn(0, 255).toByte()
                    out[ySize + uvSize + uvIdx] = v.coerceIn(0, 255).toByte()
                }
            }
        }
        return out
    }

    fun bgrToImagePlanes(
        bgr: ByteArray, w: Int, h: Int,
        yBuf: ByteBuffer, yRowStride: Int, yPixelStride: Int,
        uBuf: ByteBuffer, uRowStride: Int, uPixelStride: Int,
        vBuf: ByteBuffer, vRowStride: Int, vPixelStride: Int,
    ): Boolean {
        if (w < 2 || h < 2 || bgr.size < w * h * 3) return false
        val ew = w and 1.inv()
        val eh = h and 1.inv()
        val yb = yBuf.duplicate()
        val ub = uBuf.duplicate()
        val vb = vBuf.duplicate()
        for (y in 0 until eh) {
            val yRow = y * yRowStride
            val uvRow = (y shr 1) * uRowStride
            val vRow = (y shr 1) * vRowStride
            for (x in 0 until ew) {
                val si = (y * w + x) * 3
                val b = bgr[si].toInt() and 0xFF
                val g = bgr[si + 1].toInt() and 0xFF
                val r = bgr[si + 2].toInt() and 0xFF
                val luma = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(0, 255)
                val yi = yRow + x * yPixelStride
                if (yi < yb.limit()) yb.put(yi, luma.toByte())
                if ((x and 1) == 0 && (y and 1) == 0) {
                    val col = x shr 1
                    val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val ui = uvRow + col * uPixelStride
                    val vi = vRow + col * vPixelStride
                    if (ui < ub.limit()) ub.put(ui, u.toByte())
                    if (vi < vb.limit()) vb.put(vi, v.toByte())
                }
            }
        }
        return true
    }

    private fun mirrorBgrHorizontal(bgr: ByteArray, w: Int, h: Int): ByteArray {
        val out = ByteArray(w * h * 3)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val si = (row + x) * 3
                val di = (row + (w - 1 - x)) * 3
                out[di] = bgr[si]
                out[di + 1] = bgr[si + 1]
                out[di + 2] = bgr[si + 2]
            }
        }
        return out
    }

    private fun bgrToBitmap(bgr: ByteArray, w: Int, h: Int): Bitmap {
        val argb = bgrToArgb(bgr, w, h, w, h)
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(argb, 0, w, 0, 0, w, h)
        }
    }

    private fun bitmapToBgrInto(bmp: Bitmap, bgrOut: ByteArray) {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        var j = 0
        for (i in px.indices) {
            val c = px[i]
            bgrOut[j++] = (c and 0xFF).toByte()
            bgrOut[j++] = ((c shr 8) and 0xFF).toByte()
            bgrOut[j++] = ((c shr 16) and 0xFF).toByte()
        }
    }

    // -------------------------------------------------------------------------
    // ML Kit Detection & Descriptor Extraction
    // -------------------------------------------------------------------------

    private fun isGrayscaleBitmap(bmp: Bitmap): Boolean {
        val w = bmp.width
        val h = bmp.height
        if (w < 8 || h < 8) return false
        val stepX = max(1, w / 24)
        val stepY = max(1, h / 24)
        var sumDiff = 0.0
        var lowDiffCount = 0
        var samples = 0
        var y = stepY / 2
        while (y < h) {
            var x = stepX / 2
            while (x < w) {
                val c = bmp.getPixel(x, y)
                val r = (c ushr 16) and 0xFF
                val g = (c ushr 8) and 0xFF
                val b = c and 0xFF
                val diff = max(r, max(g, b)) - min(r, min(g, b))
                sumDiff += diff
                if (diff <= 12) lowDiffCount++
                samples++
                x += stepX
            }
            y += stepY
        }
        if (samples == 0) return false
        val meanDiff = sumDiff / samples
        val lowFrac = lowDiffCount.toFloat() / samples
        return meanDiff < 5.5 && lowFrac >= 0.92f
    }

    private fun enhanceContrastForDetection(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val count = w * h
        val px = IntArray(count)
        src.getPixels(px, 0, w, 0, 0, w, h)
        var minY = 255
        var maxY = 0
        val luma = IntArray(count)
        for (i in 0 until count) {
            val c = px[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            val y = (r * 77 + g * 150 + b * 29) shr 8
            luma[i] = y
            if (y < minY) minY = y
            if (y > maxY) maxY = y
        }
        val span = (maxY - minY).coerceAtLeast(1)
        val lo = minY + (span * 0.04f).roundToInt()
        val hi = maxY - (span * 0.04f).roundToInt()
        val range = (hi - lo).coerceAtLeast(16)
        for (i in 0 until count) {
            val v = (((luma[i] - lo) * 255f) / range).roundToInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(px, 0, w, 0, 0, w, h)
        }
    }

    private data class DetectionBatch(
        val faces: List<DetectedFace>,
        val notice: String,
    )

    private fun detectBitmapWithMeta(
        bmp: Bitmap,
        minScore: Float = currentOpts.detectorScore,
        fast: Boolean = false,
    ): DetectionBatch {
        val opts = synchronized(lock) { currentOpts }
        val maxDetEdge = 1280
        val longEdge = max(bmp.width, bmp.height)
        val scaleDown = if (longEdge > maxDetEdge) maxDetEdge.toFloat() / longEdge else 1f
        val detW = (bmp.width * scaleDown).roundToInt().coerceAtLeast(16)
        val detH = (bmp.height * scaleDown).roundToInt().coerceAtLeast(16)

        var scaledDetBmp: Bitmap? = null
        var contrastDetBmp: Bitmap? = null
        return try {
            val detBmp = if (scaleDown < 1f) {
                Bitmap.createScaledBitmap(bmp, detW, detH, true).also { scaledDetBmp = it }
            } else {
                bmp
            }
            val scaleXToOrig = bmp.width.toFloat() / detBmp.width.coerceAtLeast(1)
            val scaleYToOrig = bmp.height.toFloat() / detBmp.height.coerceAtLeast(1)
            val bwImage = opts.bwDetection && isGrayscaleBitmap(detBmp)

            var faces = detectAtOrientation(detBmp, bmp, scaleXToOrig, scaleYToOrig, 0, minScore, fast)
            if (faces.isEmpty() && fast) {
                faces = detectAtOrientation(detBmp, bmp, scaleXToOrig, scaleYToOrig, 0, minScore, fast = false)
            }
            if (faces.isEmpty() && opts.bwDetection) {
                contrastDetBmp = enhanceContrastForDetection(detBmp)
                faces = detectAtOrientation(contrastDetBmp!!, bmp, scaleXToOrig, scaleYToOrig, 0, minScore, fast = false)
            }
            if (faces.isEmpty() && opts.sidewaysDetection) {
                val angles = listOf(90, 270, 180, 45, 315)
                for (deg in angles) {
                    faces = detectAtOrientation(detBmp, bmp, scaleXToOrig, scaleYToOrig, deg, minScore, fast = false)
                    if (faces.isNotEmpty()) break
                }
                if (faces.isEmpty() && opts.bwDetection && contrastDetBmp != null) {
                    for (deg in listOf(90, 270, 180)) {
                        faces = detectAtOrientation(contrastDetBmp!!, bmp, scaleXToOrig, scaleYToOrig, deg, minScore, fast = false)
                        if (faces.isNotEmpty()) break
                    }
                }
            }

            val sidewaysHit = opts.sidewaysDetection && faces.any {
                it.detectedRotDeg != 0 || abs(it.rollDeg) >= 35f
            }
            val tags = buildList {
                if (sidewaysHit) add("Sideways")
                if (bwImage) add("B&W")
            }
            DetectionBatch(faces, tags.joinToString(" · "))
        } finally {
            contrastDetBmp?.recycle()
            scaledDetBmp?.recycle()
        }
    }

    private fun detectBitmap(
        bmp: Bitmap,
        minScore: Float = currentOpts.detectorScore,
        fast: Boolean = false,
    ): List<DetectedFace> = detectBitmapWithMeta(bmp, minScore, fast).faces

    private fun detectAtOrientation(
        detBmp: Bitmap,
        origBmp: Bitmap,
        scaleXToOrig: Float,
        scaleYToOrig: Float,
        rotDeg: Int,
        minScore: Float,
        fast: Boolean,
    ): List<DetectedFace> {
        val normDeg = ((rotDeg % 360) + 360) % 360
        var rotBmp: Bitmap? = null
        return try {
            val workBmp: Bitmap
            val invToOrig = Matrix()
            if (normDeg != 0) {
                val rotMat = Matrix().apply { setRotate(normDeg.toFloat()) }
                val mappedRect = RectF(0f, 0f, detBmp.width.toFloat(), detBmp.height.toFloat())
                rotMat.mapRect(mappedRect)
                rotMat.postTranslate(-mappedRect.left, -mappedRect.top)
                rotBmp = Bitmap.createBitmap(detBmp, 0, 0, detBmp.width, detBmp.height, rotMat, true)
                workBmp = rotBmp!!
                if (!rotMat.invert(invToOrig)) return emptyList()
                invToOrig.postScale(scaleXToOrig, scaleYToOrig)
            } else {
                workBmp = detBmp
                invToOrig.setScale(scaleXToOrig, scaleYToOrig)
            }

            val rawFaces: List<Face> = try {
                val img = InputImage.fromBitmap(workBmp, 0)
                Tasks.await(getDetector(fast).process(img), 4, TimeUnit.SECONDS)
            } catch (_: Throwable) {
                emptyList()
            }
            if (rawFaces.isEmpty()) return emptyList()

            val rw = workBmp.width.toFloat()
            val rh = workBmp.height.toFloat()
            val origW = origBmp.width.toFloat()
            val origH = origBmp.height.toFloat()
            val out = ArrayList<DetectedFace>(rawFaces.size)

            fun mapPtToOrig(pt: PointF): PointF {
                val arr = floatArrayOf(pt.x, pt.y)
                invToOrig.mapPoints(arr)
                return PointF(
                    arr[0].coerceIn(0f, origW - 1f),
                    arr[1].coerceIn(0f, origH - 1f),
                )
            }

            for (f in rawFaces) {
                val rotBox = RectF(
                    f.boundingBox.left.toFloat().coerceIn(0f, rw - 1f),
                    f.boundingBox.top.toFloat().coerceIn(0f, rh - 1f),
                    f.boundingBox.right.toFloat().coerceIn(1f, rw),
                    f.boundingBox.bottom.toFloat().coerceIn(1f, rh),
                )
                if (rotBox.width() < 6f || rotBox.height() < 6f) continue

                val leLandmark = f.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val reLandmark = f.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val noseLandmark = f.getLandmark(FaceLandmark.NOSE_BASE)?.position
                val mlLandmark = f.getLandmark(FaceLandmark.MOUTH_LEFT)?.position
                val mrLandmark = f.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position
                val mbLandmark = f.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
                val lcLandmark = f.getLandmark(FaceLandmark.LEFT_CHEEK)?.position
                val rcLandmark = f.getLandmark(FaceLandmark.RIGHT_CHEEK)?.position

                val lmCount = listOf(leLandmark, reLandmark, noseLandmark, mlLandmark, mrLandmark, mbLandmark).count { it != null }
                val areaRatio = (rotBox.width() * rotBox.height()) / (rw * rh).coerceAtLeast(1f)
                val confidence = (0.74f + min(0.20f, sqrt(areaRatio) * 0.9f) + min(0.05f, lmCount * 0.01f))
                    .coerceIn(0.55f, 0.99f)
                if (confidence < minScore) continue

                // Synthesize missing eyes/mouth/nose in upright workBmp coords before orientation checks
                val rotRawLe = leLandmark
                    ?: if (reLandmark != null) PointF((rotBox.left + rotBox.right - reLandmark.x).coerceIn(rotBox.left, rotBox.right), reLandmark.y)
                    else PointF(rotBox.left + rotBox.width() * 0.34f, rotBox.top + rotBox.height() * 0.38f)
                val rotRawRe = reLandmark
                    ?: if (leLandmark != null) PointF((rotBox.left + rotBox.right - leLandmark.x).coerceIn(rotBox.left, rotBox.right), leLandmark.y)
                    else PointF(rotBox.left + rotBox.width() * 0.66f, rotBox.top + rotBox.height() * 0.38f)
                val rotNose = noseLandmark ?: PointF(rotBox.centerX(), rotBox.top + rotBox.height() * 0.56f)

                val rotRawMl = mlLandmark ?: PointF(rotBox.left + rotBox.width() * 0.34f, rotBox.top + rotBox.height() * 0.76f)
                val rotRawMr = mrLandmark ?: PointF(rotBox.left + rotBox.width() * 0.66f, rotBox.top + rotBox.height() * 0.76f)
                val rotMouthBottom = mbLandmark ?: PointF(
                    (rotRawMl.x + rotRawMr.x) * 0.5f,
                    (rotRawMl.y + rotRawMr.y) * 0.5f + rotBox.height() * 0.05f,
                )
                val rotMouth = PointF(
                    (rotRawMl.x + rotRawMr.x) * 0.5f,
                    ((rotRawMl.y + rotRawMr.y) * 0.5f + rotMouthBottom.y) * 0.5f,
                )

                // Anatomical viewer-left vs viewer-right using 2D cross product (R - L) x (Mouth - EyeMid) >= 0.
                // Remains invariant even on steep head roll!
                val eyeMidRot = PointF((rotRawLe.x + rotRawRe.x) * 0.5f, (rotRawLe.y + rotRawRe.y) * 0.5f)
                val mx = rotMouth.x - eyeMidRot.x
                val my = rotMouth.y - eyeMidRot.y
                fun orientPair(a: PointF, b: PointF): Pair<PointF, PointF> {
                    val cross = (b.x - a.x) * my - (b.y - a.y) * mx
                    return if (cross >= 0f) a to b else b to a
                }

                val (rotViewerLeftEye, rotViewerRightEye) = orientPair(rotRawLe, rotRawRe)
                val (rotMouthLeft, rotMouthRight) = orientPair(rotRawMl, rotRawMr)
                val rotRawLc = lcLandmark ?: PointF(rotBox.left + rotBox.width() * 0.24f, rotBox.top + rotBox.height() * 0.60f)
                val rotRawRc = rcLandmark ?: PointF(rotBox.left + rotBox.width() * 0.76f, rotBox.top + rotBox.height() * 0.60f)
                val (rotLeftCheek, rotRightCheek) = orientPair(rotRawLc, rotRawRc)

                val rotContour = synthesizeFaceContour(rotBox, rotViewerLeftEye, rotViewerRightEye, rotMouthBottom)
                val rotChin = rotContour.getOrElse(5) { PointF(rotMouth.x, rotBox.bottom - rotBox.height() * 0.03f) }
                val rotForehead = rotContour.getOrElse(15) { PointF(eyeMidRot.x, rotBox.top + rotBox.height() * 0.14f) }

                // Transform bounding box and all landmarks back into original bitmap space
                val origBox = RectF(rotBox)
                invToOrig.mapRect(origBox)
                origBox.left = origBox.left.coerceIn(0f, origW - 1f)
                origBox.top = origBox.top.coerceIn(0f, origH - 1f)
                origBox.right = origBox.right.coerceIn(origBox.left + 1f, origW)
                origBox.bottom = origBox.bottom.coerceIn(origBox.top + 1f, origH)

                val viewerLeftEye = mapPtToOrig(rotViewerLeftEye)
                val viewerRightEye = mapPtToOrig(rotViewerRightEye)
                val eyeRoll = Math.toDegrees(
                    atan2(
                        (viewerRightEye.y - viewerLeftEye.y).toDouble(),
                        (viewerRightEye.x - viewerLeftEye.x).toDouble(),
                    )
                ).toFloat()

                val nose = mapPtToOrig(rotNose)
                val mouth = mapPtToOrig(rotMouth)
                val viewerMouthLeft = mapPtToOrig(rotMouthLeft)
                val viewerMouthRight = mapPtToOrig(rotMouthRight)
                val mouthBottom = mapPtToOrig(rotMouthBottom)
                val viewerLeftCheek = mapPtToOrig(rotLeftCheek)
                val viewerRightCheek = mapPtToOrig(rotRightCheek)
                val chin = mapPtToOrig(rotChin)
                val forehead = mapPtToOrig(rotForehead)
                val contour = rotContour.map(::mapPtToOrig)

                val emb = computeEmbedding(
                    bmp = origBmp,
                    leftEye = viewerLeftEye,
                    rightEye = viewerRightEye,
                    nose = nose,
                    mouthLeft = viewerMouthLeft,
                    mouthRight = viewerMouthRight,
                    mouth = mouth,
                )
                out += DetectedFace(
                    box = origBox,
                    score = confidence,
                    leftEye = viewerLeftEye,
                    rightEye = viewerRightEye,
                    nose = nose,
                    mouthCenter = mouth,
                    mouthLeft = viewerMouthLeft,
                    mouthRight = viewerMouthRight,
                    mouthBottom = mouthBottom,
                    leftCheek = viewerLeftCheek,
                    rightCheek = viewerRightCheek,
                    chin = chin,
                    forehead = forehead,
                    faceContour = contour,
                    rollDeg = eyeRoll,
                    pitchDeg = f.headEulerAngleX,
                    yawDeg = f.headEulerAngleY,
                    embedding = emb,
                    detectedRotDeg = normDeg,
                )
            }
            out.sortByDescending { it.box.width() * it.box.height() }
            out
        } finally {
            rotBmp?.recycle()
        }
    }

    private fun synthesizeFaceContour(
        box: RectF,
        leftEye: PointF,
        rightEye: PointF,
        mouthBottom: PointF,
    ): List<PointF> {
        val eyeMidX = (leftEye.x + rightEye.x) * 0.5f
        val eyeMidY = (leftEye.y + rightEye.y) * 0.5f
        val eyeDist = hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y).coerceAtLeast(box.width() * 0.22f)
        val downX = mouthBottom.x - eyeMidX
        val downY = mouthBottom.y - eyeMidY
        val downLen = hypot(downX, downY).coerceAtLeast(box.height() * 0.30f)

        val ux = (rightEye.x - leftEye.x) / eyeDist
        val uy = (rightEye.y - leftEye.y) / eyeDist
        val vx = downX / downLen
        val vy = downY / downLen

        val cx = eyeMidX + vx * downLen * 0.48f
        val cy = eyeMidY + vy * downLen * 0.48f
        val rx = max(box.width() * 0.43f, eyeDist * 1.18f)
        val ry = max(box.height() * 0.48f, downLen * 1.12f)
        return List(20) { i ->
            val a = (2.0 * Math.PI * i) / 20.0
            val sx = cos(a).toFloat()
            val sy = sin(a).toFloat()
            // Taper jawline slightly toward chin (sy > 0)
            val jawTaper = if (sy > 0f) 1f - 0.18f * sy * sy else 1f
            val lx = rx * sx * jawTaper
            val ly = ry * sy
            PointF(cx + ux * lx + vx * ly, cy + uy * lx + vy * ly)
        }
    }

    /**
     * Alignment-normalized, illumination- & B&W-invariant 512-D facial identity descriptor:
     *   - 256 floats: 16x16 zero-mean/unit-variance inner-oval luminance patch
     *   - 64  floats: 8x8 coarse facial luminance structure
     *   - 128 floats: 4x4 x 8-bin Sobel oriented gradient histograms (edge/contour identity)
     *   - 64  floats: pose-invariant eye/nose/mouth canonical geometry proportions
     */
    private fun computeEmbedding(
        bmp: Bitmap,
        leftEye: PointF,
        rightEye: PointF,
        nose: PointF,
        mouthLeft: PointF,
        mouthRight: PointF,
        mouth: PointF,
    ): FloatArray {
        val patchSize = 32
        val patch = Bitmap.createBitmap(patchSize, patchSize, Bitmap.Config.ARGB_8888)
        val px = IntArray(patchSize * patchSize)
        try {
            val eyeMidX = (leftEye.x + rightEye.x) * 0.5f
            val eyeMidY = (leftEye.y + rightEye.y) * 0.5f
            val eyeDist = hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y).coerceAtLeast(4f)
            val rollDeg = Math.toDegrees(
                atan2((rightEye.y - leftEye.y).toDouble(), (rightEye.x - leftEye.x).toDouble())
            ).toFloat()
            val scale = (patchSize * 0.40f) / eyeDist
            val m = Matrix().apply {
                postTranslate(-eyeMidX, -eyeMidY)
                postRotate(-rollDeg)
                postScale(scale, scale)
                postTranslate(patchSize * 0.5f, patchSize * 0.36f)
            }
            Canvas(patch).drawBitmap(
                bmp,
                m,
                Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
            )
            patch.getPixels(px, 0, patchSize, 0, 0, patchSize, patchSize)
        } finally {
            patch.recycle()
        }

        // Convert to grayscale luminance & apply inner-oval mask
        val luma = FloatArray(patchSize * patchSize)
        val ovalMask = BooleanArray(patchSize * patchSize)
        var sumL = 0.0
        var sumL2 = 0.0
        var ovalCount = 0
        for (y in 0 until patchSize) {
            val dy = (y - 15.5f) / 14.5f
            for (x in 0 until patchSize) {
                val dx = (x - 15.5f) / 12.2f
                val i = y * patchSize + x
                val c = px[i]
                val r = ((c ushr 16) and 0xFF).toFloat()
                val g = ((c ushr 8) and 0xFF).toFloat()
                val b = (c and 0xFF).toFloat()
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                luma[i] = lum
                if (dx * dx + dy * dy <= 1.0f) {
                    ovalMask[i] = true
                    sumL += lum
                    sumL2 += lum * lum
                    ovalCount++
                }
            }
        }
        val nInv = 1.0 / ovalCount.coerceAtLeast(1)
        val meanL = (sumL * nInv).toFloat()
        val stdL = sqrt((sumL2 * nInv - meanL * meanL).coerceAtLeast(16.0)).toFloat()
        val normL = FloatArray(patchSize * patchSize) { i ->
            if (ovalMask[i]) ((luma[i] - meanL) / stdL).coerceIn(-3f, 3f) else 0f
        }

        // Sub-block 1: 16x16 fine normalized appearance (256 floats)
        val app16 = FloatArray(256)
        for (gy in 0 until 16) {
            for (gx in 0 until 16) {
                val y0 = gy * 2
                val x0 = gx * 2
                app16[gy * 16 + gx] = (
                    normL[y0 * 32 + x0] + normL[y0 * 32 + x0 + 1] +
                    normL[(y0 + 1) * 32 + x0] + normL[(y0 + 1) * 32 + x0 + 1]
                ) * 0.25f
            }
        }

        // Sub-block 2: 8x8 coarse facial bone structure (64 floats)
        val app8 = FloatArray(64)
        for (gy in 0 until 8) {
            for (gx in 0 until 8) {
                var s = 0f
                for (yy in gy * 4 until gy * 4 + 4) {
                    for (xx in gx * 4 until gx * 4 + 4) {
                        s += normL[yy * 32 + xx]
                    }
                }
                app8[gy * 8 + gx] = s / 16f
            }
        }

        // Sub-block 3: 4x4 x 8-bin Sobel oriented gradient histograms (128 floats)
        val hog128 = FloatArray(128)
        for (y in 1 until patchSize - 1) {
            val cy = (y * 4) / patchSize
            for (x in 1 until patchSize - 1) {
                val i = y * patchSize + x
                if (!ovalMask[i]) continue
                val cx = (x * 4) / patchSize
                val gx = -normL[i - 33] + normL[i - 31] - 2f * normL[i - 1] + 2f * normL[i + 1] - normL[i + 31] + normL[i + 33]
                val gy = -normL[i - 33] - 2f * normL[i - 32] - normL[i - 31] + normL[i + 31] + 2f * normL[i + 32] + normL[i + 33]
                val mag = hypot(gx, gy)
                if (mag > 1e-4f) {
                    var ang = atan2(gy.toDouble(), gx.toDouble())
                    if (ang < 0) ang += Math.PI
                    val bin = ((ang / Math.PI) * 8.0).toInt().coerceIn(0, 7)
                    hog128[(cy * 4 + cx) * 8 + bin] += mag
                }
            }
        }

        // Sub-block 4: Rotation/scale-invariant facial geometry ratios (64 floats)
        val eyeMidX = (leftEye.x + rightEye.x) * 0.5f
        val eyeMidY = (leftEye.y + rightEye.y) * 0.5f
        val eyeDist = hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y).coerceAtLeast(4f)
        val ux = (rightEye.x - leftEye.x) / eyeDist
        val uy = (rightEye.y - leftEye.y) / eyeDist
        val vx = -uy
        val vy = ux
        fun canon(p: PointF): Pair<Float, Float> {
            val dx = p.x - eyeMidX
            val dy = p.y - eyeMidY
            return ((dx * ux + dy * uy) / eyeDist) to ((dx * vx + dy * vy) / eyeDist)
        }
        val (nx, ny) = canon(nose)
        val (mx, my) = canon(mouth)
        val (mlx, mly) = canon(mouthLeft)
        val (mrx, mry) = canon(mouthRight)
        val mouthW = hypot(mrx - mlx, mry - mly)
        val dLeN = hypot(nose.x - leftEye.x, nose.y - leftEye.y) / eyeDist
        val dReN = hypot(nose.x - rightEye.x, nose.y - rightEye.y) / eyeDist
        val dLeM = hypot(mouthLeft.x - leftEye.x, mouthLeft.y - leftEye.y) / eyeDist
        val dReM = hypot(mouthRight.x - rightEye.x, mouthRight.y - rightEye.y) / eyeDist
        val geomBase = floatArrayOf(
            nx, ny - 0.55f,
            mx, my - 1.05f,
            mouthW - 0.78f,
            (my - ny) - 0.50f,
            dLeN - dReN,
            dLeM - dReM,
            (mrx - mlx) - 0.78f,
            (mly - mry),
        )
        val geom64 = FloatArray(64) { geomBase[it % geomBase.size] }

        fun unitNorm(arr: FloatArray) {
            var n2 = 0.0
            for (v in arr) n2 += v * v
            if (n2 > 1e-12) {
                val inv = (1.0 / sqrt(n2)).toFloat()
                for (i in arr.indices) arr[i] *= inv
            }
        }
        unitNorm(app16)
        unitNorm(app8)
        unitNorm(hog128)
        unitNorm(geom64)

        val emb = FloatArray(512)
        for (i in 0 until 256) emb[i] = app16[i] * 0.42f
        for (i in 0 until 64) emb[256 + i] = app8[i] * 0.24f
        for (i in 0 until 128) emb[320 + i] = hog128[i] * 0.30f
        for (i in 0 until 64) emb[448 + i] = geom64[i] * 0.16f
        unitNorm(emb)
        return emb
    }

    private fun cosineDist(a: FloatArray, b: FloatArray): Float {
        if (a.size != 512 || b.size != 512) return 1f
        var dot = 0.0
        for (i in 0 until 512) dot += a[i] * b[i]
        return ((1.0 - dot) * 0.5).toFloat().coerceIn(0f, 1f)
    }

    private fun extractSourceFace(
        bmp: Bitmap,
        face: DetectedFace,
        mesh: OfflineVisionEngine.MeshData?,
    ): SourceFace {
        val patchSize = 256
        val patch = Bitmap.createBitmap(patchSize, patchSize, Bitmap.Config.ARGB_8888)
        val c = Canvas(patch)

        val cx = (face.leftEye.x + face.rightEye.x) * 0.5f
        val cy = (face.leftEye.y + face.rightEye.y) * 0.5f
        val eyeDist = hypot(face.rightEye.x - face.leftEye.x, face.rightEye.y - face.leftEye.y)
            .coerceAtLeast(face.box.width() * 0.28f)
        val targetEyeDist = patchSize * 0.36f
        val scale = targetEyeDist / eyeDist

        val m = Matrix()
        m.postTranslate(-cx, -cy)
        m.postRotate(-face.rollDeg)
        m.postScale(scale, scale)
        m.postTranslate(patchSize * 0.5f, patchSize * 0.38f)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        c.drawBitmap(bmp, m, paint)

        fun mapPt(pt: PointF): PointF {
            val arr = floatArrayOf(pt.x, pt.y)
            m.mapPoints(arr)
            return PointF(arr[0], arr[1])
        }

        val patchMesh = mesh?.let { OfflineVisionEngine.transformMesh(it, m) }
        val arcEmb = OnnxVisionEngine.extractArcFaceEmbedding(
            bmp = bmp,
            leftEye = face.leftEye,
            rightEye = face.rightEye,
            nose = face.nose,
            mouthLeft = face.mouthLeft,
            mouthRight = face.mouthRight,
        )

        return SourceFace(
            patch = patch,
            leftEye = mapPt(face.leftEye),
            rightEye = mapPt(face.rightEye),
            nose = mapPt(face.nose),
            mouthLeft = mapPt(face.mouthLeft),
            mouthRight = mapPt(face.mouthRight),
            mouthBottom = mapPt(face.mouthBottom),
            leftCheek = mapPt(face.leftCheek),
            rightCheek = mapPt(face.rightCheek),
            chin = mapPt(face.chin),
            forehead = mapPt(face.forehead),
            embedding = face.embedding,
            mesh = patchMesh,
            arcFaceEmb = arcEmb,
        )
    }

    // -------------------------------------------------------------------------
    // Sources & Assignments
    // -------------------------------------------------------------------------

    fun detectFaces(bgr: ByteArray, w: Int, h: Int): FloatArray {
        if (w <= 0 || h <= 0 || bgr.size < w * h * 3) return FloatArray(0)
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val batch = detectBitmapWithMeta(bmp)
            lastTargetNotice = batch.notice
            val faces = batch.faces
            val res = FloatArray(faces.size * 5)
            faces.forEachIndexed { idx, f ->
                val o = idx * 5
                res[o] = f.box.left
                res[o + 1] = f.box.top
                res[o + 2] = f.box.right
                res[o + 3] = f.box.bottom
                res[o + 4] = f.score
            }
            res
        } finally {
            bmp.recycle()
        }
    }

    fun setSource(bgr: ByteArray, w: Int, h: Int): Boolean {
        if (w <= 0 || h <= 0 || bgr.size < w * h * 3) {
            errorMsg = "invalid source buffer"
            return false
        }
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val batch = detectBitmapWithMeta(bmp, minScore = 0.25f)
            val faces = batch.faces
            lastSourceNotice = batch.notice
            if (faces.isEmpty()) {
                errorMsg = "no face detected in source image"
                return false
            }
            val bestFace = faces.first()
            val fallbackRots = if (bestFace.detectedRotDeg != 0) listOf(bestFace.detectedRotDeg) else emptyList()
            val meshes = OfflineVisionEngine.detectMeshes(bmp, fallbackOrientations = fallbackRots)
            val bestMesh = OfflineVisionEngine.matchMeshToBox(meshes, bestFace.box)
            val src = extractSourceFace(bmp, bestFace, bestMesh)
            synchronized(lock) {
                sourceFaces.clear()
                sourceFaces.add(src)
                activeSourceIndex = 0
            }
            true
        } finally {
            bmp.recycle()
        }
    }

    fun addSource(bgr: ByteArray, w: Int, h: Int): Int {
        if (w <= 0 || h <= 0 || bgr.size < w * h * 3) {
            errorMsg = "invalid source buffer"
            return -1
        }
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val batch = detectBitmapWithMeta(bmp, minScore = 0.25f)
            val faces = batch.faces
            if (batch.notice.isNotBlank()) {
                lastSourceNotice = listOf(lastSourceNotice, batch.notice)
                    .filter { it.isNotBlank() }
                    .flatMap { it.split(" · ") }
                    .distinct()
                    .joinToString(" · ")
            }
            if (faces.isEmpty()) {
                errorMsg = "no face detected in source image"
                return -1
            }
            val bestFace = faces.first()
            val fallbackRots = if (bestFace.detectedRotDeg != 0) listOf(bestFace.detectedRotDeg) else emptyList()
            val meshes = OfflineVisionEngine.detectMeshes(bmp, fallbackOrientations = fallbackRots)
            val bestMesh = OfflineVisionEngine.matchMeshToBox(meshes, bestFace.box)
            val src = extractSourceFace(bmp, bestFace, bestMesh)
            synchronized(lock) {
                sourceFaces.add(src)
                sourceFaces.lastIndex
            }
        } finally {
            bmp.recycle()
        }
    }

    fun setActiveSource(index: Int) {
        synchronized(lock) {
            if (sourceFaces.isEmpty()) return
            activeSourceIndex = index.coerceIn(0, sourceFaces.lastIndex)
            val sel = selectedEmbedding ?: return
            if (faceAssignEnabled) {
                val existing = assignments.indexOfFirst { cosineDist(it.embedding, sel) < 0.28f }
                if (existing >= 0) {
                    assignments[existing] = assignments[existing].copy(
                        sourceSlot = activeSourceIndex, keepOriginal = false
                    )
                } else {
                    assignments.add(FaceAssignment(sel, activeSourceIndex, keepOriginal = false))
                }
            }
        }
    }

    fun setSwapEnabled(enabled: Boolean) {
        synchronized(lock) { swapEnabled = enabled }
    }

    fun setSwapLargestOnly(largestOnly: Boolean) {
        synchronized(lock) { swapLargestOnly = largestOnly }
    }

    fun setFaceAssignEnabled(enabled: Boolean) {
        synchronized(lock) {
            faceAssignEnabled = enabled
            if (!enabled) {
                selectedEmbedding = null
                lastSelectionBox = FloatArray(0)
            }
        }
    }

    fun setSelectedFaceKeepOriginal(keep: Boolean) {
        synchronized(lock) {
            val sel = selectedEmbedding ?: return
            val idx = assignments.indexOfFirst { cosineDist(it.embedding, sel) < 0.28f }
            if (idx >= 0) {
                assignments[idx] = assignments[idx].copy(keepOriginal = keep)
            } else {
                assignments.add(FaceAssignment(sel, activeSourceIndex, keepOriginal = keep))
            }
        }
    }

    fun assignFaceAt(
        bgr: ByteArray, w: Int, h: Int,
        x: Float, y: Float, sourceSlot: Int, keepOriginal: Boolean,
    ): FloatArray {
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val faces = detectBitmap(bmp)
            val hit = findFaceAt(faces, x, y) ?: return FloatArray(0)
            synchronized(lock) {
                val idx = assignments.indexOfFirst { cosineDist(it.embedding, hit.embedding) < 0.28f }
                if (idx >= 0) {
                    assignments[idx] = FaceAssignment(hit.embedding, sourceSlot, keepOriginal)
                } else {
                    assignments.add(FaceAssignment(hit.embedding, sourceSlot, keepOriginal))
                }
            }
            hit.embedding
        } finally {
            bmp.recycle()
        }
    }

    fun restoreFaceAssignment(embedding: FloatArray, sourceSlot: Int, keepOriginal: Boolean): Boolean {
        if (embedding.size != 512) return false
        synchronized(lock) {
            val idx = assignments.indexOfFirst { cosineDist(it.embedding, embedding) < 0.28f }
            if (idx >= 0) {
                assignments[idx] = FaceAssignment(embedding.copyOf(), sourceSlot, keepOriginal)
            } else {
                assignments.add(FaceAssignment(embedding.copyOf(), sourceSlot, keepOriginal))
            }
        }
        return true
    }

    fun requestFaceAssignment(dispX: Float, dispY: Float, sourceSlot: Int, keepOriginal: Boolean) {
        synchronized(lock) {
            pendingAssign = PendingAssign(dispX, dispY, sourceSlot, keepOriginal)
            lastAssignResult = FloatArray(0)
        }
    }

    fun takeAssignmentResult(): FloatArray = synchronized(lock) {
        val out = lastAssignResult
        if (out.isNotEmpty()) lastAssignResult = FloatArray(0)
        out
    }

    fun takeSelectionBox(): FloatArray = synchronized(lock) { lastSelectionBox }

    fun clearFaceSourceAssignments() {
        synchronized(lock) {
            assignments.clear()
            selectedEmbedding = null
            lastSelectionBox = FloatArray(0)
        }
    }

    fun setReferenceFaceAt(bgr: ByteArray, w: Int, h: Int, x: Float, y: Float): FloatArray {
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val faces = detectBitmap(bmp)
            val hit = findFaceAt(faces, x, y) ?: return FloatArray(0)
            synchronized(lock) { referenceEmbedding = hit.embedding }
            floatArrayOf(hit.box.left, hit.box.top, hit.box.right, hit.box.bottom, hit.score)
        } finally {
            bmp.recycle()
        }
    }

    fun clearReferenceFace() {
        synchronized(lock) { referenceEmbedding = null }
    }

    fun hasReferenceFace(): Boolean = synchronized(lock) { referenceEmbedding != null }

    fun addLipReferenceFaceAt(bgr: ByteArray, w: Int, h: Int, x: Float, y: Float): FloatArray {
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val faces = detectBitmap(bmp)
            val hit = findFaceAt(faces, x, y) ?: return FloatArray(0)
            synchronized(lock) {
                lipReferenceEmbeddings.add(hit.embedding)
                val idx = lipReferenceEmbeddings.lastIndex
                floatArrayOf(hit.box.left, hit.box.top, hit.box.right, hit.box.bottom, idx.toFloat())
            }
        } finally {
            bmp.recycle()
        }
    }

    fun removeLipReferenceAt(index: Int): Boolean = synchronized(lock) {
        if (index !in lipReferenceEmbeddings.indices) return false
        lipReferenceEmbeddings.removeAt(index)
        true
    }

    fun clearLipReferenceFace() {
        synchronized(lock) { lipReferenceEmbeddings.clear() }
    }

    fun hasLipReferenceFace(): Boolean = synchronized(lock) { lipReferenceEmbeddings.isNotEmpty() }

    fun lipReferenceEmbedding(index: Int): FloatArray? = synchronized(lock) {
        lipReferenceEmbeddings.getOrNull(index)?.copyOf()
    }

    fun setLipReferences(flat: FloatArray, count: Int): Boolean = synchronized(lock) {
        lipReferenceEmbeddings.clear()
        if (count <= 0) return true
        if (flat.size < count * 512) return false
        for (i in 0 until count) {
            lipReferenceEmbeddings.add(flat.copyOfRange(i * 512, (i + 1) * 512))
        }
        true
    }

    private fun findFaceAt(faces: List<DetectedFace>, x: Float, y: Float): DetectedFace? {
        val inside = faces.filter {
            x >= it.box.left && x <= it.box.right && y >= it.box.top && y <= it.box.bottom
        }
        if (inside.isNotEmpty()) {
            return inside.minByOrNull { hypot(it.box.centerX() - x, it.box.centerY() - y) }
        }
        return faces.minByOrNull { hypot(it.box.centerX() - x, it.box.centerY() - y) }
            ?.takeIf { hypot(it.box.centerX() - x, it.box.centerY() - y) < it.box.width() * 0.8f }
    }

    // -------------------------------------------------------------------------
    // Frame Processing (Still / Video / Live / Portrait)
    // -------------------------------------------------------------------------

    fun setAudio(samples: ShortArray, channels: Int, sampleRate: Int, fps: Double): Boolean {
        if (samples.isEmpty() || channels <= 0 || sampleRate <= 0 || fps <= 0.0) {
            synchronized(lock) {
                audioFrameEnergy = FloatArray(0)
                audioTotalFrames = 0
            }
            return false
        }
        val ch = channels.coerceAtLeast(1)
        val totalMonoSamples = samples.size / ch
        val samplesPerFrame = (sampleRate / fps).coerceAtLeast(1.0)
        val totalFrames = max(1, (totalMonoSamples / samplesPerFrame).toInt())
        val energy = FloatArray(totalFrames)
        for (f in 0 until totalFrames) {
            val s0 = (f * samplesPerFrame).toInt().coerceIn(0, totalMonoSamples)
            val s1 = ((f + 1) * samplesPerFrame).toInt().coerceIn(s0, totalMonoSamples)
            var sumSq = 0.0
            var n = 0
            var idx = s0 * ch
            while (idx < s1 * ch && idx < samples.size) {
                val v = samples[idx] / 32768.0
                sumSq += v * v
                n++
                idx += ch
            }
            val rms = if (n > 0) sqrt(sumSq / n).toFloat() else 0f
            energy[f] = (rms * 4.5f).coerceIn(0f, 1f)
        }
        synchronized(lock) {
            audioFrameEnergy = energy
            audioTotalFrames = totalFrames
        }
        return true
    }

    fun melWindowTotal(): Int = synchronized(lock) { audioTotalFrames }

    fun processFrame(bgr: ByteArray, w: Int, h: Int): Int = processFrameAt(bgr, w, h, 0)

    fun processFrameAt(bgr: ByteArray, w: Int, h: Int, frameIndex: Int): Int {
        if (w <= 0 || h <= 0 || bgr.size < w * h * 3) return -1
        val t0 = System.nanoTime()
        val bmp = bgrToBitmap(bgr, w, h)
        return try {
            val tDet0 = System.nanoTime()
            val batch = detectBitmapWithMeta(bmp)
            val faces = batch.faces
            lastTargetNotice = batch.notice
            val fallbackRots = faces.mapNotNull { f -> f.detectedRotDeg.takeIf { it != 0 } }.distinct()
            val meshes = if (faces.isNotEmpty()) {
                OfflineVisionEngine.detectMeshes(bmp, fallbackOrientations = fallbackRots)
            } else emptyList()
            val segMask = if (faces.isNotEmpty()) OfflineVisionEngine.segmentPerson(bmp, stream = false) else null
            val detMs = (System.nanoTime() - tDet0) / 1_000_000L

            val noticeTag = if (batch.notice.isNotBlank()) " [${batch.notice}]" else ""
            if (faces.isEmpty()) {
                lastTimingLine = "detect=${detMs}ms swap=0ms$noticeTag"
                return 0
            }

            val opts: SwapOptions
            val assignOn: Boolean
            val largestOnly: Boolean
            val swapOn: Boolean
            val activeSlot: Int
            val slots: List<SourceFace>
            val assignList: List<FaceAssignment>
            val lipList: List<FloatArray>
            val refEmb: FloatArray?
            val mouthEnergy: Float

            synchronized(lock) {
                opts = currentOpts
                assignOn = faceAssignEnabled
                largestOnly = swapLargestOnly
                swapOn = swapEnabled
                activeSlot = activeSourceIndex
                slots = sourceFaces.toList()
                assignList = assignments.toList()
                lipList = lipReferenceEmbeddings.toList()
                refEmb = referenceEmbedding
                mouthEnergy = if (frameIndex in audioFrameEnergy.indices) audioFrameEnergy[frameIndex] else 0f
            }

            val canvas = Canvas(bmp)
            var changed = false
            for ((idx, face) in faces.withIndex()) {
                if (largestOnly && idx > 0 && !assignOn) continue
                if (refEmb != null && cosineDist(face.embedding, refEmb) > opts.referenceDistance) {
                    continue
                }

                if (swapOn && slots.isNotEmpty()) {
                    val chosenSlot: Int? = if (assignOn) {
                        val matched = assignList.minByOrNull { cosineDist(it.embedding, face.embedding) }
                            ?.takeIf { cosineDist(it.embedding, face.embedding) <= opts.referenceDistance }
                        if (matched != null) {
                            if (matched.keepOriginal) null else matched.sourceSlot
                        } else {
                            activeSlot
                        }
                    } else {
                        activeSlot
                    }
                    val src = chosenSlot?.let { slots.getOrNull(it) }
                    if (src != null) {
                        val tgtMesh = OfflineVisionEngine.matchMeshToBox(meshes, face.box)
                        compositeSwappedFace(canvas, bmp, face, src, opts, tgtMesh, segMask, useLaplacian = true)
                        changed = true
                    }
                }

                if (opts.faceEdit && opts.editor.any { abs(it) > 0.01f }) {
                    applyFaceEditRegion(canvas, bmp, face, opts)
                    changed = true
                }

                if (opts.lipSync && mouthEnergy > 0.03f) {
                    val lipMatches = lipList.isEmpty() || lipList.any {
                        cosineDist(it, face.embedding) <= opts.referenceDistance
                    }
                    if (lipMatches) {
                        applyLipSyncModulation(canvas, bmp, face, mouthEnergy, opts.lipSyncWeight)
                        changed = true
                    }
                }
            }

            if (changed) bitmapToBgrInto(bmp, bgr)
            val totalMs = (System.nanoTime() - t0) / 1_000_000L
            lastTimingLine = "detect=${detMs}ms swap=${(totalMs - detMs).coerceAtLeast(0)}ms$noticeTag"
            faces.size
        } finally {
            bmp.recycle()
        }
    }

    fun liveFrame(
        yBuf: ByteBuffer, yStride: Int,
        uBuf: ByteBuffer, uStride: Int, uPix: Int,
        vBuf: ByteBuffer, vStride: Int, vPix: Int,
        w: Int, h: Int,
        bmp: Bitmap, dstW: Int, dstH: Int,
        mirrorRecording: Boolean,
        bgrOut: ByteArray?,
        originalOut: ByteArray?,
        boxesOut: FloatArray?,
    ): Int {
        val (upBgr, dims) = yuvBuffersToRotatedBgr(
            yBuf, yStride, uBuf, uStride, uPix, vBuf, vStride, vPix, w, h, 0
        )
        val upW = dims.first
        val upH = dims.second

        if (originalOut != null && originalOut.size >= upBgr.size) {
            upBgr.copyInto(originalOut, 0, 0, upBgr.size)
        }

        val workBmp = bgrToBitmap(upBgr, upW, upH)
        return try {
            val shouldDetect: Boolean
            val period: Int
            synchronized(lock) {
                period = trackPeriod
                liveFrameCounter++
                shouldDetect = period <= 1 || cachedLiveFaces.isEmpty() || (liveFrameCounter % period == 1)
            }

            val faces: List<DetectedFace>
            val meshes: List<OfflineVisionEngine.MeshData>
            val segMask: OfflineVisionEngine.SegMask?
            if (shouldDetect) {
                val batch = detectBitmapWithMeta(workBmp, fast = period > 1)
                faces = batch.faces
                lastTargetNotice = batch.notice
                val fallbackRots = faces.mapNotNull { f -> f.detectedRotDeg.takeIf { it != 0 } }.distinct()
                meshes = if (faces.isNotEmpty()) {
                    OfflineVisionEngine.detectMeshes(workBmp, fallbackOrientations = fallbackRots)
                } else emptyList()
                segMask = if (faces.isNotEmpty()) OfflineVisionEngine.segmentPerson(workBmp, stream = true) else null
                synchronized(lock) {
                    cachedLiveFaces = faces
                    cachedLiveMeshes = meshes
                    cachedLiveSeg = segMask
                }
            } else {
                synchronized(lock) {
                    faces = cachedLiveFaces
                    meshes = cachedLiveMeshes
                    segMask = cachedLiveSeg
                }
            }

            // Resolve queued assignment tap (sent in display dstW x dstH coordinates)
            val scaleXToDisp = dstW.toFloat() / upW.coerceAtLeast(1)
            val scaleYToDisp = dstH.toFloat() / upH.coerceAtLeast(1)
            synchronized(lock) {
                val req = pendingAssign
                if (req != null) {
                    pendingAssign = null
                    val rawX = req.dispX / scaleXToDisp
                    val rawY = req.dispY / scaleYToDisp
                    val hit = findFaceAt(faces, rawX, rawY)
                    if (hit == null) {
                        selectedEmbedding = null
                        lastSelectionBox = FloatArray(0)
                        lastAssignResult = floatArrayOf(-1f)
                    } else {
                        selectedEmbedding = hit.embedding
                        val idx = assignments.indexOfFirst { cosineDist(it.embedding, hit.embedding) < 0.28f }
                        if (idx >= 0) {
                            assignments[idx] = FaceAssignment(hit.embedding, req.sourceSlot, req.keepOriginal)
                        } else {
                            assignments.add(FaceAssignment(hit.embedding, req.sourceSlot, req.keepOriginal))
                        }
                        val reportedSlot = if (req.keepOriginal) -1f else req.sourceSlot.toFloat()
                        lastAssignResult = floatArrayOf(
                            hit.box.left * scaleXToDisp,
                            hit.box.top * scaleYToDisp,
                            hit.box.right * scaleXToDisp,
                            hit.box.bottom * scaleYToDisp,
                            reportedSlot,
                        )
                    }
                }

                // Update tracked selection box for the selected person
                val selEmb = selectedEmbedding
                if (faceAssignEnabled && selEmb != null) {
                    val match = faces.minByOrNull { cosineDist(it.embedding, selEmb) }
                        ?.takeIf { cosineDist(it.embedding, selEmb) <= currentOpts.referenceDistance }
                    lastSelectionBox = if (match != null) {
                        val assigned = assignments.minByOrNull { cosineDist(it.embedding, match.embedding) }
                            ?.takeIf { cosineDist(it.embedding, match.embedding) <= currentOpts.referenceDistance }
                        val slotVal = when {
                            assigned == null -> activeSourceIndex.toFloat()
                            assigned.keepOriginal -> -1f
                            else -> assigned.sourceSlot.toFloat()
                        }
                        floatArrayOf(
                            match.box.left * scaleXToDisp,
                            match.box.top * scaleYToDisp,
                            match.box.right * scaleXToDisp,
                            match.box.bottom * scaleYToDisp,
                            slotVal,
                        )
                    } else FloatArray(0)
                } else {
                    lastSelectionBox = FloatArray(0)
                }
            }

            // Apply swap onto workBmp
            val opts: SwapOptions
            val swapOn: Boolean
            val assignOn: Boolean
            val largestOnly: Boolean
            val activeSlot: Int
            val slots: List<SourceFace>
            val assignList: List<FaceAssignment>
            synchronized(lock) {
                opts = currentOpts
                swapOn = swapEnabled
                assignOn = faceAssignEnabled
                largestOnly = swapLargestOnly
                activeSlot = activeSourceIndex
                slots = sourceFaces.toList()
                assignList = assignments.toList()
            }

            if (swapOn && faces.isNotEmpty() && slots.isNotEmpty()) {
                val canvas = Canvas(workBmp)
                for ((idx, face) in faces.withIndex()) {
                    if (largestOnly && idx > 0 && !assignOn) continue
                    val chosenSlot: Int? = if (assignOn) {
                        val matched = assignList.minByOrNull { cosineDist(it.embedding, face.embedding) }
                            ?.takeIf { cosineDist(it.embedding, face.embedding) <= opts.referenceDistance }
                        if (matched != null) {
                            if (matched.keepOriginal) null else matched.sourceSlot
                        } else activeSlot
                    } else activeSlot
                    val src = chosenSlot?.let { slots.getOrNull(it) }
                    if (src != null) {
                        val tgtMesh = OfflineVisionEngine.matchMeshToBox(meshes, face.box)
                        compositeSwappedFace(
                            canvas = canvas,
                            targetBmp = workBmp,
                            targetFace = face,
                            source = src,
                            opts = opts,
                            targetMesh = tgtMesh,
                            segMask = segMask,
                            useLaplacian = period <= 2,
                        )
                    }
                }
            }

            // Render unmirrored display bitmap
            if (bmp.isMutable) {
                val dispCanvas = Canvas(bmp)
                dispCanvas.drawBitmap(
                    workBmp,
                    Rect(0, 0, upW, upH),
                    Rect(0, 0, dstW, dstH),
                    Paint(Paint.FILTER_BITMAP_FLAG)
                )
            }

            // Write recording BGR (horizontally mirrored iff mirrorRecording)
            if (bgrOut != null && bgrOut.size >= upW * upH * 3) {
                bitmapToBgrInto(workBmp, bgrOut)
                if (mirrorRecording) {
                    val flipped = mirrorBgrHorizontal(bgrOut, upW, upH)
                    flipped.copyInto(bgrOut, 0, 0, upW * upH * 3)
                }
            }

            if (boxesOut != null && boxesOut.isNotEmpty()) {
                boxesOut.fill(0f)
                val maxBoxes = boxesOut.size / 5
                for (i in 0 until min(faces.size, maxBoxes)) {
                    val f = faces[i]
                    val o = i * 5
                    boxesOut[o] = f.box.left * scaleXToDisp
                    boxesOut[o + 1] = f.box.top * scaleYToDisp
                    boxesOut[o + 2] = f.box.right * scaleXToDisp
                    boxesOut[o + 3] = f.box.bottom * scaleYToDisp
                    boxesOut[o + 4] = f.score
                }
            }

            faces.size
        } finally {
            workBmp.recycle()
        }
    }

    fun setPortrait(bgr: ByteArray, w: Int, h: Int): Boolean {
        if (w <= 0 || h <= 0 || bgr.size < w * h * 3) return false
        val bmp = bgrToBitmap(bgr, w, h)
        val faces = try {
            val batch = detectBitmapWithMeta(bmp, minScore = 0.25f)
            lastTargetNotice = batch.notice
            batch.faces
        } finally {
            bmp.recycle()
        }
        synchronized(lock) {
            portraitSourceBgr = bgr.copyOf()
            portraitSourceW = w
            portraitSourceH = h
            portraitSourceFaces = faces
        }
        return true
    }

    fun portraitFrame(
        driverBgr: ByteArray?, dw: Int, dh: Int,
        outBgr: ByteArray, ow: Int, oh: Int, frameIndex: Int,
    ): Int {
        val baseBgr: ByteArray
        val bw: Int
        val bh: Int
        val faces: List<DetectedFace>
        val opts: SwapOptions
        val mouthEnergy: Float
        synchronized(lock) {
            baseBgr = portraitSourceBgr ?: return -1
            bw = portraitSourceW
            bh = portraitSourceH
            faces = portraitSourceFaces
            opts = currentOpts
            mouthEnergy = if (frameIndex in audioFrameEnergy.indices) audioFrameEnergy[frameIndex] else 0f
        }
        val baseBmp = bgrToBitmap(baseBgr, bw, bh)
        val outBmp = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888)
        return try {
            val canvas = Canvas(outBmp)

            var tiltDeg = sin(frameIndex * 0.14f) * 1.6f
            var shiftX = cos(frameIndex * 0.11f) * 2.5f
            var shiftY = sin(frameIndex * 0.17f) * 1.8f

            if (driverBgr != null && dw > 0 && dh > 0) {
                val drvBmp = bgrToBitmap(driverBgr, dw, dh)
                val drvFaces = try {
                    detectBitmap(drvBmp, minScore = 0.25f)
                } finally {
                    drvBmp.recycle()
                }
                if (drvFaces.isNotEmpty()) {
                    val df = drvFaces.first()
                    tiltDeg = (df.rollDeg * 0.45f).coerceIn(-12f, 12f)
                    shiftX = (df.yawDeg * 0.35f).coerceIn(-10f, 10f)
                    shiftY = (df.pitchDeg * 0.25f).coerceIn(-8f, 8f)
                }
            }

            val scaleX = ow.toFloat() / bw.coerceAtLeast(1)
            val scaleY = oh.toFloat() / bh.coerceAtLeast(1)
            // Slight overscan zoom (1.05x) keeps rotated/shifted portrait edges borderless without black corners
            val zoom = 1.05f
            val maxShiftX = ow * 0.022f
            val maxShiftY = oh * 0.022f
            val safeShiftX = shiftX.coerceIn(-maxShiftX, maxShiftX)
            val safeShiftY = shiftY.coerceIn(-maxShiftY, maxShiftY)
            val m = Matrix()
            m.postScale(scaleX, scaleY)
            if (faces.isNotEmpty()) {
                val cx = faces.first().box.centerX() * scaleX
                val cy = faces.first().box.centerY() * scaleY
                m.postScale(zoom, zoom, cx, cy)
                m.postRotate(tiltDeg.coerceIn(-6f, 6f), cx, cy)
                m.postTranslate(safeShiftX, safeShiftY)
            } else {
                m.postScale(zoom, zoom, ow * 0.5f, oh * 0.5f)
                m.postTranslate(safeShiftX, safeShiftY)
            }
            canvas.drawBitmap(baseBmp, m, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))

            if (faces.isNotEmpty() && mouthEnergy > 0.03f && opts.lipSync) {
                applyLipSyncModulation(canvas, outBmp, faces.first(), mouthEnergy, opts.lipSyncWeight)
            }
            if (faces.isNotEmpty() && opts.faceEdit) {
                applyFaceEditRegion(canvas, outBmp, faces.first(), opts)
            }
            bitmapToBgrInto(outBmp, outBgr)
            faces.size.coerceAtLeast(1)
        } finally {
            outBmp.recycle()
            baseBmp.recycle()
        }
    }

    fun stageMillis(): String = lastTimingLine
    fun resetStats() { lastTimingLine = "detect=0ms swap=0ms" }

    // -------------------------------------------------------------------------
    // Upgraded Face Inpainting, Mesh Warping, YCbCr Color Transfer & Effects
    // -------------------------------------------------------------------------

    private fun compositeSwappedFace(
        canvas: Canvas,
        targetBmp: Bitmap,
        targetFace: DetectedFace,
        source: SourceFace,
        opts: SwapOptions,
        targetMesh: OfflineVisionEngine.MeshData? = null,
        segMask: OfflineVisionEngine.SegMask? = null,
        useLaplacian: Boolean = true,
    ) {
        val box = targetFace.box
        val pad = opts.maskPadding
        val padTop = (pad.getOrElse(0) { 0 } / 100f).coerceIn(0f, 0.45f)
        val padRight = (pad.getOrElse(1) { 0 } / 100f).coerceIn(0f, 0.45f)
        val padBottom = (pad.getOrElse(2) { 0 } / 100f).coerceIn(0f, 0.45f)
        val padLeft = (pad.getOrElse(3) { 0 } / 100f).coerceIn(0f, 0.45f)

        val marginX = box.width() * 0.08f
        val marginY = box.height() * 0.08f
        val bx0 = (box.left - marginX).roundToInt().coerceIn(0, targetBmp.width - 1)
        val by0 = (box.top - marginY).roundToInt().coerceIn(0, targetBmp.height - 1)
        val bx1 = (box.right + marginX).roundToInt().coerceIn(bx0 + 1, targetBmp.width)
        val by1 = (box.bottom + marginY).roundToInt().coerceIn(by0 + 1, targetBmp.height)
        val bw = bx1 - bx0
        val bh = by1 - by0
        if (bw < 8 || bh < 8) return

        val maxWorkDim = (256 * opts.pixelBoost.coerceIn(1, 4)).coerceAtMost(512)
        val scaleToWork = if (max(bw, bh) > maxWorkDim) maxWorkDim.toFloat() / max(bw, bh) else 1f
        val pw = (bw * scaleToWork).roundToInt().coerceAtLeast(16)
        val ph = (bh * scaleToWork).roundToInt().coerceAtLeast(16)
        val sx = pw.toFloat() / bw
        val sy = ph.toFloat() / bh

        fun toLocal(p: PointF): PointF = PointF((p.x - bx0) * sx, (p.y - by0) * sy)

        // Read target patch at (pw, ph)
        val tgtLocalBmp = Bitmap.createBitmap(pw, ph, Bitmap.Config.ARGB_8888)
        var warpedSrcBmp: Bitmap? = null
        var rawNeuralCrop: Bitmap? = null
        var enhNeuralCrop: Bitmap? = null
        var finalScaledEnh: Bitmap? = null
        var maskBmp: Bitmap? = null

        try {
            Canvas(tgtLocalBmp).drawBitmap(
                targetBmp,
                Rect(bx0, by0, bx1, by1),
                Rect(0, 0, pw, ph),
                Paint(Paint.FILTER_BITMAP_FLAG),
            )

            // 1. Try ONNX Neural Swapper (HyperSwap / InSwapper) when `.onnx` models are present on disk
            var neuralSwapped = false
            var neuralEnhanced = false

            if (OnnxVisionEngine.hasSwapperReady(opts.swapper)) {
                val arcEmb = source.arcFaceEmb ?: OnnxVisionEngine.extractArcFaceEmbedding(
                    source.patch, source.leftEye, source.rightEye, source.nose, source.mouthLeft, source.mouthRight
                )?.also { source.arcFaceEmb = it }
                if (arcEmb != null) {
                    val swappedPair = OnnxVisionEngine.runNeuralSwapper(
                        targetBmp = targetBmp,
                        leftEye = targetFace.leftEye,
                        rightEye = targetFace.rightEye,
                        nose = targetFace.nose,
                        mouthLeft = targetFace.mouthLeft,
                        mouthRight = targetFace.mouthRight,
                        sourceArcFaceEmbedding = arcEmb,
                        swapperName = opts.swapper,
                    )
                    if (swappedPair != null) {
                        rawNeuralCrop = swappedPair.first
                        var neuralCrop: Bitmap = rawNeuralCrop!!
                        val cropW = neuralCrop.width.toFloat().coerceAtLeast(1f)
                        val cropH = neuralCrop.height.toFloat().coerceAtLeast(1f)
                        if (opts.faceEnhance && OnnxVisionEngine.hasEnhancerReady()) {
                            OnnxVisionEngine.enhanceFace(neuralCrop, opts.enhanceBlend)?.let { enh ->
                                enhNeuralCrop = enh
                                neuralCrop = enh
                                neuralEnhanced = true
                            }
                        }
                        val invM = Matrix()
                        if (swappedPair.second.invert(invM)) {
                            val outBmp = Bitmap.createBitmap(pw, ph, Bitmap.Config.ARGB_8888)
                            val c = Canvas(outBmp)
                            c.drawBitmap(tgtLocalBmp, 0f, 0f, null)
                            val mapM = Matrix(invM).apply {
                                preScale(cropW / neuralCrop.width.coerceAtLeast(1), cropH / neuralCrop.height.coerceAtLeast(1))
                                postTranslate(-bx0.toFloat(), -by0.toFloat())
                                postScale(sx, sy)
                            }
                            c.drawBitmap(neuralCrop, mapM, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
                            warpedSrcBmp = outBmp
                            neuralSwapped = true
                        }
                    }
                }
            }

            // 2. Otherwise use Bundled 468-Point 3D Face Mesh triangulation (or 10-point IDW fallback)
            if (warpedSrcBmp == null && source.mesh != null && targetMesh != null) {
                warpedSrcBmp = OfflineVisionEngine.warpWith3DFaceMesh(
                    sourcePatch = source.patch,
                    sourceMesh = source.mesh,
                    targetMesh = targetMesh,
                    pw = pw,
                    ph = ph,
                    toLocal = ::toLocal,
                )
            }

            if (warpedSrcBmp == null) {
                val tgtLeftEye = toLocal(targetFace.leftEye)
                val tgtRightEye = toLocal(targetFace.rightEye)
                val srcCx = (source.leftEye.x + source.rightEye.x) * 0.5f
                val srcCy = (source.leftEye.y + source.rightEye.y) * 0.5f
                val srcEyeDist = hypot(
                    source.rightEye.x - source.leftEye.x,
                    source.rightEye.y - source.leftEye.y,
                ).coerceAtLeast(1f)
                val dstCx = (tgtLeftEye.x + tgtRightEye.x) * 0.5f
                val dstCy = (tgtLeftEye.y + tgtRightEye.y) * 0.5f
                val dstEyeDist = hypot(
                    tgtRightEye.x - tgtLeftEye.x,
                    tgtRightEye.y - tgtLeftEye.y,
                ).coerceAtLeast(pw * 0.24f)
                val baseScale = dstEyeDist / srcEyeDist

                val baseM = Matrix().apply {
                    postTranslate(-srcCx, -srcCy)
                    postRotate(targetFace.rollDeg)
                    postScale(baseScale, baseScale)
                    postTranslate(dstCx, dstCy)
                }

                val srcCtrl = arrayOf(
                    source.leftEye, source.rightEye, source.nose,
                    source.mouthLeft, source.mouthRight, source.mouthBottom,
                    source.leftCheek, source.rightCheek, source.chin, source.forehead,
                )
                val tgtCtrl = arrayOf(
                    tgtLeftEye, tgtRightEye, toLocal(targetFace.nose),
                    toLocal(targetFace.mouthLeft), toLocal(targetFace.mouthRight), toLocal(targetFace.mouthBottom),
                    toLocal(targetFace.leftCheek), toLocal(targetFace.rightCheek), toLocal(targetFace.chin), toLocal(targetFace.forehead),
                )
                val maxDisp = max(pw, ph) * 0.22f
                val affX = FloatArray(srcCtrl.size)
                val affY = FloatArray(srcCtrl.size)
                val dispX = FloatArray(srcCtrl.size)
                val dispY = FloatArray(srcCtrl.size)
                val tmpPt = FloatArray(2)
                for (i in srcCtrl.indices) {
                    tmpPt[0] = srcCtrl[i].x; tmpPt[1] = srcCtrl[i].y
                    baseM.mapPoints(tmpPt)
                    affX[i] = tmpPt[0]; affY[i] = tmpPt[1]
                    val dx = tgtCtrl[i].x - tmpPt[0]
                    val dy = tgtCtrl[i].y - tmpPt[1]
                    val mag = hypot(dx, dy)
                    if (mag > maxDisp && mag > 1e-3f) {
                        val k = maxDisp / mag
                        dispX[i] = dx * k; dispY[i] = dy * k
                    } else {
                        dispX[i] = dx; dispY[i] = dy
                    }
                }
                val meshN = 16
                val verts = FloatArray((meshN + 1) * (meshN + 1) * 2)
                val sigmaSq = (dstEyeDist * 0.72f).let { it * it }.coerceAtLeast(16f)
                val srcSize = source.patch.width.toFloat()
                var vi = 0
                for (gy in 0..meshN) {
                    val v = gy.toFloat() / meshN * srcSize
                    for (gx in 0..meshN) {
                        val u = gx.toFloat() / meshN * srcSize
                        tmpPt[0] = u; tmpPt[1] = v
                        baseM.mapPoints(tmpPt)
                        val px = tmpPt[0]; val py = tmpPt[1]
                        var sumW = 0f; var shiftX = 0f; var shiftY = 0f
                        for (k in srcCtrl.indices) {
                            val rx = px - affX[k]; val ry = py - affY[k]
                            val w = 1f / (rx * rx + ry * ry + sigmaSq)
                            sumW += w; shiftX += w * dispX[k]; shiftY += w * dispY[k]
                        }
                        val invW = if (sumW > 1e-8f) 1f / sumW else 0f
                        verts[vi++] = px + shiftX * invW
                        verts[vi++] = py + shiftY * invW
                    }
                }
                val fallbackBmp = Bitmap.createBitmap(pw, ph, Bitmap.Config.ARGB_8888)
                Canvas(fallbackBmp).drawBitmapMesh(
                    source.patch, meshN, meshN, verts, 0, null, 0,
                    Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
                )
                warpedSrcBmp = fallbackBmp
            }

            var finalWarpedBmp: Bitmap = warpedSrcBmp ?: tgtLocalBmp

            // Optional neural face restoration (CodeFormer / GFPGAN / GPEN) if not already enhanced
            if (!neuralEnhanced && opts.faceEnhance && OnnxVisionEngine.hasEnhancerReady()) {
                OnnxVisionEngine.enhanceFace(finalWarpedBmp, opts.enhanceBlend)?.let { enhanced ->
                    finalScaledEnh = if (enhanced.width == pw && enhanced.height == ph) {
                        enhanced
                    } else {
                        Bitmap.createScaledBitmap(enhanced, pw, ph, true).also {
                            if (enhanced !== it) enhanced.recycle()
                        }
                    }
                    finalWarpedBmp = finalScaledEnh!!
                    neuralEnhanced = true
                }
            }

            // 3. Contour & Neural Semantic Face Mask (BiSeNet ONNX if present, else 3D FaceOval + SelfieSeg)
            val contourPts: List<PointF> = if (targetMesh != null && targetMesh.ovalXs.size >= 12) {
                List(targetMesh.ovalXs.size) { i -> toLocal(PointF(targetMesh.ovalXs[i], targetMesh.ovalYs[i])) }
            } else {
                targetFace.faceContour.map(::toLocal)
            }
            val cCx = contourPts.sumOf { it.x.toDouble() }.toFloat() / contourPts.size.coerceAtLeast(1)
            val cCy = contourPts.sumOf { it.y.toDouble() }.toFloat() / contourPts.size.coerceAtLeast(1)

            val contourPath = Path()
            contourPts.forEachIndexed { idx, pt ->
                val dx = pt.x - cCx
                val dy = pt.y - cCy
                val padFactorX = if (dx < 0f) 1f - padLeft else 1f - padRight
                val padFactorY = if (dy < 0f) 1f - padTop else 1f - padBottom
                val mx = cCx + dx * 0.94f * padFactorX
                val my = cCy + dy * 0.94f * padFactorY
                if (idx == 0) contourPath.moveTo(mx, my) else contourPath.lineTo(mx, my)
            }
            contourPath.close()

            maskBmp = Bitmap.createBitmap(pw, ph, Bitmap.Config.ARGB_8888)
            val blurPx = (min(pw, ph) * (0.045f + opts.maskBlur.coerceIn(0.05f, 0.95f) * 0.12f))
                .coerceIn(2f, 32f)
            val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                style = Paint.Style.FILL
                maskFilter = BlurMaskFilter(blurPx, BlurMaskFilter.Blur.NORMAL)
            }
            Canvas(maskBmp!!).drawPath(contourPath, maskPaint)

            val count = pw * ph
            val srcPx = IntArray(count)
            val tgtPx = IntArray(count)
            val maskPx = IntArray(count)
            finalWarpedBmp.getPixels(srcPx, 0, pw, 0, 0, pw, ph)
            tgtLocalBmp.getPixels(tgtPx, 0, pw, 0, 0, pw, ph)
            maskBmp!!.getPixels(maskPx, 0, pw, 0, 0, pw, ph)

            val parsedFaceMask = if (OnnxVisionEngine.hasFaceParserReady()) {
                OnnxVisionEngine.parseFaceMaskForRegion(
                    targetBmp = targetBmp,
                    faceBox = targetFace.box,
                    bx0 = bx0,
                    by0 = by0,
                    bx1 = bx1,
                    by1 = by1,
                    outW = pw,
                    outH = ph,
                )
            } else null

            var sumSY = 0.0; var sumSY2 = 0.0; var sumSCb = 0.0; var sumSCr = 0.0
            var sumTY = 0.0; var sumTY2 = 0.0; var sumTCb = 0.0; var sumTCr = 0.0
            var sumTCb2 = 0.0; var sumTCr2 = 0.0
            var nCore = 0
            var gradSW = 0.0; var gradTW = 0.0
            var gradSX = 0.0; var gradTX = 0.0
            var gradSY = 0.0; var gradTY = 0.0

            val srcY = FloatArray(count)
            val srcCb = FloatArray(count)
            val srcCr = FloatArray(count)
            val tgtY = FloatArray(count)
            val tgtCb = FloatArray(count)
            val tgtCr = FloatArray(count)
            val alphaMask = FloatArray(count)

            val halfW = (pw * 0.5f).coerceAtLeast(1f)
            val halfH = (ph * 0.5f).coerceAtLeast(1f)
            val imgW = targetBmp.width.toFloat().coerceAtLeast(1f)
            val imgH = targetBmp.height.toFloat().coerceAtLeast(1f)

            for (y in 0 until ph) {
                val ny = ((y - halfH) / halfH).toDouble()
                val normImgY = (by0 + y / sy) / imgH
                val rowOff = y * pw
                for (x in 0 until pw) {
                    val i = rowOff + x
                    val ma = ((maskPx[i] ushr 24) and 0xFF) / 255f
                    val sa = ((srcPx[i] ushr 24) and 0xFF) / 255f
                    var a = ma * sa
                    if (segMask != null && a > 0.005f) {
                        val normImgX = (bx0 + x / sx) / imgW
                        val fg = segMask.sample(normImgX, normImgY)
                        if (fg < 0.75f) a *= (fg / 0.75f).coerceIn(0.15f, 1f)
                    }
                    if (parsedFaceMask != null && a > 0.005f) {
                        a *= parsedFaceMask[i].coerceIn(0f, 1f)
                    }
                    alphaMask[i] = a
                    if (a <= 0.005f) continue

                    val sp = srcPx[i]
                    val sr = ((sp ushr 16) and 0xFF).toFloat()
                    val sg = ((sp ushr 8) and 0xFF).toFloat()
                    val sb = (sp and 0xFF).toFloat()
                    val syVal = 0.299f * sr + 0.587f * sg + 0.114f * sb
                    val scbVal = -0.168736f * sr - 0.331264f * sg + 0.5f * sb
                    val scrVal = 0.5f * sr - 0.418688f * sg - 0.081312f * sb
                    srcY[i] = syVal; srcCb[i] = scbVal; srcCr[i] = scrVal

                    val tp = tgtPx[i]
                    val tr = ((tp ushr 16) and 0xFF).toFloat()
                    val tg = ((tp ushr 8) and 0xFF).toFloat()
                    val tb = (tp and 0xFF).toFloat()
                    val tyVal = 0.299f * tr + 0.587f * tg + 0.114f * tb
                    val tcbVal = -0.168736f * tr - 0.331264f * tg + 0.5f * tb
                    val tcrVal = 0.5f * tr - 0.418688f * tg - 0.081312f * tb
                    tgtY[i] = tyVal; tgtCb[i] = tcbVal; tgtCr[i] = tcrVal

                    if (a > 0.45f) {
                        sumSY += syVal; sumSY2 += syVal * syVal; sumSCb += scbVal; sumSCr += scrVal
                        sumTY += tyVal; sumTY2 += tyVal * tyVal; sumTCb += tcbVal; sumTCr += tcrVal
                        sumTCb2 += tcbVal * tcbVal; sumTCr2 += tcrVal * tcrVal
                        nCore++
                        val nx = ((x - halfW) / halfW).toDouble()
                        gradSX += nx * syVal; gradSY += ny * syVal; gradSW += nx * nx + ny * ny
                        gradTX += nx * tyVal; gradTY += ny * tyVal; gradTW += nx * nx + ny * ny
                    }
                }
            }

            if (nCore == 0) return

            val invN = 1.0 / nCore
            val meanSY = (sumSY * invN).toFloat()
            val meanTY = (sumTY * invN).toFloat()
            val stdSY = sqrt((sumSY2 * invN - meanSY * meanSY).coerceAtLeast(16.0)).toFloat()
            val stdTY = sqrt((sumTY2 * invN - meanTY * meanTY).coerceAtLeast(16.0)).toFloat()
            val yGain = (stdTY / stdSY).coerceIn(0.68f, 1.38f)

            val meanTCb = (sumTCb * invN).toFloat()
            val meanTCr = (sumTCr * invN).toFloat()
            val rmsTCb = sqrt((sumTCb2 * invN).coerceAtLeast(0.0)).toFloat()
            val rmsTCr = sqrt((sumTCr2 * invN).coerceAtLeast(0.0)).toFloat()
            val targetIsMonochrome = opts.bwDetection &&
                rmsTCb < 5.5f && rmsTCr < 5.5f &&
                abs(meanTCb) < 4.5f && abs(meanTCr) < 4.5f

            val dCb = meanTCb - (sumSCb * invN).toFloat()
            val dCr = meanTCr - (sumSCr * invN).toFloat()
            val chromaTransfer = if (neuralSwapped) 0.32f else 0.88f
            val variantCrShift = if (targetIsMonochrome) {
                0f
            } else {
                when (opts.swapper) {
                    "hyperswap_1b" -> 2.0f
                    "hyperswap_1c" -> -1.5f
                    else -> 0f
                }
            }

            // Preserve foreground bangs / glasses occlusion when BiSeNet parser isn't loaded
            if (parsedFaceMask == null) {
                OfflineVisionEngine.applyOcclusionAwareness(
                    alphaMask = alphaMask,
                    tgtY = tgtY,
                    tgtCb = tgtCb,
                    tgtCr = tgtCr,
                    meanTY = meanTY,
                    meanTCb = meanTCb,
                    meanTCr = meanTCr,
                    pw = pw,
                    ph = ph,
                )
            }

            val normG = (gradTW * 0.5).coerceAtLeast(1.0)
            val lightSlopeX = (((gradTX - gradSX) / normG) * (if (neuralSwapped) 0.25 else 0.65)).toFloat().coerceIn(-36f, 36f)
            val lightSlopeY = (((gradTY - gradSY) / normG) * (if (neuralSwapped) 0.22 else 0.55)).toFloat().coerceIn(-28f, 28f)

            // Subtle 3D yaw illumination compensation from 468-pt target head angle
            val yawShade = (targetFace.yawDeg / 45f).coerceIn(-1f, 1f) * 14f

            val adjY = FloatArray(count)
            val adjCb = FloatArray(count)
            val adjCr = FloatArray(count)

            for (y in 0 until ph) {
                val ny = (y - halfH) / halfH
                val rowOff = y * pw
                for (x in 0 until pw) {
                    val i = rowOff + x
                    val a = alphaMask[i]
                    if (a <= 0.005f) continue
                    val nx = (x - halfW) / halfW
                    var yVal = if (neuralSwapped) {
                        srcY[i] + (meanTY - meanSY) * 0.28f + nx * lightSlopeX + ny * lightSlopeY
                    } else {
                        meanTY + (srcY[i] - meanSY) * yGain + nx * (lightSlopeX - yawShade * 0.3f) + ny * lightSlopeY
                    }
                    var cbVal = if (targetIsMonochrome) tgtCb[i] else srcCb[i] + dCb * chromaTransfer
                    var crVal = if (targetIsMonochrome) tgtCr[i] else srcCr[i] + dCr * chromaTransfer + variantCrShift

                    if (a < 0.72f) {
                        val edgeMix = ((0.72f - a) / 0.72f) * 0.55f
                        yVal += (tgtY[i] - yVal) * edgeMix
                        cbVal += (tgtCb[i] - cbVal) * edgeMix
                        crVal += (tgtCr[i] - crVal) * edgeMix
                    }

                    adjY[i] = yVal.coerceIn(0f, 255f)
                    adjCb[i] = cbVal.coerceIn(-128f, 128f)
                    adjCr[i] = crVal.coerceIn(-128f, 128f)
                }
            }

            // Unsharp-mask detail enhancement when Face Enhancer is enabled and neural restorer wasn't run
            if (!neuralEnhanced && opts.faceEnhance && opts.enhanceBlend > 0.01f && pw >= 3 && ph >= 3) {
                val sharpStrength = opts.enhanceBlend.coerceIn(0f, 1f) * 0.85f
                val baseY = adjY.copyOf()
                for (y in 1 until ph - 1) {
                    val r0 = (y - 1) * pw; val r1 = y * pw; val r2 = (y + 1) * pw
                    for (x in 1 until pw - 1) {
                        val i = r1 + x
                        if (alphaMask[i] <= 0.08f) continue
                        val blur = (
                            baseY[r0 + x - 1] + baseY[r0 + x] + baseY[r0 + x + 1] +
                            baseY[r1 + x - 1] + baseY[r1 + x] + baseY[r1 + x + 1] +
                            baseY[r2 + x - 1] + baseY[r2 + x] + baseY[r2 + x + 1]
                        ) / 9f
                        val detail = (baseY[i] - blur).coerceIn(-28f, 28f)
                        adjY[i] = (baseY[i] + detail * sharpStrength).coerceIn(0f, 255f)
                    }
                }
            }

            // Extra photorealistic layer: inject subtle target skin-pore micro-texture and camera grain
            if (useLaplacian) {
                OfflineVisionEngine.injectHighFreqSkinDetail(
                    adjY = adjY,
                    tgtY = tgtY,
                    alphaMask = alphaMask,
                    pw = pw,
                    ph = ph,
                    strength = if (neuralSwapped) 0.22f else 0.16f,
                )
            }

            val blendWeight = if (neuralSwapped) {
                (0.55f + opts.weight.coerceIn(0f, 1f) * 0.45f).coerceIn(0.25f, 1f)
            } else {
                (0.40f + opts.weight.coerceIn(0f, 1f) * 0.60f).coerceIn(0.2f, 1f)
            }

            if (useLaplacian) {
                val srcR = FloatArray(count)
                val srcG = FloatArray(count)
                val srcB = FloatArray(count)
                val tgtR = FloatArray(count)
                val tgtG = FloatArray(count)
                val tgtB = FloatArray(count)
                val finalMask = FloatArray(count)
                for (i in 0 until count) {
                    val tp = tgtPx[i]
                    val tr = ((tp ushr 16) and 0xFF).toFloat()
                    val tg = ((tp ushr 8) and 0xFF).toFloat()
                    val tb = (tp and 0xFF).toFloat()
                    tgtR[i] = tr; tgtG[i] = tg; tgtB[i] = tb

                    val a = (alphaMask[i] * blendWeight).coerceIn(0f, 1f)
                    finalMask[i] = a
                    if (a > 0.005f) {
                        val yOut = adjY[i]; val cbOut = adjCb[i]; val crOut = adjCr[i]
                        srcR[i] = (yOut + 1.402f * crOut).coerceIn(0f, 255f)
                        srcG[i] = (yOut - 0.344136f * cbOut - 0.714136f * crOut).coerceIn(0f, 255f)
                        srcB[i] = (yOut + 1.772f * cbOut).coerceIn(0f, 255f)
                    } else {
                        srcR[i] = tr; srcG[i] = tg; srcB[i] = tb
                    }
                }
                val blended = OfflineVisionEngine.laplacianPyramidBlend(
                    srcR = srcR, srcG = srcG, srcB = srcB,
                    tgtR = tgtR, tgtG = tgtG, tgtB = tgtB,
                    mask = finalMask,
                    w = pw,
                    h = ph,
                )
                tgtLocalBmp.setPixels(blended, 0, pw, 0, 0, pw, ph)
            } else {
                for (i in 0 until count) {
                    val a = alphaMask[i] * blendWeight
                    if (a <= 0.005f) continue
                    val yOut = adjY[i]; val cbOut = adjCb[i]; val crOut = adjCr[i]
                    val sr = (yOut + 1.402f * crOut).coerceIn(0f, 255f)
                    val sg = (yOut - 0.344136f * cbOut - 0.714136f * crOut).coerceIn(0f, 255f)
                    val sb = (yOut + 1.772f * cbOut).coerceIn(0f, 255f)

                    val tp = tgtPx[i]
                    val tr = ((tp ushr 16) and 0xFF).toFloat()
                    val tg = ((tp ushr 8) and 0xFF).toFloat()
                    val tb = (tp and 0xFF).toFloat()

                    val r = (tr + (sr - tr) * a).roundToInt().coerceIn(0, 255)
                    val g = (tg + (sg - tg) * a).roundToInt().coerceIn(0, 255)
                    val b = (tb + (sb - tb) * a).roundToInt().coerceIn(0, 255)
                    tgtPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                tgtLocalBmp.setPixels(tgtPx, 0, pw, 0, 0, pw, ph)
            }

            canvas.drawBitmap(
                tgtLocalBmp,
                Rect(0, 0, pw, ph),
                Rect(bx0, by0, bx1, by1),
                Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG),
            )
        } finally {
            maskBmp?.recycle()
            finalScaledEnh?.let { if (it !== warpedSrcBmp && it !== tgtLocalBmp) it.recycle() }
            enhNeuralCrop?.let { if (it !== finalScaledEnh) it.recycle() }
            rawNeuralCrop?.let { if (it !== enhNeuralCrop && it !== finalScaledEnh) it.recycle() }
            warpedSrcBmp?.let { if (it !== tgtLocalBmp) it.recycle() }
            tgtLocalBmp.recycle()
        }
    }

    private fun applyLipSyncModulation(
        canvas: Canvas,
        bmp: Bitmap,
        face: DetectedFace,
        energy: Float,
        weight: Float,
    ) {
        val openAmount = (energy * weight).coerceIn(0f, 1.2f)
        if (openAmount < 0.03f) return

        val padX = (face.box.width() * 0.32f).coerceAtLeast(16f)
        val padY = (face.box.height() * 0.24f).coerceAtLeast(16f)
        val rx0 = (face.mouthCenter.x - padX).roundToInt().coerceIn(0, bmp.width - 1)
        val ry0 = (face.mouthCenter.y - padY * 0.55f).roundToInt().coerceIn(0, bmp.height - 1)
        val rx1 = (face.mouthCenter.x + padX).roundToInt().coerceIn(rx0 + 2, bmp.width)
        val ry1 = (face.mouthCenter.y + padY * 1.15f).roundToInt().coerceIn(ry0 + 2, bmp.height)
        val rw = rx1 - rx0
        val rh = ry1 - ry0
        if (rw < 8 || rh < 8) return

        val crop = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888)
        val warped = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888)
        try {
            Canvas(crop).drawBitmap(bmp, Rect(rx0, ry0, rx1, ry1), Rect(0, 0, rw, rh), null)

            // Mesh-warp lower lip & chin downward smoothly for realistic mouth opening
            val meshN = 8
            val verts = FloatArray((meshN + 1) * (meshN + 1) * 2)
            val mcx = (face.mouthCenter.x - rx0)
            val mcy = (face.mouthCenter.y - ry0)
            val maxDrop = face.box.height() * 0.075f * openAmount
            var vi = 0
            for (gy in 0..meshN) {
                val y = gy.toFloat() / meshN * rh
                val dyNorm = (y - mcy) / (rh * 0.5f).coerceAtLeast(1f)
                for (gx in 0..meshN) {
                    val x = gx.toFloat() / meshN * rw
                    val dxNorm = (x - mcx) / (rw * 0.5f).coerceAtLeast(1f)
                    val edgeFade = (1f - dxNorm * dxNorm).coerceIn(0f, 1f) *
                        (1f - dyNorm * dyNorm).coerceIn(0f, 1f)
                    val lowerBias = if (dyNorm > -0.05f) ((dyNorm + 0.05f) * 1.2f).coerceIn(0f, 1f) else 0f
                    verts[vi++] = x
                    verts[vi++] = (y + maxDrop * edgeFade * lowerBias).coerceIn(0f, rh.toFloat())
                }
            }

            val wc = Canvas(warped)
            wc.drawBitmapMesh(crop, meshN, meshN, verts, 0, null, 0, Paint(Paint.FILTER_BITMAP_FLAG))

            // Subtle feathered inner mouth shadow inside opened slit
            val slitW = (hypot(face.mouthRight.x - face.mouthLeft.x, face.mouthRight.y - face.mouthLeft.y) * 0.42f)
                .coerceIn(rw * 0.18f, rw * 0.44f)
            val slitH = (maxDrop * 0.42f).coerceIn(1.5f, rh * 0.22f)
            val slitPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.argb((openAmount * 125f).roundToInt().coerceIn(0, 140), 34, 14, 16)
                maskFilter = BlurMaskFilter((slitH * 0.6f).coerceAtLeast(1.5f), BlurMaskFilter.Blur.NORMAL)
            }
            wc.drawOval(RectF(mcx - slitW, mcy - slitH * 0.3f, mcx + slitW, mcy + slitH), slitPaint)

            canvas.drawBitmap(warped, rx0.toFloat(), ry0.toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        } finally {
            warped.recycle()
            crop.recycle()
        }
    }

    private fun applyFaceEditRegion(
        canvas: Canvas,
        bmp: Bitmap,
        face: DetectedFace,
        opts: SwapOptions,
    ) {
        val e = opts.editor
        if (e.all { abs(it) <= 0.01f }) return

        val bx0 = face.box.left.roundToInt().coerceIn(0, bmp.width - 1)
        val by0 = face.box.top.roundToInt().coerceIn(0, bmp.height - 1)
        val bx1 = face.box.right.roundToInt().coerceIn(bx0 + 4, bmp.width)
        val by1 = face.box.bottom.roundToInt().coerceIn(by0 + 4, bmp.height)
        val bw = bx1 - bx0
        val bh = by1 - by0
        if (bw < 16 || bh < 16) return

        val crop = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
        val edited = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
        try {
            Canvas(crop).drawBitmap(bmp, Rect(bx0, by0, bx1, by1), Rect(0, 0, bw, bh), null)

            val lEyeX = face.leftEye.x - bx0
            val lEyeY = face.leftEye.y - by0
            val rEyeX = face.rightEye.x - bx0
            val rEyeY = face.rightEye.y - by0
            val mLeftX = face.mouthLeft.x - bx0
            val mLeftY = face.mouthLeft.y - by0
            val mRightX = face.mouthRight.x - bx0
            val mRightY = face.mouthRight.y - by0
            val mCx = face.mouthCenter.x - bx0
            val mCy = face.mouthCenter.y - by0

            val browRaise = e.getOrElse(0) { 0f }
            val gazeX = e.getOrElse(1) { 0f }
            val gazeY = e.getOrElse(2) { 0f }
            val eyeOpen = e.getOrElse(3) { 0f }
            val lipOpen = e.getOrElse(4) { 0f }
            val grim = e.getOrElse(5) { 0f }
            val pout = e.getOrElse(6) { 0f }
            val purse = e.getOrElse(7) { 0f }
            val smile = e.getOrElse(8) { 0f }
            val mouthShiftX = e.getOrElse(9) { 0f }
            val mouthShiftY = e.getOrElse(10) { 0f }
            val headPitch = e.getOrElse(11) { 0f }
            val headYaw = e.getOrElse(12) { 0f }
            val headRoll = e.getOrElse(13) { 0f }

            val meshN = 12
            val verts = FloatArray((meshN + 1) * (meshN + 1) * 2)
            val eyeRadSq = (bw * 0.16f).let { it * it }.coerceAtLeast(16f)
            val browRadSq = (bw * 0.18f).let { it * it }.coerceAtLeast(16f)
            val mouthRadSq = (bw * 0.24f).let { it * it }.coerceAtLeast(25f)
            val fCx = bw * 0.5f
            val fCy = bh * 0.5f

            var vi = 0
            for (gy in 0..meshN) {
                val y = gy.toFloat() / meshN * bh
                val ny = (y - fCy) / (bh * 0.5f).coerceAtLeast(1f)
                for (gx in 0..meshN) {
                    val x = gx.toFloat() / meshN * bw
                    val nx = (x - fCx) / (bw * 0.5f).coerceAtLeast(1f)
                    // Fade deformations smoothly to 0 on the bounding box border
                    val borderFade = (1f - nx * nx).coerceIn(0f, 1f) * (1f - ny * ny).coerceIn(0f, 1f)

                    var dx = 0f
                    var dy = 0f

                    // Head pitch/yaw/roll localized 2.5D mesh turn/nod/tilt
                    dx += headYaw * bw * 0.055f * borderFade
                    dy += headPitch * bh * 0.055f * borderFade
                    if (abs(headRoll) > 0.01f) {
                        val ang = headRoll * 0.18f * borderFade
                        dx += -(y - fCy) * ang
                        dy += (x - fCx) * ang
                    }

                    // Eyebrow direction (above eyes)
                    if (abs(browRaise) > 0.01f) {
                        val lBrowW = kotlin.math.exp(-((x - lEyeX) * (x - lEyeX) + (y - (lEyeY - bh * 0.11f)) * (y - (lEyeY - bh * 0.11f))) / browRadSq)
                        val rBrowW = kotlin.math.exp(-((x - rEyeX) * (x - rEyeX) + (y - (rEyeY - bh * 0.11f)) * (y - (rEyeY - bh * 0.11f))) / browRadSq)
                        dy -= browRaise * bh * 0.045f * (lBrowW + rBrowW).coerceAtMost(1f)
                    }

                    // Eyes open + eye gaze
                    if (abs(eyeOpen) > 0.01f || abs(gazeX) > 0.01f || abs(gazeY) > 0.01f) {
                        val lW = kotlin.math.exp(-((x - lEyeX) * (x - lEyeX) + (y - lEyeY) * (y - lEyeY)) / eyeRadSq)
                        val rW = kotlin.math.exp(-((x - rEyeX) * (x - rEyeX) + (y - rEyeY) * (y - rEyeY)) / eyeRadSq)
                        val eW = (lW + rW).coerceAtMost(1f)
                        dx += gazeX * bw * 0.025f * eW
                        dy += gazeY * bh * 0.02f * eW
                        dy += (y - lEyeY) * (-eyeOpen * 0.22f) * lW + (y - rEyeY) * (-eyeOpen * 0.22f) * rW
                    }

                    // Mouth expressions: smile, grim, pout, purse, lipOpen, horizontal/vertical shift
                    val mW = kotlin.math.exp(-((x - mCx) * (x - mCx) + (y - mCy) * (y - mCy)) / mouthRadSq)
                    val lcW = kotlin.math.exp(-((x - mLeftX) * (x - mLeftX) + (y - mLeftY) * (y - mLeftY)) / (mouthRadSq * 0.55f))
                    val rcW = kotlin.math.exp(-((x - mRightX) * (x - mRightX) + (y - mRightY) * (y - mRightY)) / (mouthRadSq * 0.55f))
                    val cornersW = (lcW + rcW).coerceAtMost(1f)

                    dx += mouthShiftX * bw * 0.04f * mW
                    dy += mouthShiftY * bh * 0.04f * mW
                    // Smile widens and lifts corners; grim drops corners; purse narrows mouth
                    dx += (x - mCx) * ((smile * 0.14f - purse * 0.18f) * mW)
                    dy -= (smile * 0.045f - grim * 0.04f) * bh * cornersW
                    dy += (y - mCy) * ((-lipOpen * 0.25f - pout * 0.10f) * mW)

                    verts[vi++] = (x + dx * borderFade).coerceIn(0f, bw.toFloat())
                    verts[vi++] = (y + dy * borderFade).coerceIn(0f, bh.toFloat())
                }
            }

            Canvas(edited).drawBitmapMesh(crop, meshN, meshN, verts, 0, null, 0, Paint(Paint.FILTER_BITMAP_FLAG))
            canvas.drawBitmap(edited, bx0.toFloat(), by0.toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        } finally {
            edited.recycle()
            crop.recycle()
        }
    }
}
