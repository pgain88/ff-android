package com.facefusion.mobile

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure offline ONNX Runtime neural vision engine.
 *
 * Loads `.onnx` models from [ModelPaths.dir] when present and executes:
 *  - `arcface_w600k_r50.onnx` (512-D identity embedding)
 *  - `hyperswap_1a_256.onnx` / `hyperswap_1b_256.onnx` / `hyperswap_1c_256.onnx` / `inswapper_128.onnx`
 *  - `gpen_bfr_256.onnx` (GAN blind face restoration)
 *  - `bisenet_resnet_34.onnx` (19-class semantic face parsing for occlusion-aware masking)
 */
object OnnxVisionEngine {

    private const val TAG = "OnnxVisionEngine"

    private data class CachedSession(
        val file: File,
        val lastModified: Long,
        val length: Long,
        val session: OrtSession,
    )

    private var env: OrtEnvironment? = null
    private var modelDir: File? = null
    private val sessions = HashMap<String, CachedSession>()
    private var cachedInswapperEmap: FloatArray? = null
    private var cachedEmapStamp: Long = -1L

    private val ARCFACE_112 = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f,
    )

    private val FFHQ_256_NORM = floatArrayOf(
        0.3712f, 0.4369f,
        0.6288f, 0.4369f,
        0.5000f, 0.5625f,
        0.3910f, 0.7266f,
        0.6090f, 0.7266f,
    )

    fun setModelDir(dir: File?) {
        synchronized(this) {
            if (dir != null && dir.absolutePath != modelDir?.absolutePath) {
                releaseSessionsLocked()
                modelDir = dir
            }
        }
    }

    fun hasAnyNeuralModel(): Boolean {
        val d = modelDir ?: return false
        return listOf(
            "arcface_w600k_r50.onnx",
            "hyperswap_1a_256.onnx",
            "hyperswap_1b_256.onnx",
            "hyperswap_1c_256.onnx",
            "inswapper_128.onnx",
            "gpen_bfr_256.onnx",
            "bisenet_resnet_34.onnx",
        ).any { File(d, it).let { f -> f.isFile && f.canRead() && f.length() > 0L } }
    }

    fun hasSwapperReady(swapperName: String): Boolean {
        val d = modelDir ?: return false
        val arc = File(d, "arcface_w600k_r50.onnx")
        if (!arc.isFile || !arc.canRead() || arc.length() <= 0L) return false
        return resolveSwapperFile(d, swapperName) != null
    }

    fun hasEnhancerReady(): Boolean {
        val d = modelDir ?: return false
        return File(d, "gpen_bfr_256.onnx").let { it.isFile && it.canRead() && it.length() > 0L }
    }

    fun hasFaceParserReady(): Boolean {
        val d = modelDir ?: return false
        return File(d, "bisenet_resnet_34.onnx").let { it.isFile && it.canRead() && it.length() > 0L }
    }

    private fun resolveSwapperFile(dir: File, swapperName: String): File? {
        val preferred = when (swapperName) {
            "hyperswap_1b" -> listOf("hyperswap_1b_256.onnx", "hyperswap_1a_256.onnx", "inswapper_128.onnx")
            "hyperswap_1c" -> listOf("hyperswap_1c_256.onnx", "hyperswap_1a_256.onnx", "inswapper_128.onnx")
            "inswapper" -> listOf("inswapper_128.onnx", "hyperswap_1a_256.onnx")
            else -> listOf("hyperswap_1a_256.onnx", "hyperswap_1b_256.onnx", "hyperswap_1c_256.onnx", "inswapper_128.onnx")
        }
        return preferred.map { File(dir, it) }
            .firstOrNull { it.isFile && it.canRead() && it.length() > 0L }
    }

    private fun getEnv(): OrtEnvironment =
        env ?: OrtEnvironment.getEnvironment().also { env = it }

    private fun getSession(fileName: String): Pair<OrtSession, File>? {
        val dir = modelDir ?: return null
        val file = File(dir, fileName)
        if (!file.isFile || !file.canRead() || file.length() <= 0L) return null
        synchronized(this) {
            val cached = sessions[fileName]
            if (cached != null &&
                cached.lastModified == file.lastModified() &&
                cached.length == file.length()
            ) {
                return cached.session to file
            }
            cached?.session?.close()
            sessions.remove(fileName)
            return runCatching {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                    runCatching { addNnapi() }
                }
                val s = getEnv().createSession(file.absolutePath, opts)
                sessions[fileName] = CachedSession(file, file.lastModified(), file.length(), s)
                s to file
            }.onFailure {
                Log.w(TAG, "Failed to load ONNX model $fileName", it)
            }.getOrNull()
        }
    }

    fun release() {
        synchronized(this) {
            releaseSessionsLocked()
        }
    }

    private fun releaseSessionsLocked() {
        sessions.values.forEach { runCatching { it.session.close() } }
        sessions.clear()
        cachedInswapperEmap = null
        cachedEmapStamp = -1L
    }

    /**
     * Extracts 512-D ArcFace identity embedding using `arcface_w600k_r50.onnx` if present.
     */
    fun extractArcFaceEmbedding(
        bmp: Bitmap,
        leftEye: PointF,
        rightEye: PointF,
        nose: PointF,
        mouthLeft: PointF,
        mouthRight: PointF,
    ): FloatArray? {
        val (session, _) = getSession("arcface_w600k_r50.onnx") ?: return null
        val size = 112
        val aligned = warpFivePointCrop(
            bmp = bmp,
            leftEye = leftEye,
            rightEye = rightEye,
            nose = nose,
            mouthLeft = mouthLeft,
            mouthRight = mouthRight,
            dstPts = ARCFACE_112,
            size = size,
        )

        val inputName = session.inputNames.firstOrNull() ?: return null
        val tensorBuf = bitmapToNchwBuffer(aligned, mean = 127.5f, std = 127.5f, swapBgr = false)
        return runCatching {
            OnnxTensor.createTensor(getEnv(), tensorBuf, longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
                session.run(mapOf(inputName to t)).use { res ->
                    val out = res.get(0) as? OnnxTensor ?: return@use null
                    val fb = out.floatBuffer
                    if (fb.remaining() < 512) return@use null
                    val emb = FloatArray(512)
                    fb.get(emb)
                    l2Normalize(emb)
                    emb
                }
            }
        }.onFailure {
            Log.w(TAG, "ArcFace inference failed", it)
        }.getOrNull()
    }

    /**
     * Runs neural face swapping (`hyperswap_1a/1b/1c_256.onnx` or `inswapper_128.onnx`) on
     * [targetBmp] aligned to the model's canonical 5-point crop, returning the aligned swapped
     * bitmap + forward affine matrix (target -> crop) so the caller can invert back cleanly.
     */
    fun runNeuralSwapper(
        targetBmp: Bitmap,
        leftEye: PointF,
        rightEye: PointF,
        nose: PointF,
        mouthLeft: PointF,
        mouthRight: PointF,
        sourceArcFaceEmbedding: FloatArray,
        swapperName: String,
    ): Pair<Bitmap, Matrix>? {
        val dir = modelDir ?: return null
        val file = resolveSwapperFile(dir, swapperName) ?: return null
        val (session, diskFile) = getSession(file.name) ?: return null
        if (sourceArcFaceEmbedding.size != 512) return null

        val isInswapper = file.name.contains("inswapper", ignoreCase = true)
        var targetInputName: String? = null
        var sourceInputName: String? = null
        var modelSize = if (isInswapper) 128 else 256

        for ((name, info) in session.inputInfo) {
            val shape = (info.info as? TensorInfo)?.shape ?: continue
            if (shape.size == 4) {
                targetInputName = name
                val h = shape[2].toInt()
                if (h in 64..512) modelSize = h
            } else if (shape.size == 2 && shape[1] == 512L) {
                sourceInputName = name
            }
        }
        if (targetInputName == null || sourceInputName == null) return null

        val dstTemplate = if (isInswapper && modelSize == 128) {
            FloatArray(ARCFACE_112.size) { ARCFACE_112[it] * (128f / 112f) }
        } else {
            FloatArray(FFHQ_256_NORM.size) { FFHQ_256_NORM[it] * modelSize }
        }

        val forwardMatrix = Matrix()
        val crop = warpFivePointCrop(
            bmp = targetBmp,
            leftEye = leftEye,
            rightEye = rightEye,
            nose = nose,
            mouthLeft = mouthLeft,
            mouthRight = mouthRight,
            dstPts = dstTemplate,
            size = modelSize,
            outMatrix = forwardMatrix,
        )

        val latentEmb = if (isInswapper) {
            projectInswapperEmap(diskFile, sourceArcFaceEmbedding)
        } else {
            sourceArcFaceEmbedding.copyOf()
        }

        val targetTensorBuf = if (isInswapper) {
            bitmapToNchwBuffer(crop, mean = 0f, std = 255f, swapBgr = false)
        } else {
            bitmapToNchwBuffer(crop, mean = 127.5f, std = 127.5f, swapBgr = false)
        }
        val embBuf = FloatBuffer.allocate(512).apply {
            put(latentEmb)
            rewind()
        }

        return runCatching {
            val ort = getEnv()
            OnnxTensor.createTensor(ort, targetTensorBuf, longArrayOf(1, 3, modelSize.toLong(), modelSize.toLong())).use { tgtT ->
                OnnxTensor.createTensor(ort, embBuf, longArrayOf(1, 512)).use { srcT ->
                    val inputs = mapOf(targetInputName!! to tgtT, sourceInputName!! to srcT)
                    session.run(inputs).use { res ->
                        val outT = res.get(0) as? OnnxTensor ?: return@use null
                        val fb = outT.floatBuffer
                        val swapped = nchwBufferToBitmap(
                            fb = fb,
                            w = modelSize,
                            h = modelSize,
                            zeroToOne = isInswapper,
                        )
                        swapped to forwardMatrix
                    }
                }
            }
        }.onFailure {
            Log.w(TAG, "Neural swapper ${file.name} inference failed", it)
        }.getOrNull()
    }

    /**
     * Runs `gpen_bfr_256.onnx` blind face restoration on [facePatch].
     */
    fun enhanceWithGpen(facePatch: Bitmap): Bitmap? {
        val (session, _) = getSession("gpen_bfr_256.onnx") ?: return null
        val inputName = session.inputNames.firstOrNull() ?: return null
        var size = 256
        val shape = (session.inputInfo[inputName]?.info as? TensorInfo)?.shape
        if (shape != null && shape.size == 4 && shape[2] in 128..512) {
            size = shape[2].toInt()
        }
        val scaled = if (facePatch.width == size && facePatch.height == size) {
            facePatch
        } else {
            Bitmap.createScaledBitmap(facePatch, size, size, true)
        }
        val inBuf = bitmapToNchwBuffer(scaled, mean = 127.5f, std = 127.5f, swapBgr = false)
        return runCatching {
            OnnxTensor.createTensor(getEnv(), inBuf, longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
                session.run(mapOf(inputName to t)).use { res ->
                    val outT = res.get(0) as? OnnxTensor ?: return@use null
                    nchwBufferToBitmap(outT.floatBuffer, size, size, zeroToOne = false)
                }
            }
        }.onFailure {
            Log.w(TAG, "GPEN inference failed", it)
        }.getOrNull()
    }

    /**
     * Runs `bisenet_resnet_34.onnx` 19-class semantic face parsing on [facePatch], returning
     * a soft [0f..1f] facial skin/feature mask matching [outW] x [outH] while excluding hair,
     * hats, eyeglasses frames, neck, and clothing.
     */
    fun parseFaceMask(facePatch: Bitmap, outW: Int, outH: Int): FloatArray? {
        val (session, _) = getSession("bisenet_resnet_34.onnx") ?: return null
        val inputName = session.inputNames.firstOrNull() ?: return null
        val size = 512
        val scaled = if (facePatch.width == size && facePatch.height == size) {
            facePatch
        } else {
            Bitmap.createScaledBitmap(facePatch, size, size, true)
        }

        val px = IntArray(size * size)
        scaled.getPixels(px, 0, size, 0, 0, size, size)
        val plane = size * size
        val fb = FloatBuffer.allocate(3 * plane)
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        for (i in 0 until plane) {
            val c = px[i]
            fb.put(i, (((c ushr 16) and 0xFF) / 255f - mean[0]) / std[0])
            fb.put(plane + i, (((c ushr 8) and 0xFF) / 255f - mean[1]) / std[1])
            fb.put(2 * plane + i, ((c and 0xFF) / 255f - mean[2]) / std[2])
        }
        fb.rewind()

        val rawMask = runCatching {
            OnnxTensor.createTensor(getEnv(), fb, longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
                session.run(mapOf(inputName to t)).use { res ->
                    val outT = res.get(0) as? OnnxTensor ?: return@use null
                    val outShape = outT.info.shape
                    val classes = if (outShape.size == 4) outShape[1].toInt() else 19
                    val oh = if (outShape.size == 4) outShape[2].toInt() else size
                    val ow = if (outShape.size == 4) outShape[3].toInt() else size
                    val outPlane = ow * oh
                    val logits = outT.floatBuffer
                    if (logits.remaining() < classes * outPlane) return@use null
                    val arr = FloatArray(classes * outPlane)
                    logits.get(arr)

                    // CelebAMask-HQ / BiSeNet face region classes:
                    // 1: skin, 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye, 10: nose, 11: mouth, 12: u_lip, 13: l_lip
                    // Exclude: 0 bg, 6 eyeglasses, 7/8 ears, 9 earring, 14 neck, 15 necklace, 16 cloth, 17 hair, 18 hat
                    val m = FloatArray(outPlane)
                    for (p in 0 until outPlane) {
                        var bestC = 0
                        var bestV = arr[p]
                        for (c in 1 until classes) {
                            val v = arr[c * outPlane + p]
                            if (v > bestV) {
                                bestV = v
                                bestC = c
                            }
                        }
                        m[p] = if (bestC in 1..5 || bestC in 10..13) 1f else 0f
                    }
                    Triple(m, ow, oh)
                }
            }
        }.onFailure {
            Log.w(TAG, "BiSeNet face parser failed", it)
        }.getOrNull() ?: return null

        val (srcM, sw, sh) = rawMask
        val out = FloatArray(outW * outH)
        val sx = if (outW > 1) (sw - 1).toFloat() / (outW - 1) else 0f
        val sy = if (outH > 1) (sh - 1).toFloat() / (outH - 1) else 0f
        for (dy in 0 until outH) {
            val fy = dy * sy
            val y0 = fy.toInt().coerceIn(0, sh - 1)
            val y1 = min(y0 + 1, sh - 1)
            val wy = fy - y0
            for (dx in 0 until outW) {
                val fx = dx * sx
                val x0 = fx.toInt().coerceIn(0, sw - 1)
                val x1 = min(x0 + 1, sw - 1)
                val wx = fx - x0
                val top = srcM[y0 * sw + x0] * (1f - wx) + srcM[y0 * sw + x1] * wx
                val bot = srcM[y1 * sw + x0] * (1f - wx) + srcM[y1 * sw + x1] * wx
                out[dy * outW + dx] = top + (bot - top) * wy
            }
        }
        return out
    }

    private fun warpFivePointCrop(
        bmp: Bitmap,
        leftEye: PointF,
        rightEye: PointF,
        nose: PointF,
        mouthLeft: PointF,
        mouthRight: PointF,
        dstPts: FloatArray,
        size: Int,
        outMatrix: Matrix? = null,
    ): Bitmap {
        val srcPts = floatArrayOf(
            leftEye.x, leftEye.y,
            rightEye.x, rightEye.y,
            nose.x, nose.y,
            mouthLeft.x, mouthLeft.y,
        )
        val dstPoly = floatArrayOf(
            dstPts[0], dstPts[1],
            dstPts[2], dstPts[3],
            dstPts[4], dstPts[5],
            dstPts[6], dstPts[7],
        )
        val m = Matrix()
        m.setPolyToPoly(srcPts, 0, dstPoly, 0, 4)
        outMatrix?.set(m)
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(out).drawBitmap(bmp, m, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
        return out
    }

    private fun bitmapToNchwBuffer(
        bmp: Bitmap,
        mean: Float,
        std: Float,
        swapBgr: Boolean,
    ): FloatBuffer {
        val w = bmp.width
        val h = bmp.height
        val plane = w * h
        val px = IntArray(plane)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val fb = FloatBuffer.allocate(3 * plane)
        val invStd = 1f / std
        for (i in 0 until plane) {
            val c = px[i]
            val r = ((c ushr 16) and 0xFF).toFloat()
            val g = ((c ushr 8) and 0xFF).toFloat()
            val b = (c and 0xFF).toFloat()
            if (swapBgr) {
                fb.put(i, (b - mean) * invStd)
                fb.put(plane + i, (g - mean) * invStd)
                fb.put(2 * plane + i, (r - mean) * invStd)
            } else {
                fb.put(i, (r - mean) * invStd)
                fb.put(plane + i, (g - mean) * invStd)
                fb.put(2 * plane + i, (b - mean) * invStd)
            }
        }
        fb.rewind()
        return fb
    }

    private fun nchwBufferToBitmap(
        fb: FloatBuffer,
        w: Int,
        h: Int,
        zeroToOne: Boolean,
    ): Bitmap {
        val plane = w * h
        val px = IntArray(plane)
        val arr = FloatArray(min(fb.remaining(), plane * 3))
        fb.get(arr)
        for (i in 0 until plane) {
            val rRaw = arr.getOrElse(i) { 0f }
            val gRaw = arr.getOrElse(plane + i) { 0f }
            val bRaw = arr.getOrElse(2 * plane + i) { 0f }
            val r = if (zeroToOne) (rRaw * 255f) else ((rRaw * 0.5f + 0.5f) * 255f)
            val g = if (zeroToOne) (gRaw * 255f) else ((gRaw * 0.5f + 0.5f) * 255f)
            val b = if (zeroToOne) (bRaw * 255f) else ((bRaw * 0.5f + 0.5f) * 255f)
            px[i] = (0xFF shl 24) or
                (r.roundToInt().coerceIn(0, 255) shl 16) or
                (g.roundToInt().coerceIn(0, 255) shl 8) or
                b.roundToInt().coerceIn(0, 255)
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(px, 0, w, 0, 0, w, h)
        }
    }

    private fun l2Normalize(v: FloatArray) {
        var sumSq = 0.0
        for (x in v) sumSq += x * x
        if (sumSq > 1e-12) {
            val inv = (1.0 / sqrt(sumSq)).toFloat()
            for (i in v.indices) v[i] *= inv
        }
    }

    private fun projectInswapperEmap(onnxFile: File, emb: FloatArray): FloatArray {
        val stamp = onnxFile.lastModified() xor onnxFile.length()
        val emap = synchronized(this) {
            if (cachedEmapStamp == stamp && cachedInswapperEmap != null) {
                cachedInswapperEmap
            } else {
                extractOnnxEmapMatrix(onnxFile).also {
                    cachedInswapperEmap = it
                    cachedEmapStamp = stamp
                }
            }
        } ?: return emb.copyOf()

        val out = FloatArray(512)
        for (j in 0 until 512) {
            var acc = 0.0
            for (i in 0 until 512) {
                acc += emb[i] * emap[i * 512 + j]
            }
            out[j] = acc.toFloat()
        }
        l2Normalize(out)
        return out
    }

    /**
     * Lightweight ONNX protobuf scanner that locates the final 512x512 float32 `emap`
     * initializer matrix inside `inswapper_128.onnx` without extra protobuf libraries.
     */
    private fun extractOnnxEmapMatrix(file: File): FloatArray? = runCatching {
        val bytes = file.readBytes()
        val targetBytes = 512 * 512 * 4 // 1,048,576 bytes
        val marker = byteArrayOf('e'.code.toByte(), 'm'.code.toByte(), 'a'.code.toByte(), 'p'.code.toByte())
        // Scan backwards from the end of the ONNX file where initializers are serialized
        for (idx in bytes.size - 12 downTo max(0, bytes.size - 8 * 1024 * 1024)) {
            if (bytes[idx] == marker[0] && bytes[idx + 1] == marker[1] &&
                bytes[idx + 2] == marker[2] && bytes[idx + 3] == marker[3]
            ) {
                // Search nearby window for length-delimited raw_data field of size targetBytes
                val windowEnd = min(bytes.size - targetBytes - 4, idx + 256)
                val windowStart = max(0, idx - 64)
                for (p in windowStart..windowEnd) {
                    if (bytes[p] == 0x4A.toByte()) { // field 9 (raw_data), wire type 2 (bytes): (9 << 3) | 2 = 0x4A
                        var pos = p + 1
                        var len = 0
                        var shift = 0
                        while (pos < bytes.size && shift < 35) {
                            val b = bytes[pos++].toInt() and 0xFF
                            len = len or ((b and 0x7F) shl shift)
                            if ((b and 0x80) == 0) break
                            shift += 7
                        }
                        if (len == targetBytes && pos + targetBytes <= bytes.size) {
                            val bb = ByteBuffer.wrap(bytes, pos, targetBytes).order(ByteOrder.LITTLE_ENDIAN)
                            val mat = FloatArray(512 * 512)
                            bb.asFloatBuffer().get(mat)
                            return@runCatching mat
                        }
                    }
                }
            }
        }
        null
    }.getOrNull()
}
