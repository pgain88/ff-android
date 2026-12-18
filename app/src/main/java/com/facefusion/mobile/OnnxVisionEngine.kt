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
import android.graphics.Rect
import android.graphics.RectF
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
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
 *  - `codeformer.onnx` / `gfpgan_1.4.onnx` / `gpen_bfr_256.onnx` (neural face restoration)
 *  - `bisenet_resnet_34.onnx` (19-class semantic face parsing for occlusion-aware masking)
 */
object OnnxVisionEngine {

    private const val TAG = "OnnxVisionEngine"

    private data class CachedSession(
        val file: File,
        val lastModified: Long,
        val length: Long,
        val session: OrtSession,
        val epName: String,
        var lastUsedNs: Long,
    )

    private const val HEAVY_MODEL_BYTES = 120L * 1024L * 1024L
    private const val MAX_SESSION_BYTES = 480L * 1024L * 1024L

    private var env: OrtEnvironment? = null
    private var modelDir: File? = null
    private val sessions = HashMap<String, CachedSession>()
    private var cachedInswapperEmap: FloatArray? = null
    private var cachedEmapStamp: Long = -1L

    @Volatile
    var lastStatus: String = ""
        private set

    private val ARCFACE_112 = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f,
    )

    private val ARCFACE_128_NORM = floatArrayOf(
        0.36167656f, 0.40387734f,
        0.63696719f, 0.40235469f,
        0.50019687f, 0.56044219f,
        0.38710391f, 0.72160547f,
        0.61507734f, 0.72034453f,
    )

    private val ENHANCER_PRIORITY = listOf(
        "codeformer.onnx",
        "gfpgan_1.4.onnx",
        "gpen_bfr_256.onnx",
    )

    private val ALL_ONNX_FILES = listOf(
        "arcface_w600k_r50.onnx",
        "hyperswap_1a_256.onnx",
        "hyperswap_1b_256.onnx",
        "hyperswap_1c_256.onnx",
        "inswapper_128.onnx",
        "codeformer.onnx",
        "gfpgan_1.4.onnx",
        "gpen_bfr_256.onnx",
        "bisenet_resnet_34.onnx",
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
        return ALL_ONNX_FILES.any { isReadableModel(File(d, it)) }
    }

    fun hasInswapperOnDisk(): Boolean {
        val d = modelDir ?: return false
        return isReadableModel(File(d, "inswapper_128.onnx"))
    }

    fun hasSwapperReady(swapperName: String): Boolean {
        val d = modelDir ?: return false
        if (!isReadableModel(File(d, "arcface_w600k_r50.onnx"))) return false
        return resolveSwapperFile(d, swapperName) != null
    }

    fun hasEnhancerReady(): Boolean {
        val d = modelDir ?: return false
        return ENHANCER_PRIORITY.any { isReadableModel(File(d, it)) }
    }

    fun activeEnhancerName(): String? {
        val d = modelDir ?: return null
        return ENHANCER_PRIORITY.firstOrNull { isReadableModel(File(d, it)) }
    }

    fun hasFaceParserReady(): Boolean {
        val d = modelDir ?: return false
        return isReadableModel(File(d, "bisenet_resnet_34.onnx"))
    }

    fun statusSummary(swapperName: String): String {
        val d = modelDir ?: return "No model dir"
        val arcOk = isReadableModel(File(d, "arcface_w600k_r50.onnx"))
        val swapFile = resolveSwapperFile(d, swapperName)
        val enhFile = activeEnhancerName()
        val parseOk = isReadableModel(File(d, "bisenet_resnet_34.onnx"))
        if (swapFile != null && !arcOk) {
            return "ONNX paused: missing arcface_w600k_r50.onnx (needed by ${swapFile.name})"
        }
        if (arcOk && swapFile == null) {
            return "ONNX paused: missing hyperswap_1a_256.onnx or inswapper_128.onnx"
        }
        if (arcOk && swapFile != null) {
            val extras = buildList {
                enhFile?.let { add(it.substringBefore('.')) }
                if (parseOk) add("bisenet")
            }
            val extraTag = if (extras.isEmpty()) "" else " + ${extras.joinToString(" + ")}"
            val ep = synchronized(this) { sessions[swapFile.name]?.epName } ?: "CPU"
            return "ONNX Ready ($ep): ${swapFile.name}$extraTag"
        }
        return lastStatus.ifEmpty { "Bundled 468pt 3D Face Mesh + Neural SelfieSeg" }
    }

    private fun isReadableModel(f: File): Boolean =
        f.isFile && f.canRead() && f.length() > 1024L

    private fun resolveSwapperFile(dir: File, swapperName: String): File? {
        val preferred = when (swapperName) {
            "hyperswap_1b" -> listOf("hyperswap_1b_256.onnx", "hyperswap_1a_256.onnx", "inswapper_128.onnx")
            "hyperswap_1c" -> listOf("hyperswap_1c_256.onnx", "hyperswap_1a_256.onnx", "inswapper_128.onnx")
            "inswapper" -> listOf("inswapper_128.onnx", "hyperswap_1a_256.onnx")
            else -> listOf("hyperswap_1a_256.onnx", "hyperswap_1b_256.onnx", "hyperswap_1c_256.onnx", "inswapper_128.onnx")
        }
        return preferred.map { File(dir, it) }.firstOrNull(::isReadableModel)
    }

    private fun getEnv(): OrtEnvironment =
        env ?: OrtEnvironment.getEnvironment().also { env = it }

    private fun evictForBudgetLocked(incomingName: String, incomingBytes: Long) {
        if (incomingBytes >= HEAVY_MODEL_BYTES) {
            val heavyOthers = sessions.entries
                .filter { it.key != incomingName && it.value.length >= HEAVY_MODEL_BYTES }
                .map { it.key }
            for (k in heavyOthers) {
                runCatching { sessions.remove(k)?.session?.close() }
            }
        }
        while (sessions.isNotEmpty()) {
            val total = sessions.values.sumOf { it.length }
            if (total + incomingBytes <= MAX_SESSION_BYTES) break
            val victim = sessions.entries
                .filter { it.key != incomingName }
                .minByOrNull { it.value.lastUsedNs }
                ?.key ?: break
            runCatching { sessions.remove(victim)?.session?.close() }
        }
    }

    private fun getSession(fileName: String): Pair<OrtSession, File>? {
        val dir = modelDir ?: return null
        val file = File(dir, fileName)
        if (!isReadableModel(file)) return null
        synchronized(this) {
            val cached = sessions[fileName]
            if (cached != null &&
                cached.lastModified == file.lastModified() &&
                cached.length == file.length()
            ) {
                cached.lastUsedNs = System.nanoTime()
                return cached.session to file
            }
            runCatching { cached?.session?.close() }
            sessions.remove(fileName)

            // Evict other heavy or stale sessions before allocating native memory so
            // simultaneous models never trigger Android lmkd SIGKILL.
            evictForBudgetLocked(fileName, file.length())

            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)

            // Use CPU EP with BASIC_OPT + SEQUENTIAL execution to prevent XNNPACK / ALL_OPT
            // native SIGSEGV crashes on dynamic-shape PyTorch-exported ONNX graphs.
            val created = try {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                    setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                    setIntraOpNumThreads(threads)
                    setInterOpNumThreads(1)
                }
                try {
                    getEnv().createSession(file.absolutePath, opts) to "CPU"
                } finally {
                    runCatching { opts.close() }
                }
            } catch (err: Throwable) {
                lastStatus = "ONNX load failed for $fileName: ${err.message}"
                Log.w(TAG, "Failed to load ONNX model $fileName", err)
                return null
            }

            sessions[fileName] = CachedSession(
                file = file,
                lastModified = file.lastModified(),
                length = file.length(),
                session = created.first,
                epName = created.second,
                lastUsedNs = System.nanoTime(),
            )
            return created.first to file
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
        lastStatus = ""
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
        var aligned: Bitmap? = null
        return try {
            aligned = warpSimilarityCrop(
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
            val nhwc = isNhwcInput(session, inputName)
            val tensorBuf = bitmapToTensorBuffer(aligned, mean = 127.5f, std = 127.5f, nhwc = nhwc)
            val shape = if (nhwc) longArrayOf(1, size.toLong(), size.toLong(), 3) else longArrayOf(1, 3, size.toLong(), size.toLong())
            OnnxTensor.createTensor(getEnv(), tensorBuf, shape).use { t ->
                session.run(mapOf(inputName to t)).use { res ->
                    val out = res.get(0) as? OnnxTensor ?: return@use null
                    val fb = out.floatBuffer ?: return@use null
                    if (fb.remaining() < 512) return@use null
                    val emb = FloatArray(512)
                    fb.get(emb)
                    l2Normalize(emb)
                    emb
                }
            }
        } catch (t: Throwable) {
            lastStatus = "ArcFace error: ${t.message}"
            Log.w(TAG, "ArcFace inference failed", t)
            null
        } finally {
            aligned?.recycle()
        }
    }

    /**
     * Runs neural face swapping (`hyperswap_1a/1b/1c_256.onnx` or `inswapper_128.onnx`) on
     * [targetBmp] aligned to the model's exact 5-point similarity template, returning the aligned
     * swapped bitmap + forward similarity matrix (target -> crop).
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
        var targetIsNhwc = false

        for ((name, info) in session.inputInfo) {
            val shape = (info.info as? TensorInfo)?.shape ?: continue
            if (shape.size == 4) {
                targetInputName = name
                targetIsNhwc = shape[3] == 3L && shape[1] != 3L
                val dimIdx = if (targetIsNhwc) 1 else 2
                val h = shape[dimIdx].toInt()
                if (h in 64..512) modelSize = h
            } else if (shape.size == 2 && (shape[1] == 512L || shape[1] <= 0L)) {
                sourceInputName = name
            }
        }
        if (targetInputName == null) {
            targetInputName = session.inputNames.firstOrNull { it.contains("target", ignoreCase = true) }
                ?: session.inputNames.firstOrNull { !it.contains("source", ignoreCase = true) }
        }
        if (sourceInputName == null) {
            sourceInputName = session.inputNames.firstOrNull {
                it != targetInputName && (it.contains("source", ignoreCase = true) || it.contains("emb", ignoreCase = true))
            } ?: session.inputNames.firstOrNull { it != targetInputName }
        }
        if (targetInputName == null || sourceInputName == null) return null

        val dstTemplate = if (isInswapper && modelSize == 128) {
            FloatArray(ARCFACE_112.size) { ARCFACE_112[it] * (128f / 112f) }
        } else {
            FloatArray(ARCFACE_128_NORM.size) { ARCFACE_128_NORM[it] * modelSize }
        }

        val forwardMatrix = Matrix()
        var crop: Bitmap? = null
        return try {
            crop = warpSimilarityCrop(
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
                bitmapToTensorBuffer(crop, mean = 0f, std = 255f, nhwc = targetIsNhwc)
            } else {
                bitmapToTensorBuffer(crop, mean = 127.5f, std = 127.5f, nhwc = targetIsNhwc)
            }
            val tgtShape = if (targetIsNhwc) {
                longArrayOf(1, modelSize.toLong(), modelSize.toLong(), 3)
            } else {
                longArrayOf(1, 3, modelSize.toLong(), modelSize.toLong())
            }
            val embBuf = FloatBuffer.allocate(512).apply {
                put(latentEmb)
                rewind()
            }

            val ort = getEnv()
            OnnxTensor.createTensor(ort, targetTensorBuf, tgtShape).use { tgtT ->
                OnnxTensor.createTensor(ort, embBuf, longArrayOf(1, 512)).use { srcT ->
                    val inputs = mapOf(targetInputName to tgtT, sourceInputName to srcT)
                    session.run(inputs).use { res ->
                        val outT = res.get(0) as? OnnxTensor ?: return@use null
                        val outShape = (outT.info as? TensorInfo)?.shape ?: longArrayOf()
                        val outNhwc = outShape.size == 4 && outShape[3] == 3L && outShape[1] != 3L
                        val fb = outT.floatBuffer ?: return@use null
                        val swapped = tensorBufferToBitmap(
                            fb = fb,
                            w = modelSize,
                            h = modelSize,
                            nhwc = outNhwc,
                            hintZeroToOne = isInswapper,
                        )
                        lastStatus = "ONNX ${file.name} OK"
                        swapped to forwardMatrix
                    }
                }
            }
        } catch (t: Throwable) {
            lastStatus = "ONNX ${file.name} failed: ${t.message}"
            Log.w(TAG, "Neural swapper ${file.name} inference failed", t)
            null
        } finally {
            crop?.recycle()
        }
    }

    /**
     * Runs the highest-priority installed neural face restorer:
     * `codeformer.onnx` -> `gfpgan_1.4.onnx` -> `gpen_bfr_256.onnx`.
     */
    fun enhanceFace(facePatch: Bitmap, fidelityWeight: Float = 0.5f): Bitmap? {
        val modelName = activeEnhancerName() ?: return null
        val (session, _) = getSession(modelName) ?: return null
        var imageInputName: String? = null
        var weightInputName: String? = null
        var size = if (modelName.contains("gpen", ignoreCase = true)) 256 else 512
        var nhwc = false

        for ((name, info) in session.inputInfo) {
            val shape = (info.info as? TensorInfo)?.shape ?: continue
            if (shape.size == 4) {
                imageInputName = name
                nhwc = shape[3] == 3L && shape[1] != 3L
                val dimIdx = if (nhwc) 1 else 2
                val h = shape[dimIdx].toInt()
                if (h in 128..512) size = h
            } else if (shape.size <= 1) {
                weightInputName = name
            }
        }
        val imgIn = imageInputName ?: session.inputNames.firstOrNull() ?: return null
        var scaled: Bitmap? = null
        return try {
            scaled = if (facePatch.width == size && facePatch.height == size) {
                facePatch
            } else {
                Bitmap.createScaledBitmap(facePatch, size, size, true)
            }
            val inBuf = bitmapToTensorBuffer(scaled, mean = 127.5f, std = 127.5f, nhwc = nhwc)
            val inShape = if (nhwc) {
                longArrayOf(1, size.toLong(), size.toLong(), 3)
            } else {
                longArrayOf(1, 3, size.toLong(), size.toLong())
            }
            val ort = getEnv()
            OnnxTensor.createTensor(ort, inBuf, inShape).use { imgT ->
                val weightTensor = weightInputName?.let {
                    OnnxTensor.createTensor(ort, fidelityWeight.coerceIn(0f, 1f).toDouble())
                }
                try {
                    val inputs = buildMap<String, OnnxTensor> {
                        put(imgIn, imgT)
                        if (weightInputName != null && weightTensor != null) {
                            put(weightInputName, weightTensor)
                        }
                    }
                    session.run(inputs).use { res ->
                        val outT = res.get(0) as? OnnxTensor ?: return@use null
                        val outShape = (outT.info as? TensorInfo)?.shape ?: longArrayOf()
                        val outNhwc = outShape.size == 4 && outShape[3] == 3L && outShape[1] != 3L
                        val fb = outT.floatBuffer ?: return@use null
                        tensorBufferToBitmap(fb, size, size, nhwc = outNhwc, hintZeroToOne = false)
                    }
                } finally {
                    weightTensor?.close()
                }
            }
        } catch (t: Throwable) {
            lastStatus = "$modelName error: ${t.message}"
            Log.w(TAG, "Enhancer $modelName inference failed", t)
            null
        } finally {
            if (scaled != null && scaled !== facePatch) scaled.recycle()
        }
    }

    /**
     * Runs `bisenet_resnet_34.onnx` 19-class semantic face parsing on a wide 1.65x context crop
     * around [faceBox] in [targetBmp], then projects the facial skin/feature mask cleanly into the
     * [bx0, by0, bx1, by1] ROI at [outW] x [outH].
     *
     * Returns null if BiSeNet rejects/misfires (< 12% core face coverage) so a bad parse can
     * never wipe out the swap.
     */
    fun parseFaceMaskForRegion(
        targetBmp: Bitmap,
        faceBox: RectF,
        bx0: Int,
        by0: Int,
        bx1: Int,
        by1: Int,
        outW: Int,
        outH: Int,
    ): FloatArray? {
        val (session, _) = getSession("bisenet_resnet_34.onnx") ?: return null
        val inputName = session.inputNames.firstOrNull() ?: return null
        val size = 512

        // Wide 1.65x square context crop matching CelebAMask-HQ BiSeNet training framing
        val cx = faceBox.centerX()
        val cy = faceBox.centerY() - faceBox.height() * 0.04f
        val ctxHalf = max(faceBox.width(), faceBox.height()) * 0.825f
        val ctxRect = RectF(cx - ctxHalf, cy - ctxHalf, cx + ctxHalf, cy + ctxHalf)

        var ctxCrop: Bitmap? = null
        val rawMask = try {
            ctxCrop = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            val ctxCanvas = Canvas(ctxCrop)
            ctxCanvas.drawColor(android.graphics.Color.rgb(128, 128, 128))
            val m = Matrix().apply {
                setRectToRect(ctxRect, RectF(0f, 0f, size.toFloat(), size.toFloat()), Matrix.ScaleToFit.FILL)
            }
            ctxCanvas.drawBitmap(targetBmp, m, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))

            val px = IntArray(size * size)
            ctxCrop.getPixels(px, 0, size, 0, 0, size, size)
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

            OnnxTensor.createTensor(getEnv(), fb, longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
                session.run(mapOf(inputName to t)).use { res ->
                    val outT = res.get(0) as? OnnxTensor ?: return@use null
                    val outShape = (outT.info as? TensorInfo)?.shape ?: longArrayOf()
                    val classes = if (outShape.size == 4 && outShape[1] > 0L) outShape[1].toInt() else 19
                    val oh = if (outShape.size == 4 && outShape[2] > 0L) outShape[2].toInt() else size
                    val ow = if (outShape.size == 4 && outShape[3] > 0L) outShape[3].toInt() else size
                    val outPlane = ow * oh
                    val logits = outT.floatBuffer ?: return@use null
                    if (logits.remaining() < classes * outPlane) return@use null
                    val arr = FloatArray(classes * outPlane)
                    logits.get(arr)

                    // CelebAMask-HQ classes:
                    // Face: 1: skin, 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye, 10: nose, 11: mouth, 12: u_lip, 13: l_lip
                    // Occlusions: 6: eyeglasses, 17: hair, 18: hat
                    val mArr = FloatArray(outPlane)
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
                        mArr[p] = when {
                            bestC in 1..5 || bestC in 10..13 -> 1f
                            bestC == 6 || bestC == 17 || bestC == 18 -> 0f
                            else -> 0.12f
                        }
                    }
                    Triple(mArr, ow, oh)
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "BiSeNet face parser failed", t)
            null
        } finally {
            ctxCrop?.recycle()
        } ?: return null

        val (srcM, sw, sh) = rawMask
        val out = FloatArray(outW * outH)
        val bw = (bx1 - bx0).toFloat().coerceAtLeast(1f)
        val bh = (by1 - by0).toFloat().coerceAtLeast(1f)
        val ctxW = ctxRect.width().coerceAtLeast(1f)
        val ctxH = ctxRect.height().coerceAtLeast(1f)

        var coreSum = 0.0
        var coreCount = 0
        for (dy in 0 until outH) {
            val imgY = by0 + (dy + 0.5f) / outH * bh
            val nyCtx = ((imgY - ctxRect.top) / ctxH).coerceIn(0f, 1f)
            val fy = nyCtx * (sh - 1)
            val y0 = fy.toInt().coerceIn(0, sh - 1)
            val y1 = min(y0 + 1, sh - 1)
            val wy = fy - y0
            val inCoreY = dy in (outH / 4)..(outH * 3 / 4)
            for (dx in 0 until outW) {
                val imgX = bx0 + (dx + 0.5f) / outW * bw
                val nxCtx = ((imgX - ctxRect.left) / ctxW).coerceIn(0f, 1f)
                val fx = nxCtx * (sw - 1)
                val x0 = fx.toInt().coerceIn(0, sw - 1)
                val x1 = min(x0 + 1, sw - 1)
                val wx = fx - x0
                val top = srcM[y0 * sw + x0] * (1f - wx) + srcM[y0 * sw + x1] * wx
                val bot = srcM[y1 * sw + x0] * (1f - wx) + srcM[y1 * sw + x1] * wx
                val v = (top + (bot - top) * wy).coerceIn(0f, 1f)
                out[dy * outW + dx] = v
                if (inCoreY && dx in (outW / 4)..(outW * 3 / 4)) {
                    coreSum += v
                    coreCount++
                }
            }
        }
        // Guard against misfire wiping out the entire swap
        if (coreCount == 0 || coreSum / coreCount < 0.14) {
            return null
        }
        return out
    }

    private fun isNhwcInput(session: OrtSession, inputName: String): Boolean {
        val shape = (session.inputInfo[inputName]?.info as? TensorInfo)?.shape ?: return false
        return shape.size == 4 && shape[3] == 3L && shape[1] != 3L
    }

    /**
     * Computes an exact 5-point Umeyama 2D similarity transform (`scale * R + t`, 4 DOF) so
     * eye/nose/mouth alignment matches ArcFace / HyperSwap / InSwapper checkpoints without
     * perspective distortion or singular matrix fallbacks.
     */
    private fun estimateSimilarityTransform(
        leftEye: PointF,
        rightEye: PointF,
        nose: PointF,
        mouthLeft: PointF,
        mouthRight: PointF,
        dstPts: FloatArray,
    ): Matrix {
        val sx = floatArrayOf(leftEye.x, rightEye.x, nose.x, mouthLeft.x, mouthRight.x)
        val sy = floatArrayOf(leftEye.y, rightEye.y, nose.y, mouthLeft.y, mouthRight.y)
        val dx = floatArrayOf(dstPts[0], dstPts[2], dstPts[4], dstPts[6], dstPts[8])
        val dy = floatArrayOf(dstPts[1], dstPts[3], dstPts[5], dstPts[7], dstPts[9])
        val n = 5f

        var msx = 0f; var msy = 0f; var mdx = 0f; var mdy = 0f
        for (i in 0 until 5) {
            msx += sx[i]; msy += sy[i]; mdx += dx[i]; mdy += dy[i]
        }
        msx /= n; msy /= n; mdx /= n; mdy /= n

        var varSrc = 0.0
        var aSum = 0.0
        var bSum = 0.0
        for (i in 0 until 5) {
            val ux = (sx[i] - msx).toDouble()
            val uy = (sy[i] - msy).toDouble()
            val vx = (dx[i] - mdx).toDouble()
            val vy = (dy[i] - mdy).toDouble()
            varSrc += ux * ux + uy * uy
            aSum += ux * vx + uy * vy
            bSum += ux * vy - uy * vx
        }

        val scaleSafe = if (varSrc > 1e-6) 1.0 / varSrc else 0.0
        val a = (aSum * scaleSafe).toFloat()
        val b = (bSum * scaleSafe).toFloat()
        val tx = mdx - (a * msx - b * msy)
        val ty = mdy - (b * msx + a * msy)

        return Matrix().apply {
            setValues(
                floatArrayOf(
                    a, -b, tx,
                    b, a, ty,
                    0f, 0f, 1f,
                )
            )
        }
    }

    private fun warpSimilarityCrop(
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
        val m = estimateSimilarityTransform(leftEye, rightEye, nose, mouthLeft, mouthRight, dstPts)
        outMatrix?.set(m)
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(out).drawBitmap(bmp, m, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
        return out
    }

    private fun bitmapToTensorBuffer(
        bmp: Bitmap,
        mean: Float,
        std: Float,
        nhwc: Boolean,
    ): FloatBuffer {
        val w = bmp.width
        val h = bmp.height
        val plane = w * h
        val px = IntArray(plane)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val fb = FloatBuffer.allocate(3 * plane)
        val invStd = 1f / std
        if (nhwc) {
            for (i in 0 until plane) {
                val c = px[i]
                val o = i * 3
                fb.put(o, (((c ushr 16) and 0xFF) - mean) * invStd)
                fb.put(o + 1, (((c ushr 8) and 0xFF) - mean) * invStd)
                fb.put(o + 2, ((c and 0xFF) - mean) * invStd)
            }
        } else {
            for (i in 0 until plane) {
                val c = px[i]
                fb.put(i, (((c ushr 16) and 0xFF) - mean) * invStd)
                fb.put(plane + i, (((c ushr 8) and 0xFF) - mean) * invStd)
                fb.put(2 * plane + i, ((c and 0xFF) - mean) * invStd)
            }
        }
        fb.rewind()
        return fb
    }

    private fun tensorBufferToBitmap(
        fb: FloatBuffer,
        w: Int,
        h: Int,
        nhwc: Boolean,
        hintZeroToOne: Boolean,
    ): Bitmap {
        val plane = w * h
        val px = IntArray(plane)
        val arr = FloatArray(min(fb.remaining(), plane * 3))
        fb.get(arr)

        // Auto-detect [-1, 1] vs [0, 1] vs [0, 255] value range from tensor statistics
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        val step = max(1, arr.size / 2048)
        var k = 0
        while (k < arr.size) {
            val v = arr[k]
            if (v < minV) minV = v
            if (v > maxV) maxV = v
            k += step
        }
        val mode = when {
            maxV > 3.5f -> 255
            minV < -0.15f -> -1
            hintZeroToOne -> 1
            maxV <= 1.15f && minV >= -0.05f -> 1
            else -> -1
        }

        for (i in 0 until plane) {
            val rRaw: Float
            val gRaw: Float
            val bRaw: Float
            if (nhwc) {
                val o = i * 3
                rRaw = arr.getOrElse(o) { 0f }
                gRaw = arr.getOrElse(o + 1) { 0f }
                bRaw = arr.getOrElse(o + 2) { 0f }
            } else {
                rRaw = arr.getOrElse(i) { 0f }
                gRaw = arr.getOrElse(plane + i) { 0f }
                bRaw = arr.getOrElse(2 * plane + i) { 0f }
            }
            val r = when (mode) {
                255 -> rRaw
                1 -> rRaw * 255f
                else -> (rRaw * 0.5f + 0.5f) * 255f
            }
            val g = when (mode) {
                255 -> gRaw
                1 -> gRaw * 255f
                else -> (gRaw * 0.5f + 0.5f) * 255f
            }
            val b = when (mode) {
                255 -> bRaw
                1 -> bRaw * 255f
                else -> (bRaw * 0.5f + 0.5f) * 255f
            }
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
                extractOnnxEmapMatrixTail(onnxFile).also {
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
     * Memory-safe tail reader that scans only the last 8 MB of `inswapper_128.onnx` to extract
     * the 512x512 float32 `emap` initializer without allocating 554 MB on the Java heap.
     */
    private fun extractOnnxEmapMatrixTail(file: File): FloatArray? = runCatching {
        val totalLen = file.length()
        val windowLen = min(totalLen, 8L * 1024L * 1024L).toInt()
        val startOffset = totalLen - windowLen
        val tail = ByteArray(windowLen)
        RandomAccessFile(file, "r").use { raf ->
            raf.seek(startOffset)
            raf.readFully(tail)
        }

        val targetBytes = 512 * 512 * 4 // 1,048,576 bytes
        val marker = byteArrayOf('e'.code.toByte(), 'm'.code.toByte(), 'a'.code.toByte(), 'p'.code.toByte())
        for (idx in tail.size - 12 downTo 0) {
            if (tail[idx] == marker[0] && tail[idx + 1] == marker[1] &&
                tail[idx + 2] == marker[2] && tail[idx + 3] == marker[3]
            ) {
                val windowEnd = min(tail.size - targetBytes - 4, idx + 256)
                val windowStart = max(0, idx - 64)
                for (p in windowStart..windowEnd) {
                    if (tail[p] == 0x4A.toByte()) {
                        var pos = p + 1
                        var len = 0
                        var shift = 0
                        while (pos < tail.size && shift < 35) {
                            val b = tail[pos++].toInt() and 0xFF
                            len = len or ((b and 0x7F) shl shift)
                            if ((b and 0x80) == 0) break
                            shift += 7
                        }
                        if (len == targetBytes && pos + targetBytes <= tail.size) {
                            val bb = ByteBuffer.wrap(tail, pos, targetBytes).order(ByteOrder.LITTLE_ENDIAN)
                            val mat = FloatArray(512 * 512)
                            bb.asFloatBuffer().get(mat)
                            return@runCatching mat
                        }
                    }
                }
            }
        }
        null
    }.onFailure {
        Log.w(TAG, "Failed scanning emap in ${file.name}", it)
    }.getOrNull()
}
