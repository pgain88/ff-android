package com.facefusion.mobile

import android.app.ActivityManager
import android.content.Context
import java.io.File

/**
 * ONNX-only model inventory, file naming, and capability resolution.
 *
 * Only `.onnx` neural models are supported and shown. Missing external `.onnx` files
 * never block execution because the built-in ML Kit pipeline remains available.
 */
object ModelPaths {

    const val ONNX_TIER = "onnx"
    const val MLKIT_TIER = "mlkit"
    const val LIVEPORTRAIT = "liveportrait"

    private const val PREFS = "model_prefs"
    private const val KEY_LOW_MEMORY = "low_memory"
    private const val KEY_REJECTED_TIERS = "rejected_tiers"
    private const val KEY_REJECTED_WHY = "rejected_why_"

    private val ONNX_FILES = mapOf(
        "arcface" to "arcface_w600k_r50.onnx",
        "hyperswap" to "hyperswap_1a_256.onnx",
        "hyperswap_1b" to "hyperswap_1b_256.onnx",
        "hyperswap_1c" to "hyperswap_1c_256.onnx",
        "inswapper" to "inswapper_128.onnx",
        "codeformer" to "codeformer.onnx",
        "gfpgan" to "gfpgan_1.4.onnx",
        "gpen" to "gpen_bfr_256.onnx",
        "face_parser" to "bisenet_resnet_34.onnx",
    )

    private val BUILTIN_MODELS = setOf(
        "yoloface", "fan2d", "arcface",
        "hyperswap", "hyperswap_1b", "hyperswap_1c",
        "codeformer", "gfpgan", "gpen",
        "face_parser", "edtalk", LIVEPORTRAIT,
        "fan685",
    )

    fun dir(context: Context): File =
        File(context.getExternalFilesDir(null), "models").apply { mkdirs() }

    fun tier(context: Context): String = ONNX_TIER

    fun tierChain(context: Context): List<String> = listOf(ONNX_TIER)

    fun backend(context: Context): String =
        if (OnnxVisionEngine.hasAnyNeuralModel()) ONNX_TIER else MLKIT_TIER

    fun apply(context: Context) {
        OnnxVisionEngine.setModelDir(dir(context))
        NativePipe.ensureLoaded()
    }

    /**
     * Expected `.onnx` filename(s) for [model]. Non-ONNX tiers are not supported.
     */
    fun filesFor(tier: String, model: String): List<String> =
        if (tier == ONNX_TIER) ONNX_FILES[model]?.let { listOf(it) } ?: emptyList()
        else emptyList()

    fun isOnnxFileName(name: String): Boolean = name.trim().endsWith(".onnx", ignoreCase = true)

    fun presentOnDisk(dir: File, tier: String, model: String): Boolean {
        val f = filesFor(tier, model)
        return f.isNotEmpty() && f.all { name ->
            File(dir, name).let { it.canRead() && it.length() > 0L }
        }
    }

    fun uploadedFilesCount(context: Context): Int {
        val d = dir(context)
        return d.listFiles()?.count {
            it.isFile && it.canRead() && it.length() > 0L && isOnnxFileName(it.name)
        } ?: 0
    }

    fun allKnownFilenamesForTier(tier: String): Set<String> =
        if (tier == ONNX_TIER) ONNX_FILES.values.toSet() else emptySet()

    fun extraUploadedFiles(context: Context): List<File> {
        val d = dir(context)
        val known = ONNX_FILES.values.toSet()
        return (d.listFiles() ?: emptyArray())
            .filter {
                it.isFile && it.length() > 0L && isOnnxFileName(it.name) && it.name !in known
            }
            .sortedBy { it.name }
    }

    fun present(dir: File, tier: String, model: String): Boolean =
        model in BUILTIN_MODELS || presentOnDisk(dir, tier, model)

    fun missing(context: Context, tier: String, swapper: String): List<String> = emptyList()

    fun missingOnDisk(context: Context, tier: String, swapper: String): List<String> {
        val d = dir(context)
        return listOf("arcface", swapper)
            .filter { filesFor(ONNX_TIER, it).isNotEmpty() && !presentOnDisk(d, ONNX_TIER, it) }
    }

    fun lowMemory(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_LOW_MEMORY, "auto") ?: "auto"

    fun setLowMemory(context: Context, value: String) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_LOW_MEMORY, value).apply()
    }

    fun lowMemoryOn(context: Context): Boolean {
        val pref = lowMemory(context)
        if (pref == "on") return true
        if (pref == "off") return false
        val am = context.getSystemService(ActivityManager::class.java) ?: return false
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        return mi.totalMem < 5L * 1024 * 1024 * 1024
    }

    fun rejectTier(context: Context, tier: String, reason: String) {
        if (tier.isBlank()) return
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val existing = prefs.getStringSet(KEY_REJECTED_TIERS, emptySet()).orEmpty().toMutableSet()
        existing.add(tier)
        prefs.edit()
            .putStringSet(KEY_REJECTED_TIERS, existing)
            .putString("${KEY_REJECTED_WHY}_$tier", reason)
            .apply()
    }
}
