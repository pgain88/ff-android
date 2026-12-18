package com.facefusion.mobile

import android.app.ActivityManager
import android.content.Context
import java.io.File

/**
 * Model inventory, file naming, and capability resolution.
 *
 * Tracks exact expected `.bin` (and `.ncnn.param`/`.ncnn.bin`) filenames on disk so the user
 * knows which files they can fetch and upload themselves, while keeping the built-in ML Kit
 * pipeline always available (`missing()` is non-blocking and returns `emptyList()`).
 *
 * Zero hash or byte-length verification is enforced: any readable non-empty uploaded file
 * matching a filename is accepted on disk as-is.
 */
object ModelPaths {

    const val ONNX_TIER = "onnx"
    const val NCNN_TIER = "ncnn"
    const val MLKIT_TIER = "mlkit"
    const val LIVEPORTRAIT = "liveportrait"
    const val DEFAULT_GUIDANCE_TIER = ONNX_TIER

    private const val PREFS = "model_prefs"
    private const val KEY_FORCED_BACKEND = "forced_backend"
    private const val KEY_NCNN_GPU = "ncnn_gpu"
    private const val KEY_LOW_MEMORY = "low_memory"
    private const val KEY_GUIDANCE_TIER = "guidance_tier"
    private const val KEY_REJECTED_TIERS = "rejected_tiers"
    private const val KEY_REJECTED_WHY = "rejected_why_"

    val QNN_TIERS = listOf("v81s97", "v81", "v79", "v73", "v68")
    val ALL_TIERS = listOf(ONNX_TIER) + QNN_TIERS + NCNN_TIER

    private val LIVEPORTRAIT_FILES = listOf("lp_feature", "lp_motion", "lp_gencut", "lp_mlp")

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

    private val NCNN_STEMS = mapOf(
        "yoloface" to "yoloface_8n_b1",
        "fan2d" to "2dfan4_heatmaps",
        "arcface" to "arcface_w600k_r50_b1",
        "hyperswap" to "hyperswap_1a_256_fp32",
        "hyperswap_1b" to "hyperswap_1b_256_fp32",
        "hyperswap_1c" to "hyperswap_1c_256_fp32",
        "gpen" to "gpen_ncnn",
    )

    private val ALL_LOGICAL_MODELS = listOf(
        "yoloface",
        "fan2d",
        "arcface",
        "hyperswap",
        "hyperswap_1b",
        "hyperswap_1c",
        "codeformer",
        "gfpgan",
        "gpen",
        "face_parser",
        "edtalk",
        LIVEPORTRAIT,
        "fan685",
        "inswapper",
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

    fun guidanceTier(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_GUIDANCE_TIER, DEFAULT_GUIDANCE_TIER)
            ?.takeIf { it in ALL_TIERS }
            ?: DEFAULT_GUIDANCE_TIER

    fun setGuidanceTier(context: Context, value: String) {
        val safe = if (value in ALL_TIERS) value else DEFAULT_GUIDANCE_TIER
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_GUIDANCE_TIER, safe).apply()
    }

    /**
     * Resolves the tier whose files exist on disk, else the user's selected guidance tier
     * (so Settings shows the exact filenames to fetch).
     */
    fun tier(context: Context): String {
        val forced = forcedBackend(context)
        if (forced == NCNN_TIER) return NCNN_TIER
        val d = dir(context)
        val selected = guidanceTier(context)
        if (ALL_LOGICAL_MODELS.any { model ->
                val files = filesFor(selected, model)
                files.isNotEmpty() && files.any { File(d, it).let { f -> f.canRead() && f.length() > 0L } }
            }) {
            return selected
        }
        val onDisk = ALL_TIERS.firstOrNull { t ->
            ALL_LOGICAL_MODELS.any { model ->
                val files = filesFor(t, model)
                files.isNotEmpty() && files.any { File(d, it).let { f -> f.canRead() && f.length() > 0L } }
            }
        }
        return onDisk ?: selected
    }

    fun tierChain(context: Context): List<String> = listOf(tier(context))

    fun backend(context: Context): String =
        if (OnnxVisionEngine.hasAnyNeuralModel()) ONNX_TIER else MLKIT_TIER

    fun apply(context: Context) {
        OnnxVisionEngine.setModelDir(dir(context))
        NativePipe.ensureLoaded()
    }

    /**
     * Expected filename(s) for [model] under [tier].
     */
    fun filesFor(tier: String, model: String): List<String> = when {
        tier == ONNX_TIER -> ONNX_FILES[model]?.let { listOf(it) } ?: emptyList()
        tier == NCNN_TIER -> {
            val stem = NCNN_STEMS[model]
            if (stem == null) emptyList() else listOf("$stem.ncnn.param", "$stem.ncnn.bin")
        }
        tier == MLKIT_TIER -> emptyList()
        model == LIVEPORTRAIT -> LIVEPORTRAIT_FILES.map { "${it}_${tier}.bin" }
        else -> listOf("${model}_${tier}.bin")
    }

    /**
     * True if every expected file for [model] under [tier] exists on disk and is non-empty.
     * Performs NO hash or expected-size verification.
     */
    fun presentOnDisk(dir: File, tier: String, model: String): Boolean {
        val f = filesFor(tier, model)
        return f.isNotEmpty() && f.all { name ->
            File(dir, name).let { it.canRead() && it.length() > 0L }
        }
    }

    fun uploadedFilesCount(context: Context): Int {
        val d = dir(context)
        return d.listFiles()?.count { it.isFile && it.canRead() && it.length() > 0L } ?: 0
    }

    fun allKnownFilenamesForTier(tier: String): Set<String> =
        ALL_LOGICAL_MODELS.flatMap { filesFor(tier, it) }.toSet()

    fun extraUploadedFiles(context: Context, shownTier: String): List<File> {
        val d = dir(context)
        val shownKnown = allKnownFilenamesForTier(shownTier)
        val otherTierKnown = variantsOnDisk(context)
            .filter { it != shownTier }
            .flatMap { allKnownFilenamesForTier(it) }
            .toSet()
        return (d.listFiles() ?: emptyArray())
            .filter { it.isFile && it.length() > 0L && it.name !in shownKnown && it.name !in otherTierKnown }
            .sortedBy { it.name }
    }

    /**
     * Service availability check: built-in ML Kit pipeline always backs all models so missing
     * external `.bin` files never block Swap, Live, Portrait, or Batch execution.
     */
    fun present(dir: File, tier: String, model: String): Boolean =
        model in BUILTIN_MODELS || presentOnDisk(dir, tier, model)

    /**
     * Non-blocking: always returns an empty list so the user can continue using the service
     * even when `.bin` files are missing. Use [missingOnDisk] to display missing filenames.
     */
    fun missing(context: Context, tier: String, swapper: String): List<String> = emptyList()

    /**
     * Lists logical model roles whose expected `.bin` / `.ncnn.*` files are not yet on disk.
     */
    fun missingOnDisk(context: Context, tier: String, swapper: String): List<String> {
        val d = dir(context)
        return listOf("yoloface", "fan2d", "arcface", swapper)
            .filter { !presentOnDisk(d, tier, it) }
    }

    fun variantsOnDisk(context: Context): List<String> {
        val d = dir(context)
        return ALL_TIERS.filter { t ->
            ALL_LOGICAL_MODELS.any { model ->
                val files = filesFor(t, model)
                files.isNotEmpty() && files.any { File(d, it).let { f -> f.canRead() && f.length() > 0L } }
            }
        }
    }

    fun forcedBackend(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_FORCED_BACKEND, "").orEmpty()

    fun setForcedBackend(context: Context, value: String) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_FORCED_BACKEND, value).apply()
    }

    fun ncnnGpu(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_NCNN_GPU, "auto") ?: "auto"

    fun setNcnnGpu(context: Context, value: String) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_NCNN_GPU, value).apply()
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

    fun rejectedTiers(context: Context): Set<String> =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getStringSet(KEY_REJECTED_TIERS, emptySet())?.toSet() ?: emptySet()

    fun rejectedReason(context: Context, tier: String): String? =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString("${KEY_REJECTED_WHY}_$tier", null)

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
