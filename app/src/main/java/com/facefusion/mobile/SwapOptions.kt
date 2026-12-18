package com.facefusion.mobile

import android.content.Context
import androidx.compose.runtime.Immutable

/**
 * Runtime knobs passed to the pipeline and persisted in SharedPreferences.
 */
@Immutable
data class SwapOptions(
    val weight: Float = 0.5f,
    val maskBlur: Float = 0.3f,
    val maskPadding: List<Int> = listOf(0, 0, 0, 0),
    val detectorScore: Float = 0.5f,
    val landmarkerScore: Float = 0.5f,
    val referenceDistance: Float = 0.3f,
    val pixelBoost: Int = 1,
    val largestOnly: Boolean = false,
    val faceEnhance: Boolean = false,
    val enhanceBlend: Float = 0.8f,
    val outputFps: Int = 0,
    val outputMaxShortEdge: Int = 0,
    val swapper: String = "hyperswap",
    val trackPeriod: Int = 0,
    val lipSync: Boolean = false,
    val lipSyncWeight: Float = 0.5f,
    val batchAutoSave: Boolean = false,
    val swapEnabled: Boolean = true,
    val faceEdit: Boolean = false,
    val faceAnimate: Boolean = false,
    val editor: List<Float> = List(EDITOR_COUNT) { 0f },
    val sidewaysDetection: Boolean = true,
    val bwDetection: Boolean = true,
) {
    val swapsFace: Boolean
        get() = swapEnabled || (!faceEnhance && !lipSync && !faceEdit && !faceAnimate)

    val pixelBoostPx: Int get() = (pixelBoost.coerceIn(1, 4)) * 256
    val pixelBoostLabel: String get() = "${pixelBoostPx}x${pixelBoostPx}"
    val invocationsPerFace: Int get() = pixelBoost * pixelBoost

    fun save(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putFloat("weight", weight)
            .putFloat("blur", maskBlur)
            .putString("padding", maskPadding.joinToString(","))
            .putFloat("det", detectorScore)
            .putFloat("lm", landmarkerScore)
            .putFloat("ref_dist", referenceDistance)
            .putInt("boost", pixelBoost)
            .putBoolean("largest", largestOnly)
            .putBoolean("enhance", faceEnhance)
            .putFloat("enhance_blend", enhanceBlend)
            .putInt("fps", outputFps)
            .putInt("max_short_edge", outputMaxShortEdge)
            .putString("swapper", swapper)
            .putInt("track_period", trackPeriod)
            .putBoolean("lip_sync", lipSync)
            .putFloat("lip_sync_weight", lipSyncWeight)
            .putBoolean("batch_autosave", batchAutoSave)
            .putBoolean("swap_enabled", swapEnabled)
            .putBoolean("face_edit", faceEdit)
            .putBoolean("face_animate", faceAnimate)
            .putString("editor", editor.joinToString(","))
            .putBoolean("sideways_det", sidewaysDetection)
            .putBoolean("bw_det", bwDetection)
            .apply()
    }

    companion object {
        private const val PREFS = "swap_options"

        const val EDITOR_COUNT = 14
        val EDITOR_SLIDERS = listOf(
            "eyebrow_direction", "eye_gaze_horizontal", "eye_gaze_vertical",
            "eye_open_ratio", "lip_open_ratio",
            "mouth_grim", "mouth_pout", "mouth_purse", "mouth_smile",
            "mouth_position_horizontal", "mouth_position_vertical",
            "head_pitch", "head_yaw", "head_roll",
        )
        val EDITOR_RANGES: List<ClosedFloatingPointRange<Float>> = listOf(
            -10f..10f, -15f..15f, -15f..15f, -20f..20f, -20f..20f,
            -20f..20f, -20f..20f, -20f..20f, -20f..20f,
            -15f..15f, -15f..15f, -20f..20f, -20f..20f, -20f..20f,
        )

        fun parseEditor(spec: String): List<Float> {
            val out = MutableList(EDITOR_COUNT) { 0f }
            for (part in spec.split(",")) {
                val kv = part.split("=", limit = 2)
                if (kv.size != 2) continue
                val i = EDITOR_SLIDERS.indexOf(kv[0].trim())
                val v = kv[1].trim().toFloatOrNull() ?: continue
                if (i >= 0) out[i] = v.coerceIn(EDITOR_RANGES[i].start, EDITOR_RANGES[i].endInclusive)
            }
            return out
        }

        fun load(context: Context): SwapOptions {
            val p = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val pad = (p.getString("padding", "0,0,0,0") ?: "0,0,0,0")
                .split(",").mapNotNull { it.toIntOrNull() }
                .let { if (it.size == 4) it else listOf(0, 0, 0, 0) }
            val ed = (p.getString("editor", "") ?: "")
                .split(",").mapNotNull { it.toFloatOrNull() }
                .let { if (it.size == EDITOR_COUNT) it else List(EDITOR_COUNT) { 0f } }
            return SwapOptions(
                weight = p.getFloat("weight", 0.5f),
                maskBlur = p.getFloat("blur", 0.3f),
                maskPadding = pad,
                detectorScore = p.getFloat("det", 0.5f),
                landmarkerScore = p.getFloat("lm", 0.5f),
                referenceDistance = p.getFloat("ref_dist", 0.3f),
                pixelBoost = p.getInt("boost", 1).coerceIn(1, 4),
                largestOnly = p.getBoolean("largest", false),
                faceEnhance = p.getBoolean("enhance", false),
                enhanceBlend = p.getFloat("enhance_blend", 0.8f),
                outputFps = p.getInt("fps", 0),
                outputMaxShortEdge = p.getInt("max_short_edge", 0),
                swapper = p.getString("swapper", "hyperswap") ?: "hyperswap",
                trackPeriod = p.getInt("track_period", 0),
                lipSync = p.getBoolean("lip_sync", false),
                lipSyncWeight = p.getFloat("lip_sync_weight", 0.5f),
                batchAutoSave = p.getBoolean("batch_autosave", false),
                swapEnabled = p.getBoolean("swap_enabled", true),
                faceEdit = p.getBoolean("face_edit", false),
                faceAnimate = p.getBoolean("face_animate", false),
                editor = ed,
                sidewaysDetection = p.getBoolean("sideways_det", true),
                bwDetection = p.getBoolean("bw_det", true),
            )
        }
    }
}
