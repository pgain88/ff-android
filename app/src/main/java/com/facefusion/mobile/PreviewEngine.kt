package com.facefusion.mobile

import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

/**
 * Coordinates still and video frame seeking plus the warm preview pipeline used by SwapScreen.
 */
class PreviewEngine {

    data class SourceSlot(val tag: Any, val bgr: ByteArray, val width: Int, val height: Int)

    data class Swapped(
        val bitmap: Bitmap?,
        val faces: Int,
        val error: String? = null,
        val detectionNotice: String? = null,
    )

    private var mmr: MediaMetadataRetriever? = null
    private val mmrLock = Any()
    private var frameCount = 0
    private var durationMs = 0f
    private var seeker: FrameSeeker? = null

    fun openTarget(path: String, fps: Int = 0) {
        synchronized(mmrLock) {
            runCatching { mmr?.release() }
            mmr = runCatching {
                MediaMetadataRetriever().apply { setDataSource(path) }
            }.getOrNull()
            runCatching { seeker?.close() }
            seeker = FrameSeeker.open(path)
            frameCount = runCatching {
                mmr?.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)
                    ?.toInt() ?: 0
            }.getOrDefault(0)
            durationMs = runCatching {
                mmr?.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toFloat() ?: 0f
            }.getOrDefault(0f)
            if (frameCount <= 0 && fps > 0 && durationMs > 0f) {
                frameCount = (durationMs / 1000f * fps).toInt()
            }
            android.util.Log.d(
                "ffpreview",
                "openTarget frames=$frameCount durationMs=$durationMs fps=$fps"
            )
        }
    }

    fun closeTarget() {
        synchronized(mmrLock) {
            runCatching { mmr?.release() }
            mmr = null
            runCatching { seeker?.close() }
            seeker = null
        }
    }

    suspend fun frameAt(timeMs: Float): Bitmap? = withContext(Dispatchers.IO) {
        val bmp = synchronized(mmrLock) {
            val r = mmr ?: return@synchronized null
            val decoded = seeker?.let { fs ->
                runCatching { fs.frameAt((timeMs * 1000).toLong()) }.getOrNull()?.let { bgr ->
                    val w = fs.outWidth
                    val h = fs.outHeight
                    val longEdge = maxOf(w, h)
                    val sc = if (longEdge > MAX_EDGE) MAX_EDGE.toFloat() / longEdge else 1f
                    val dw = (w * sc).toInt().coerceAtLeast(1)
                    val dh = (h * sc).toInt().coerceAtLeast(1)
                    runCatching {
                        val argb = NativePipe.bgrToArgb(bgr, w, h, dw, dh)
                        Bitmap.createBitmap(dw, dh, Bitmap.Config.ARGB_8888).apply {
                            setPixels(argb, 0, dw, 0, 0, dw, dh)
                        }
                    }.getOrNull()
                }
            }
            if (decoded != null) return@synchronized decoded

            val byIndex = if (frameCount > 0 && durationMs > 0f) {
                runCatching {
                    val idx = ((timeMs / durationMs) * frameCount).toInt()
                        .coerceIn(0, frameCount - 1)
                    r.getFrameAtIndex(idx)
                }.getOrNull()
            } else {
                null
            }
            byIndex ?: runCatching {
                r.getFrameAtTime(
                    (timeMs * 1000).toLong(),
                    MediaMetadataRetriever.OPTION_CLOSEST
                )
            }.getOrNull()
        }
        bmp?.let { capped(it) }
    }

    private fun capped(b: Bitmap): Bitmap {
        val longEdge = maxOf(b.width, b.height)
        if (longEdge <= MAX_EDGE) return b
        val s = MAX_EDGE.toFloat() / longEdge
        val w = (b.width * s).toInt().coerceAtLeast(1)
        val h = (b.height * s).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(b, w, h, true)
    }

    private var loadedSwapper: String? = null
    private var loadedOpts: SwapOptions? = null
    private var appliedSlots: List<Any> = emptyList()
    private var appliedVoice: String? = null
    private var audioFps: Double = 0.0
    private var appliedVoiceTrim: Pair<Long, Long>? = null

    val isWarm: Boolean get() = loadedSwapper != null && appliedSlots.isNotEmpty()

    fun invalidate() {
        if (loadedSwapper != null) NativePipe.release()
        loadedSwapper = null
        loadedOpts = null
        appliedSlots = emptyList()
        appliedVoice = null
        appliedVoiceTrim = null
        audioFps = 0.0
    }

    fun applyOptions(opts: SwapOptions) {
        if (loadedSwapper == null || loadedSwapper != opts.swapper) return
        if (loadedOpts == opts) return
        if (NativePipe.setOptions(opts)) {
            loadedOpts = opts
            NativePipe.setSwapEnabled(opts.swapsFace)
        }
    }

    suspend fun applyVoice(
        voicePath: String?,
        trimStartUs: Long,
        trimEndUs: Long,
        fps: Double,
    ) {
        if (loadedSwapper == null || voicePath == null) return
        if (appliedVoice == voicePath && appliedVoiceTrim == (trimStartUs to trimEndUs) &&
            audioFps == fps
        ) return
        val pcm = withContext(Dispatchers.IO) {
            runCatching { AudioDecoder.decode(voicePath, trimStartUs, trimEndUs) }.getOrNull()
        }
        appliedVoice = if (pcm != null && pcm.frames > 0 &&
            NativePipe.setAudio(pcm.samples, pcm.channels, pcm.sampleRate, fps)
        ) {
            voicePath
        } else {
            null
        }
        appliedVoiceTrim = if (appliedVoice != null) (trimStartUs to trimEndUs) else null
        audioFps = fps
    }

    suspend fun ensureReady(
        libDir: String,
        modelDir: String,
        opts: SwapOptions,
        slots: List<SourceSlot>,
        activeSource: Int = 0,
        assignEnabled: Boolean = false,
    ): String? = withContext(Dispatchers.Default) {
        try {
            if (slots.isEmpty() && opts.swapsFace) return@withContext "No source image"
            val tags = slots.map { it.tag }
            val reload = loadedSwapper != opts.swapper
            if (reload) {
                invalidate()
                if (!NativePipe.init(libDir, libDir, modelDir, opts)) {
                    return@withContext "Could not load the pipeline: " + NativePipe.lastError()
                }
                loadedSwapper = opts.swapper
                loadedOpts = opts
                NativePipe.setSwapEnabled(opts.swapsFace)
            } else {
                applyOptions(opts)
                if (appliedSlots == tags) {
                    if (slots.isNotEmpty()) {
                        NativePipe.setActiveSource(activeSource.coerceIn(0, slots.lastIndex))
                    }
                    NativePipe.setFaceAssignEnabled(assignEnabled)
                    return@withContext null
                }
            }

            appliedSlots = emptyList()

            if (slots.isEmpty()) {
                appliedSlots = tags
                NativePipe.setFaceAssignEnabled(false)
                return@withContext null
            }
            if (!NativePipe.setSource(slots[0].bgr, slots[0].width, slots[0].height)) {
                invalidate()
                return@withContext "No face found in the source image"
            }
            for ((i, slot) in slots.withIndex()) {
                if (i == 0) continue
                if (NativePipe.addSource(slot.bgr, slot.width, slot.height) < 0) {
                    invalidate()
                    return@withContext "No face found in source image ${i + 1}"
                }
            }
            appliedSlots = tags
            NativePipe.setActiveSource(activeSource.coerceIn(0, slots.lastIndex))
            NativePipe.setFaceAssignEnabled(assignEnabled)
            null
        } catch (t: Throwable) {
            invalidate()
            t.message ?: "Pipeline initialization failed"
        }
    }

    suspend fun swap(
        frame: Bitmap,
        timeMs: Float = 0f,
        voicePath: String? = null,
    ): Swapped = withContext(Dispatchers.Default) {
        if (!isWarm && loadedSwapper == null) {
            return@withContext Swapped(null, 0, "Pipeline is not loaded")
        }
        runCatching {
            val soft = frame.asArgb8888() ?: return@runCatching Swapped(null, 0, "Bitmap conversion failed")
            try {
                val w = soft.width
                val h = soft.height
                val px = IntArray(w * h)
                soft.getPixels(px, 0, w, 0, 0, w, h)

                val bgr = NativePipe.argbToBgr(px, w, h)
                val frameIndex = if (loadedOpts?.lipSync == true && voicePath != null &&
                    appliedVoice == voicePath
                ) {
                    (timeMs / 1000.0 * audioFps).roundToInt()
                } else {
                    -1
                }
                val faces = NativePipe.processFrameAt(bgr, w, h, frameIndex)
                val notice = NativePipe.lastDetectionNotice().takeIf { it.isNotBlank() }
                if (faces < 0) return@runCatching Swapped(null, 0, NativePipe.lastError(), notice)
                if (faces == 0) return@runCatching Swapped(null, 0, null, notice)

                val out = NativePipe.bgrToArgb(bgr, w, h, w, h)
                val outBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                    setPixels(out, 0, w, 0, 0, w, h)
                }
                Swapped(outBmp, faces, detectionNotice = notice)
            } finally {
                if (soft !== frame) soft.recycle()
            }
        }.getOrElse { Swapped(null, 0, it.message ?: "preview failed") }
    }

    fun release() {
        invalidate()
        closeTarget()
    }

    private companion object {
        const val MAX_EDGE = 1920
    }
}
