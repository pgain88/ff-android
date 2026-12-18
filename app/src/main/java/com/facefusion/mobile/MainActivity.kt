package com.facefusion.mobile

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.facefusion.mobile.ui.AppScaffold
import com.facefusion.mobile.ui.DeviceUi
import com.facefusion.mobile.ui.FaceFusionTheme
import com.facefusion.mobile.ui.LiveFullscreen
import com.facefusion.mobile.ui.LivePlayerOverlay
import com.facefusion.mobile.ui.LiveScreen
import com.facefusion.mobile.ui.ModelRow
import com.facefusion.mobile.ui.ModelSection
import com.facefusion.mobile.ui.PreviewUi
import com.facefusion.mobile.ui.RunUi
import com.facefusion.mobile.ui.SavedFace
import com.facefusion.mobile.ui.SavedFacesDialog
import com.facefusion.mobile.ui.Screen
import com.facefusion.mobile.ui.SettingsScreen
import com.facefusion.mobile.ui.SwapScreen
import com.facefusion.mobile.ui.ThemePrefs
import com.facefusion.mobile.ui.TrimEdge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {

    private lateinit var preview: PreviewEngine
    private lateinit var live: LiveEngine
    private lateinit var player: LivePlayer

    private fun libDir() = applicationInfo.nativeLibraryDir
    private fun modelDir() = ModelPaths.dir(this).absolutePath

    private fun holderLabel(holder: String?): String = when (holder) {
        "preview" -> getString(R.string.pipe_holder_preview)
        "swap" -> getString(R.string.pipe_holder_swap)
        "api" -> getString(R.string.pipe_holder_api)
        "live" -> getString(R.string.pipe_holder_live)
        else -> getString(R.string.pipe_holder_other)
    }

    private fun previewIntervalMs(): Long = 80L

    private fun loadSavedFaces(dir: File): List<SavedFace> =
        (dir.listFiles() ?: emptyArray())
            .filter { it.isFile && it.length() > 0 }
            .sortedByDescending { it.lastModified() }
            .mapNotNull { file ->
                val bmp = MediaHelpers.decodeOriented(file, maxEdge = 1024) ?: return@mapNotNull null
                val thumb = Bitmap.createScaledBitmap(bmp, 96, 96, true)
                if (thumb !== bmp) bmp.recycle()
                SavedFace(Uri.fromFile(file), thumb, file.lastModified())
            }

    private fun saveFaceToLibrary(
        dir: File,
        bmp: Bitmap,
        tag: Long,
        list: MutableList<SavedFace>,
    ): SavedFace? = runCatching {
        val out = File(dir, "face_$tag.jpg")
        out.outputStream().use { s -> bmp.compress(Bitmap.CompressFormat.JPEG, 92, s) }
        val thumb = Bitmap.createScaledBitmap(bmp, 96, 96, true)
        SavedFace(Uri.fromFile(out), thumb, out.lastModified()).also { list.add(0, it) }
    }.getOrNull()

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)

        BugReport.install(applicationContext)
        ModelPaths.apply(this)
        ApiService.restore(this)
        ModelDownload.loadSource(this)

        preview = PreviewEngine()
        live = LiveEngine()
        player = LivePlayer()

        setContent {
            var darkTheme by remember { mutableStateOf(ThemePrefs.load(this@MainActivity)) }
            FaceFusionTheme(darkTheme = darkTheme) {
                App(
                    darkTheme = darkTheme,
                    onSetTheme = { dark ->
                        darkTheme = dark
                        ThemePrefs.save(this@MainActivity, dark)
                    },
                )
            }
        }
    }

    override fun onDestroy() {
        preview.release()
        live.stop()
        player.stop()
        super.onDestroy()
    }

    private fun buildModelSections(guidanceTier: String): List<ModelSection> {
        val dir = ModelPaths.dir(this)
        val specs: List<Triple<String, String, Boolean>> = listOf(
            Triple("yoloface", getString(R.string.model_detector), true),
            Triple("fan2d", getString(R.string.model_landmarker), true),
            Triple("arcface", getString(R.string.model_recogniser), true),
            Triple("hyperswap", getString(R.string.model_swapper), true),
            Triple("hyperswap_1b", "${getString(R.string.model_swapper)} (1b)", false),
            Triple("hyperswap_1c", "${getString(R.string.model_swapper)} (1c)", false),
            Triple("codeformer", getString(R.string.model_enhancer_codeformer), false),
            Triple("gfpgan", getString(R.string.model_enhancer_gfpgan), false),
            Triple("gpen", getString(R.string.model_enhancer), false),
            Triple("face_parser", getString(R.string.model_face_parser), false),
            Triple("edtalk", getString(R.string.model_lip_syncer_256), false),
            Triple(ModelPaths.LIVEPORTRAIT, getString(R.string.model_face_editor), false),
            Triple("fan685", getString(R.string.model_landmark_refiner), false),
            Triple("inswapper", getString(R.string.model_swapper_retired), false),
        )

        fun sectionFor(tier: String, active: Boolean, note: String?): ModelSection {
            val rows = specs.mapNotNull { (model, label, required) ->
                val files = ModelPaths.filesFor(tier, model)
                if (files.isEmpty()) return@mapNotNull null
                val diskFiles = files.map { File(dir, it) }
                val present = diskFiles.all { it.canRead() && it.length() > 0L }
                if (model == "inswapper" && !present && tier != ModelPaths.ONNX_TIER) return@mapNotNull null
                val bytes = diskFiles.sumOf { if (it.isFile) it.length() else 0L }
                ModelRow(
                    label = label,
                    fileName = if (files.size == 1) files.first() else files.joinToString(", "),
                    bytes = bytes,
                    present = present,
                    required = required,
                    files = files,
                )
            }
            val presentCount = rows.count { it.present }
            val totalBytes = rows.filter { it.present }.sumOf { it.bytes }
            val title = when (tier) {
                ModelPaths.ONNX_TIER -> getString(R.string.set_models_onnx)
                ModelPaths.NCNN_TIER -> getString(R.string.set_models_gpu)
                else -> getString(R.string.set_models_npu, tier)
            }
            val summary = getString(
                R.string.set_models_summary,
                presentCount,
                rows.size,
                "%.1f MB".format(totalBytes / 1048576.0),
            )
            return ModelSection(
                title = title,
                summary = summary,
                rows = rows,
                active = active,
                note = note,
            )
        }

        val out = mutableListOf(sectionFor(guidanceTier, active = true, note = null))
        ModelPaths.variantsOnDisk(this)
            .filter { it != guidanceTier }
            .forEach { otherTier ->
                out += sectionFor(
                    tier = otherTier,
                    active = false,
                    note = getString(R.string.set_models_inactive_note),
                )
            }
        return out
    }

    private fun probeDeviceUi(): DeviceUi {
        val raw = NativePipe.probeDeviceInfo(libDir(), modelDir())
        val kv = raw.split(";").mapNotNull { part ->
            val i = part.indexOf('=')
            if (i <= 0) null else part.substring(0, i) to part.substring(i + 1)
        }.toMap()
        return DeviceUi(
            ok = kv["ok"] == "1",
            arch = kv["arch"]?.toIntOrNull() ?: 0,
            vtcmMb = kv["vtcm"]?.toIntOrNull() ?: 0,
            soc = kv["soc"]?.toIntOrNull() ?: 0,
            tier = kv["tier"] ?: ModelPaths.MLKIT_TIER,
            fp16 = NativePipe.probeFp16(libDir(), modelDir(), ""),
            backend = kv["backend"] ?: ModelPaths.MLKIT_TIER,
            gpu = kv["gpu"] == "1",
        )
    }

    @Composable
    private fun App(
        darkTheme: Boolean?,
        onSetTheme: (Boolean) -> Unit,
    ) {
        val ctx = this@MainActivity
        val lifecycleOwner = this@MainActivity
        val scope = rememberCoroutineScope()

        var screen by rememberSaveable { mutableStateOf(Screen.Swap) }
        BackHandler(enabled = screen != Screen.Swap) {
            screen = Screen.Swap
        }
        var modelsVersion by remember { mutableIntStateOf(0) }
        var guidanceTier by remember { mutableStateOf(ModelPaths.guidanceTier(ctx)) }
        val device = remember(modelsVersion) { probeDeviceUi() }
        val modelSections = remember(guidanceTier, modelsVersion) { buildModelSections(guidanceTier) }
        val extraModelFiles = remember(guidanceTier, modelsVersion) {
            ModelPaths.extraUploadedFiles(ctx, guidanceTier)
        }

        // Source slots shared across Swap and Live
        val sourceSlots = remember { mutableStateListOf<PreviewEngine.SourceSlot>() }
        val sourceThumbs = remember { mutableStateListOf<Bitmap>() }
        val sourceTags = remember { mutableStateListOf<Long>() }
        var activeSource by rememberSaveable { mutableIntStateOf(0) }
        val sourceThumb: Bitmap? = sourceThumbs.getOrNull(activeSource)

        // Saved face library
        val facesDir = remember { File(ctx.filesDir, "saved_faces").apply { mkdirs() } }
        val savedFaces = remember { mutableStateListOf<SavedFace>().apply { addAll(loadSavedFaces(facesDir)) } }
        var facesDialogOpen by remember { mutableStateOf(false) }

        // Target media state
        var targetFile by remember { mutableStateOf<File?>(null) }
        var imageTarget by remember { mutableStateOf(false) }
        var targetBitmap by remember { mutableStateOf<Bitmap?>(null) }
        var targetDurationMs by remember { mutableLongStateOf(0L) }
        var targetTrimStartMs by remember { mutableFloatStateOf(0f) }
        var targetTrimEndMs by remember { mutableFloatStateOf(0f) }
        var targetAspect by remember { mutableFloatStateOf(16f / 9f) }
        var targetInputFps by remember { mutableIntStateOf(30) }
        var targetW by remember { mutableIntStateOf(0) }
        var targetH by remember { mutableIntStateOf(0) }
        var targetFmt by remember { mutableStateOf("") }

        // Driver video & voice audio state
        var driverFile by remember { mutableStateOf<File?>(null) }
        var driverName by remember { mutableStateOf<String?>(null) }
        var voiceFile by remember { mutableStateOf<File?>(null) }
        var voiceName by remember { mutableStateOf<String?>(null) }
        var voiceDurationMs by remember { mutableLongStateOf(0L) }
        var voiceTrimStartMs by remember { mutableFloatStateOf(0f) }
        var voiceTrimEndMs by remember { mutableFloatStateOf(0f) }
        var voicePosMs by remember { mutableFloatStateOf(0f) }
        var voicePlaying by remember { mutableStateOf(false) }
        var voicePlayer by remember { mutableStateOf<MediaPlayer?>(null) }
        var recordingVoice by remember { mutableStateOf(false) }
        var voiceRecorder by remember { mutableStateOf<MediaRecorder?>(null) }
        var voiceRecordFile by remember { mutableStateOf<File?>(null) }

        // Options & UI state
        var opts by remember { mutableStateOf(SwapOptions.load(ctx)) }
        var openCard by rememberSaveable { mutableStateOf("") }
        var previewUi by remember { mutableStateOf(PreviewUi()) }
        var runUi by remember { mutableStateOf(RunUi()) }
        var status by remember { mutableStateOf("") }
        var statusIsError by remember { mutableStateOf(false) }
        var runLog by remember { mutableStateOf("") }

        // Per-person assignment (Swap)
        var assignMode by remember { mutableStateOf(false) }
        val personThumbs = remember { mutableStateListOf<Bitmap>() }
        val personEmbeddings = remember { mutableStateListOf<FloatArray>() }
        val personAssignments = remember { mutableStateOf<Map<Int, Int>>(emptyMap()) }
        var selectedPerson by remember { mutableIntStateOf(-1) }
        var keepOriginalBrush by remember { mutableStateOf(false) }

        // Lip-sync face picker
        var lipPickMode by remember { mutableStateOf(false) }
        var lipPickVersion by remember { mutableIntStateOf(0) }

        // Batch queue & output state
        val batchItems = remember { mutableStateListOf<BatchItem>() }
        var outputFile by remember { mutableStateOf<File?>(null) }
        var outputPartial by remember { mutableStateOf(false) }
        var outputAutoSaved by remember { mutableStateOf(false) }
        var savedToGallery by remember { mutableStateOf(false) }
        var savedPath by remember { mutableStateOf<String?>(null) }
        val cancelledFlag = remember { java.util.concurrent.atomic.AtomicBoolean(false) }
        var activeRunJob by remember { mutableStateOf<Job?>(null) }
        var previewJob by remember { mutableStateOf<Job?>(null) }
        var trimUpdateNonce by remember { mutableIntStateOf(0) }

        // Live camera state
        var liveRunning by remember { mutableStateOf(false) }
        var liveFrame by remember { mutableStateOf<Bitmap?>(null) }
        var liveFps by remember { mutableStateOf(0.0) }
        var liveFaces by remember { mutableIntStateOf(0) }
        var liveUseMySettings by rememberSaveable { mutableStateOf(true) }
        var liveNote by remember { mutableStateOf<String?>(null) }
        var liveFrontCamera by rememberSaveable { mutableStateOf(true) }
        var liveMirror by rememberSaveable { mutableStateOf(true) }
        var liveRecording by remember { mutableStateOf(false) }
        var liveMicrophone by rememberSaveable { mutableStateOf(false) }
        var liveFinalizing by remember { mutableStateOf(false) }
        var liveLargestOnly by rememberSaveable { mutableStateOf(false) }
        var liveSwapEnabled by rememberSaveable { mutableStateOf(true) }
        var liveAssignMode by remember { mutableStateOf(false) }
        var liveFullscreen by remember { mutableStateOf(false) }
        val livePersonThumbs = remember { mutableStateListOf<Bitmap>() }
        var liveSelectedPerson by remember { mutableIntStateOf(-1) }
        var liveKeepOriginalBrush by remember { mutableStateOf(false) }
        var liveAssignBox by remember { mutableStateOf<FloatArray?>(null) }
        var liveAssignNonce by remember { mutableIntStateOf(0) }
        var liveAssignCount by remember { mutableIntStateOf(0) }
        var liveSelectionBox by remember { mutableStateOf<FloatArray?>(null) }
        var activeLiveRecorder by remember { mutableStateOf<LiveRecorder?>(null) }
        var activeLiveMic by remember { mutableStateOf<LiveMicrophone?>(null) }
        var activeLiveRecFile by remember { mutableStateOf<File?>(null) }

        // Live player overlay state
        var playerOpen by remember { mutableStateOf(false) }
        var playerFrame by remember { mutableStateOf<Bitmap?>(null) }
        var playerPosMs by remember { mutableIntStateOf(0) }
        var playerDurationMs by remember { mutableIntStateOf(0) }
        var playerPlaying by remember { mutableStateOf(false) }
        var playerFps by remember { mutableStateOf(0.0) }
        var playerFaces by remember { mutableIntStateOf(0) }
        var playerDropped by remember { mutableIntStateOf(0) }
        var playerNote by remember { mutableStateOf<String?>(null) }
        var playerSeeking by remember { mutableStateOf(false) }

        // Pending model upload slot & capture URI
        var pendingUploadSlotName by remember { mutableStateOf<String?>(null) }
        var pendingCaptureUri by remember { mutableStateOf<Uri?>(null) }
        var pendingVideoUri by remember { mutableStateOf<Uri?>(null) }
        var pendingCaptureForSource by remember { mutableStateOf(false) }
        var pendingActionAfterCam by remember { mutableStateOf<(() -> Unit)?>(null) }
        var pendingActionAfterMic by remember { mutableStateOf<(() -> Unit)?>(null) }

        fun appendLog(line: String) {
            runOnUiThread {
                runLog = (runLog + line + "\n").takeLast(6000)
            }
        }

        fun setStatusMsg(msg: String, isError: Boolean = false) {
            runOnUiThread {
                status = msg
                statusIsError = isError
            }
        }

        fun shareBugReport() {
            val installed = ModelPaths.dir(ctx).listFiles()
                ?.filter { it.isFile && it.length() > 0L }
                ?.map { "${it.name} (${it.length()} B)" }
                .orEmpty()
            val text = BugReport.compose(
                context = ctx,
                log = runLog,
                device = "${device.backend} / ${device.tier}",
                models = installed,
                status = status,
            )
            BugReport.share(ctx, text)?.let { err ->
                setStatusMsg(getString(R.string.status_share_failed, err), isError = true)
            }
        }

        fun currentSwapEffectiveOpts(): SwapOptions {
            val base = opts
            return if (screen == Screen.Live && !liveUseMySettings) {
                base.copy(
                    faceEnhance = false,
                    pixelBoost = 1,
                    lipSync = false,
                    faceEdit = false,
                    faceAnimate = false,
                    trackPeriod = 4,
                    largestOnly = liveLargestOnly,
                    swapEnabled = liveSwapEnabled,
                )
            } else if (screen == Screen.Live) {
                base.copy(
                    largestOnly = liveLargestOnly,
                    swapEnabled = liveSwapEnabled,
                )
            } else {
                base
            }
        }

        fun refreshAssignPeopleFromFrame(frame: Bitmap?) {
            personThumbs.clear()
            personEmbeddings.clear()
            if (frame == null) return
            scope.launch(Dispatchers.Default) {
                val soft = frame.asArgb8888() ?: return@launch
                try {
                    val w = soft.width
                    val h = soft.height
                    val px = IntArray(w * h)
                    soft.getPixels(px, 0, w, 0, 0, w, h)
                    val bgr = NativePipe.argbToBgr(px, w, h)
                    val boxes = NativePipe.detectFaces(bgr, w, h)
                    val thumbs = mutableListOf<Bitmap>()
                    val embs = mutableListOf<FloatArray>()
                    val n = boxes.size / 5
                    for (i in 0 until n) {
                        val o = i * 5
                        val boxList = listOf(boxes[o], boxes[o + 1], boxes[o + 2], boxes[o + 3])
                        val thumb = MediaHelpers.cropPersonThumb(soft, boxList) ?: continue
                        val cx = (boxes[o] + boxes[o + 2]) * 0.5f
                        val cy = (boxes[o + 1] + boxes[o + 3]) * 0.5f
                        val emb = NativePipe.assignFaceAt(bgr, w, h, cx, cy, activeSource, false)
                        thumbs += thumb
                        embs += emb
                    }
                    withContext(Dispatchers.Main) {
                        personThumbs.clear()
                        personThumbs.addAll(thumbs)
                        personEmbeddings.clear()
                        personEmbeddings.addAll(embs)
                        if (!assignMode) {
                            NativePipe.clearFaceSourceAssignments()
                        }
                    }
                } finally {
                    if (soft !== frame) soft.recycle()
                }
            }
        }

        fun schedulePreview(seekImmediate: Boolean = false) {
            if (liveRunning || playerOpen || runUi.busy) return
            previewJob?.cancel()
            previewJob = scope.launch {
                val tMs = targetTrimStartMs
                val orig: Bitmap? = if (imageTarget) {
                    targetBitmap
                } else if (targetFile != null) {
                    previewUi = previewUi.copy(busy = true)
                    preview.frameAt(tMs)
                } else {
                    null
                }
                if (orig == null) {
                    previewUi = PreviewUi()
                    return@launch
                }
                val timeLabel = if (imageTarget) "" else MediaHelpers.fmtMs(tMs)
                previewUi = previewUi.copy(
                    original = orig,
                    timeLabel = timeLabel,
                    busy = true,
                    note = null,
                    detectionNotice = null,
                )
                if (!seekImmediate) {
                    delay(previewIntervalMs())
                }
                if (!PipeGuard.acquire("preview", waitMs = 150L)) {
                    previewUi = previewUi.copy(
                        busy = false,
                        note = getString(R.string.status_pipe_busy, holderLabel(PipeGuard.holder)),
                    )
                    return@launch
                }
                try {
                    val effective = currentSwapEffectiveOpts()
                    val err = preview.ensureReady(
                        libDir = libDir(),
                        modelDir = modelDir(),
                        opts = effective,
                        slots = sourceSlots.toList(),
                        activeSource = activeSource,
                        assignEnabled = assignMode,
                    )
                    if (err != null) {
                        previewUi = previewUi.copy(
                            swapped = null,
                            warm = false,
                            busy = false,
                            note = err,
                            detectionNotice = NativePipe.lastDetectionNotice().takeIf { it.isNotBlank() },
                        )
                        return@launch
                    }
                    if (effective.lipSync && voiceFile != null) {
                        preview.applyVoice(
                            voicePath = voiceFile?.absolutePath,
                            trimStartUs = (voiceTrimStartMs * 1000f).toLong(),
                            trimEndUs = if (voiceTrimEndMs > voiceTrimStartMs) (voiceTrimEndMs * 1000f).toLong() else Long.MAX_VALUE,
                            fps = targetInputFps.coerceAtLeast(1).toDouble(),
                        )
                    }
                    val res = preview.swap(orig, tMs, voiceFile?.absolutePath)
                    val boxes = withContext(Dispatchers.Default) {
                        val soft = orig.asArgb8888()
                        if (soft != null) {
                            try {
                                val px = IntArray(soft.width * soft.height)
                                soft.getPixels(px, 0, soft.width, 0, 0, soft.width, soft.height)
                                NativePipe.detectFaces(NativePipe.argbToBgr(px, soft.width, soft.height), soft.width, soft.height)
                            } finally {
                                if (soft !== orig) soft.recycle()
                            }
                        } else FloatArray(0)
                    }
                    val notice = NativePipe.lastDetectionNotice().takeIf { it.isNotBlank() } ?: res.detectionNotice
                    previewUi = previewUi.copy(
                        swapped = res.bitmap,
                        warm = true,
                        busy = false,
                        detectionNotice = notice,
                        faceBoxes = if (boxes.isNotEmpty()) boxes else null,
                        note = res.error ?: if (res.faces == 0 && res.bitmap == null) getString(R.string.status_no_face) else null,
                    )
                    if (assignMode && personThumbs.isEmpty()) {
                        refreshAssignPeopleFromFrame(orig)
                    }
                } catch (t: Throwable) {
                    previewUi = previewUi.copy(
                        swapped = null,
                        busy = false,
                        note = t.message ?: "Preview failed",
                    )
                } finally {
                    PipeGuard.release()
                }
            }
        }

        fun loadSourceUri(uri: Uri, append: Boolean = false) {
            scope.launch {
                setStatusMsg(getString(R.string.status_reading_source))
                val loaded = withContext(Dispatchers.IO) {
                    val bmp = MediaHelpers.decodeOriented(ctx.contentResolver, uri) ?: return@withContext null
                    val soft = bmp.asArgb8888() ?: run {
                        bmp.recycle()
                        return@withContext null
                    }
                    try {
                        val w = soft.width
                        val h = soft.height
                        val px = IntArray(w * h)
                        soft.getPixels(px, 0, w, 0, 0, w, h)
                        val bgr = NativePipe.argbToBgr(px, w, h)
                        val tag = System.nanoTime()
                        val thumb = Bitmap.createScaledBitmap(soft, 160, 160, true)
                        PreviewEngine.SourceSlot(tag, bgr, w, h) to thumb
                    } finally {
                        if (soft !== bmp) soft.recycle()
                        bmp.recycle()
                    }
                }
                if (loaded == null) {
                    setStatusMsg(getString(R.string.status_cannot_read_source), isError = true)
                    return@launch
                }
                val (slot, thumb) = loaded
                if (!append) {
                    sourceSlots.clear()
                    sourceThumbs.clear()
                    sourceTags.clear()
                }
                sourceSlots += slot
                sourceThumbs += thumb
                sourceTags += (slot.tag as Long)
                activeSource = sourceSlots.lastIndex
                setStatusMsg("")
                if (screen == Screen.Swap) schedulePreview(seekImmediate = true)
            }
        }

        fun loadSingleTarget(uri: Uri) {
            scope.launch {
                val isImg = withContext(Dispatchers.IO) { MediaHelpers.isImageUri(ctx.contentResolver, uri) }
                if (isImg) {
                    val loaded = withContext(Dispatchers.IO) {
                        val bmp = MediaHelpers.decodeOriented(ctx.contentResolver, uri, MediaHelpers.MAX_TARGET_EDGE)
                            ?: return@withContext null
                        val soft = bmp.asArgb8888() ?: return@withContext null
                        val cacheFile = File(ctx.cacheDir, "target_${System.currentTimeMillis()}.png")
                        cacheFile.outputStream().use { soft.compress(Bitmap.CompressFormat.PNG, 95, it) }
                        Pair(soft, cacheFile)
                    }
                    if (loaded == null) {
                        setStatusMsg(getString(R.string.status_cannot_read_image), isError = true)
                        return@launch
                    }
                    val (bmp, file) = loaded
                    preview.closeTarget()
                    targetFile = file
                    imageTarget = true
                    targetBitmap = bmp
                    targetDurationMs = 0L
                    targetTrimStartMs = 0f
                    targetTrimEndMs = 0f
                    targetW = bmp.width
                    targetH = bmp.height
                    targetAspect = bmp.width.toFloat() / bmp.height.coerceAtLeast(1)
                    targetInputFps = 25
                    targetFmt = "png"
                    batchItems.clear()
                    outputFile = null
                    savedToGallery = false
                    savedPath = null
                    personThumbs.clear()
                    personAssignments.value = emptyMap()
                    assignMode = false
                    lipPickMode = false
                    NativePipe.clearLipReferenceFace()
                    setStatusMsg(getString(R.string.status_target_ready_image, bmp.width, bmp.height))
                    schedulePreview(seekImmediate = true)
                } else {
                    val staged = withContext(Dispatchers.IO) {
                        val f = MediaHelpers.copyToCache(ctx.contentResolver, ctx.cacheDir, uri, "target_${System.currentTimeMillis()}.mp4")
                            ?: return@withContext null
                        val mmr = MediaMetadataRetriever()
                        try {
                            mmr.setDataSource(f.absolutePath)
                            val dur = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
                            val w = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
                            val h = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
                            val rot = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
                            val rateStr = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                            val fps = rateStr?.toFloatOrNull()?.roundToInt()?.coerceIn(1, 120) ?: 30
                            val uw = if (rot == 90 || rot == 270) h else w
                            val uh = if (rot == 90 || rot == 270) w else h
                            listOf(f, dur, uw, uh, fps)
                        } catch (_: Throwable) {
                            null
                        } finally {
                            runCatching { mmr.release() }
                        }
                    }
                    if (staged == null) {
                        setStatusMsg(getString(R.string.status_cannot_read_video, "unsupported"), isError = true)
                        return@launch
                    }
                    val f = staged[0] as File
                    val dur = staged[1] as Long
                    val uw = staged[2] as Int
                    val uh = staged[3] as Int
                    val fps = staged[4] as Int
                    targetFile = f
                    imageTarget = false
                    targetBitmap = null
                    targetDurationMs = dur
                    targetTrimStartMs = 0f
                    targetTrimEndMs = dur.toFloat()
                    targetW = uw
                    targetH = uh
                    targetAspect = if (uh > 0) uw.toFloat() / uh else 16f / 9f
                    targetInputFps = fps
                    targetFmt = "mp4"
                    preview.openTarget(f.absolutePath, fps)
                    outputFile = null
                    savedToGallery = false
                    savedPath = null
                    personThumbs.clear()
                    personAssignments.value = emptyMap()
                    assignMode = false
                    lipPickMode = false
                    NativePipe.clearLipReferenceFace()
                    setStatusMsg(getString(R.string.status_target_ready_video, uw, uh, MediaHelpers.fmtMs(dur.toFloat())))
                    schedulePreview(seekImmediate = true)
                }
            }
        }

        fun enqueueVideos(uris: List<Uri>) {
            scope.launch {
                val added = withContext(Dispatchers.IO) {
                    val existing = batchItems.map { it.uri }.toSet()
                    val list = mutableListOf<BatchItem>()
                    var skippedPhotos = 0
                    for (u in uris) {
                        if (u in existing) continue
                        if (MediaHelpers.isImageUri(ctx.contentResolver, u)) {
                            skippedPhotos++
                            continue
                        }
                        val name = MediaHelpers.displayName(ctx.contentResolver, u)
                            ?: getString(R.string.batch_unnamed_clip)
                        val thumb = MediaHelpers.batchThumb(ctx, u)
                        list += BatchItem(uri = u, name = name, thumb = thumb)
                    }
                    list to skippedPhotos
                }
                val (items, skipped) = added
                if (items.isEmpty() && skipped > 0) {
                    setStatusMsg(getString(R.string.status_batch_images_only))
                } else if (items.isEmpty()) {
                    setStatusMsg(getString(R.string.status_batch_already_queued))
                } else {
                    if (batchItems.isEmpty() && targetFile == null) {
                        loadSingleTarget(items.first().uri)
                    }
                    batchItems.addAll(items)
                    if (skipped > 0) {
                        setStatusMsg(getString(R.string.status_batch_queued_some, items.size, skipped))
                    } else {
                        setStatusMsg(getString(R.string.status_batch_queued, batchItems.size))
                    }
                }
            }
        }

        fun loadDriverUri(uri: Uri) {
            scope.launch {
                val res = withContext(Dispatchers.IO) {
                    val name = MediaHelpers.displayName(ctx.contentResolver, uri)
                        ?: getString(R.string.swap_driver_picked)
                    val f = MediaHelpers.copyToCache(ctx.contentResolver, ctx.cacheDir, uri, "driver_${System.currentTimeMillis()}.mp4")
                        ?: return@withContext null
                    val mmr = MediaMetadataRetriever()
                    val hasVideo = try {
                        mmr.setDataSource(f.absolutePath)
                        mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO) == "yes"
                    } catch (_: Throwable) {
                        false
                    } finally {
                        runCatching { mmr.release() }
                    }
                    Triple(f, name, hasVideo)
                }
                if (res == null) {
                    setStatusMsg(getString(R.string.status_cannot_read_driver, "unreadable"), isError = true)
                    return@launch
                }
                val (f, name, hasVideo) = res
                if (!hasVideo) {
                    f.delete()
                    setStatusMsg(getString(R.string.status_driver_no_video), isError = true)
                    return@launch
                }
                driverFile = f
                driverName = name
                setStatusMsg(getString(R.string.status_driver_ready))
            }
        }

        fun loadVoiceUri(uri: Uri) {
            scope.launch {
                val res = withContext(Dispatchers.IO) {
                    val name = MediaHelpers.displayName(ctx.contentResolver, uri)
                        ?: getString(R.string.swap_voice_picked)
                    val f = MediaHelpers.copyToCache(ctx.contentResolver, ctx.cacheDir, uri, "voice_${System.currentTimeMillis()}.m4a")
                        ?: return@withContext null
                    val mmr = MediaMetadataRetriever()
                    val info = try {
                        mmr.setDataSource(f.absolutePath)
                        val hasAudio = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO) == "yes"
                        val dur = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
                        hasAudio to dur
                    } catch (_: Throwable) {
                        false to 0L
                    } finally {
                        runCatching { mmr.release() }
                    }
                    Triple(f, name, info)
                }
                if (res == null) {
                    setStatusMsg(getString(R.string.status_cannot_read_audio, "unreadable"), isError = true)
                    return@launch
                }
                val (f, name, info) = res
                val (hasAudio, dur) = info
                if (!hasAudio || dur <= 0L) {
                    f.delete()
                    setStatusMsg(getString(R.string.status_voice_no_audio), isError = true)
                    return@launch
                }
                runCatching { voicePlayer?.stop(); voicePlayer?.release() }
                voicePlayer = null
                voicePlaying = false
                voiceFile = f
                voiceName = name
                voiceDurationMs = dur
                voiceTrimStartMs = 0f
                voiceTrimEndMs = dur.toFloat()
                voicePosMs = 0f
                setStatusMsg(getString(R.string.status_voice_ready, MediaHelpers.fmtMs(dur.toFloat())))
                schedulePreview(seekImmediate = false)
            }
        }

        // Launchers (all Play-compliant: Photo Picker + OpenDocument / OpenMultipleDocuments)
        val pickSourceLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.PickVisualMedia()
        ) { uri ->
            if (uri != null) {
                loadSourceUri(uri, append = sourceSlots.isNotEmpty())
            }
        }

        val pickTargetLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.PickMultipleVisualMedia()
        ) { uris ->
            if (uris.isEmpty()) return@rememberLauncherForActivityResult
            if (uris.size == 1) {
                loadSingleTarget(uris.first())
            } else {
                enqueueVideos(uris)
            }
        }

        val pickMoreTargetsLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.PickMultipleVisualMedia()
        ) { uris ->
            if (uris.isNotEmpty()) enqueueVideos(uris)
        }

        val pickDriverLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.PickVisualMedia()
        ) { uri ->
            if (uri != null) loadDriverUri(uri)
        }

        val pickVoiceLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.OpenDocument()
        ) { uri ->
            if (uri != null) loadVoiceUri(uri)
        }

        val capturePhotoLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.TakePicture()
        ) { ok ->
            val u = pendingCaptureUri
            pendingCaptureUri = null
            if (ok && u != null) {
                if (pendingCaptureForSource) loadSourceUri(u, append = sourceSlots.isNotEmpty())
                else loadSingleTarget(u)
            }
        }

        val captureVideoLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.CaptureVideo()
        ) { ok ->
            val u = pendingVideoUri
            pendingVideoUri = null
            if (ok && u != null) loadSingleTarget(u)
        }

        val cameraPermLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { granted ->
            val act = pendingActionAfterCam
            pendingActionAfterCam = null
            if (granted) act?.invoke()
            else setStatusMsg(getString(R.string.status_camera_denied), isError = true)
        }

        val micPermLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { granted ->
            val act = pendingActionAfterMic
            pendingActionAfterMic = null
            if (granted) act?.invoke()
            else setStatusMsg(getString(R.string.status_mic_denied), isError = true)
        }

        // SAF Single-slot & Bulk `.bin`/`.ncnn.*` Upload Launchers (zero hash/size checks)
        val uploadSingleLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.OpenDocument()
        ) { uri ->
            val slotName = pendingUploadSlotName
            pendingUploadSlotName = null
            if (uri != null) {
                scope.launch {
                    val res = withContext(Dispatchers.IO) {
                        ModelDownload.importModelFile(ctx, uri, slotName)
                    }
                    modelsVersion++
                    NativePipe.invalidateModelCache()
                    preview.invalidate()
                    res.onSuccess { savedName ->
                        Toast.makeText(
                            ctx,
                            getString(R.string.toast_upload_done, savedName),
                            Toast.LENGTH_SHORT,
                        ).show()
                    }.onFailure { err ->
                        Toast.makeText(
                            ctx,
                            getString(R.string.toast_upload_failed, err.message ?: "error"),
                            Toast.LENGTH_LONG,
                        ).show()
                    }
                }
            }
        }

        val uploadBulkLauncher = rememberLauncherForActivityResult(
            ActivityResultContracts.OpenMultipleDocuments()
        ) { uris ->
            if (uris.isNotEmpty()) {
                scope.launch {
                    val res = withContext(Dispatchers.IO) {
                        ModelDownload.importModelFiles(ctx, uris)
                    }
                    modelsVersion++
                    NativePipe.invalidateModelCache()
                    preview.invalidate()
                    if (res.imported.isNotEmpty()) {
                        Toast.makeText(
                            ctx,
                            getString(R.string.toast_upload_bulk_done, res.imported.size),
                            Toast.LENGTH_SHORT,
                        ).show()
                    }
                    if (res.failed.isNotEmpty()) {
                        Toast.makeText(
                            ctx,
                            getString(R.string.toast_upload_failed, res.failed.first()),
                            Toast.LENGTH_LONG,
                        ).show()
                    }
                }
            }
        }

        fun ensureCameraPermission(then: () -> Unit) {
            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                then()
            } else {
                pendingActionAfterCam = then
                cameraPermLauncher.launch(Manifest.permission.CAMERA)
            }
        }

        fun ensureMicPermission(then: () -> Unit) {
            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                then()
            } else {
                pendingActionAfterMic = then
                micPermLauncher.launch(Manifest.permission.RECORD_AUDIO)
            }
        }

        // Voice playback ticker
        LaunchedEffect(voicePlaying, voicePlayer) {
            while (voicePlaying && voicePlayer != null) {
                val mp = voicePlayer ?: break
                val pos = runCatching { mp.currentPosition.toFloat() }.getOrDefault(voicePosMs)
                voicePosMs = pos
                if (voiceTrimEndMs > voiceTrimStartMs && pos >= voiceTrimEndMs) {
                    runCatching { mp.pause() }
                    voicePlaying = false
                    break
                }
                delay(50)
            }
        }

        // React to trim scrubbing
        LaunchedEffect(trimUpdateNonce) {
            if (trimUpdateNonce > 0 && targetFile != null && !imageTarget) {
                schedulePreview(seekImmediate = false)
            }
        }

        fun toggleVoiceRecording() {
            if (recordingVoice) {
                val rec = voiceRecorder
                voiceRecorder = null
                recordingVoice = false
                runCatching {
                    rec?.stop()
                    rec?.release()
                }.onFailure {
                    setStatusMsg(getString(R.string.status_record_too_short), isError = true)
                    return
                }
                val f = voiceRecordFile
                if (f != null && f.canRead() && f.length() > 0) {
                    loadVoiceUri(Uri.fromFile(f))
                }
            } else {
                ensureMicPermission {
                    runCatching {
                        val out = File(ctx.cacheDir, "voice_rec_${System.currentTimeMillis()}.m4a")
                        val rec = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                            MediaRecorder(ctx)
                        } else {
                            @Suppress("DEPRECATION")
                            MediaRecorder()
                        }
                        rec.setAudioSource(MediaRecorder.AudioSource.MIC)
                        rec.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                        rec.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
                        rec.setAudioSamplingRate(44100)
                        rec.setAudioEncodingBitRate(128_000)
                        rec.setOutputFile(out.absolutePath)
                        rec.prepare()
                        rec.start()
                        voiceRecordFile = out
                        voiceRecorder = rec
                        recordingVoice = true
                        setStatusMsg(getString(R.string.status_recording))
                    }.onFailure {
                        setStatusMsg(getString(R.string.status_record_failed), isError = true)
                    }
                }
            }
        }

        fun runSwapOrBatch() {
            if (runUi.busy || runUi.preparing) return
            val effective = currentSwapEffectiveOpts()
            if (effective.swapsFace && sourceSlots.isEmpty()) {
                setStatusMsg(getString(R.string.swap_pick_a_source), isError = true)
                return
            }

            if (batchItems.size > 1) {
                activeRunJob = scope.launch {
                    cancelledFlag.set(false)
                    BatchStatus.begin(batchItems.size)
                    BatchService.start(ctx)
                    runUi = RunUi(busy = true, preparing = true)
                    val outDir = File(ctx.filesDir, "outputs").apply { mkdirs() }
                    var doneCount = 0
                    var failCount = 0
                    try {
                        for (idx in batchItems.indices) {
                            if (cancelledFlag.get() || BatchStatus.cancelled) {
                                batchItems[idx] = batchItems[idx].copy(state = BatchState.Skipped)
                                continue
                            }
                            val item = batchItems[idx]
                            BatchStatus.item(idx + 1, item.name)
                            batchItems[idx] = item.copy(state = BatchState.Running)
                            setStatusMsg(getString(R.string.status_batch_item, idx + 1, batchItems.size, item.name))

                            val staged = withContext(Dispatchers.IO) {
                                MediaHelpers.copyToCache(ctx.contentResolver, ctx.cacheDir, item.uri, "batch_in_$idx.mp4")
                            }
                            if (staged == null) {
                                batchItems[idx] = batchItems[idx].copy(state = BatchState.Failed, detail = "unreadable")
                                failCount++
                                continue
                            }

                            if (!PipeGuard.acquire("swap", waitMs = 1500L)) {
                                batchItems[idx] = batchItems[idx].copy(
                                    state = BatchState.Failed,
                                    detail = getString(R.string.status_pipe_busy, holderLabel(PipeGuard.holder)),
                                )
                                failCount++
                                continue
                            }
                            val outFile = File(outDir, "batch_${System.currentTimeMillis()}_$idx.mp4")
                            var ok = false
                            var detailMsg: String? = null
                            try {
                                withContext(Dispatchers.Default) {
                                    try {
                                        val err = preview.ensureReady(
                                            libDir = libDir(),
                                            modelDir = modelDir(),
                                            opts = effective,
                                            slots = sourceSlots.toList(),
                                            activeSource = activeSource,
                                            assignEnabled = assignMode,
                                        )
                                        if (err != null) {
                                            detailMsg = err
                                        } else {
                                            val detNotice = NativePipe.lastDetectionNotice()
                                            if (detNotice.isNotBlank()) {
                                                appendLog(getString(R.string.swap_detection_notice, detNotice))
                                            }
                                            val swapper = VideoSwapper(
                                                outputFps = if (idx == 0) effective.outputFps else 0,
                                                outputMaxShortEdge = effective.outputMaxShortEdge,
                                                trimStartUs = if (idx == 0) (targetTrimStartMs * 1000f).toLong() else 0L,
                                                trimEndUs = if (idx == 0 && targetTrimEndMs > targetTrimStartMs) (targetTrimEndMs * 1000f).toLong() else Long.MAX_VALUE,
                                                onProgress = { d, t ->
                                                    val p = if (t > 0) d.toFloat() / t else 0f
                                                    runOnUiThread {
                                                        runUi = runUi.copy(preparing = false, progress = p, framesDone = d, framesTotal = t)
                                                    }
                                                },
                                                onLog = { appendLog(it) },
                                                isCancelled = { cancelledFlag.get() || BatchStatus.cancelled },
                                                trackPeriod = effective.trackPeriod,
                                                lipSync = effective.lipSync,
                                                voicePath = voiceFile?.absolutePath,
                                            )
                                            val res = swapper.swap(staged.absolutePath, outFile.absolutePath)
                                            ok = res.isSuccess
                                            detailMsg = res.exceptionOrNull()?.message
                                        }
                                    } catch (t: Throwable) {
                                        ok = false
                                        detailMsg = t.message ?: t.javaClass.simpleName
                                        appendLog("Batch swap error: $detailMsg")
                                    }
                                }
                            } finally {
                                PipeGuard.release()
                            }

                            if (ok && outFile.exists() && outFile.length() > 0) {
                                val savedUri = if (opts.batchAutoSave) {
                                    withContext(Dispatchers.IO) {
                                        GallerySaver.save(ctx, outFile, "ff_batch_${idx + 1}.mp4").getOrNull()
                                    }
                                } else null
                                batchItems[idx] = batchItems[idx].copy(
                                    state = BatchState.Done,
                                    output = outFile,
                                    savedUri = savedUri,
                                )
                                outputFile = outFile
                                outputAutoSaved = savedUri != null
                                doneCount++
                            } else {
                                batchItems[idx] = batchItems[idx].copy(
                                    state = BatchState.Failed,
                                    detail = detailMsg ?: "failed",
                                )
                                failCount++
                            }
                        }
                        setStatusMsg(getString(R.string.status_batch_done, doneCount, failCount), isError = failCount > 0 && doneCount == 0)
                    } finally {
                        BatchStatus.end()
                        BatchService.stop(ctx)
                        runUi = RunUi()
                    }
                }
                return
            }

            val inFile = targetFile ?: return
            activeRunJob = scope.launch {
                cancelledFlag.set(false)
                runUi = RunUi(busy = true, preparing = true)
                outputPartial = false
                savedToGallery = false
                savedPath = null
                setStatusMsg(getString(R.string.status_swapping))
                val startedMs = SystemClock.elapsedRealtime()
                val outDir = File(ctx.filesDir, "outputs").apply { mkdirs() }
                val outExt = if (imageTarget && driverFile == null && !(effective.lipSync && voiceFile != null)) "png" else "mp4"
                val dest = File(outDir, "swap_${System.currentTimeMillis()}.$outExt")

                if (!PipeGuard.acquire("swap", waitMs = 1500L)) {
                    runUi = RunUi()
                    setStatusMsg(getString(R.string.status_pipe_busy, holderLabel(PipeGuard.holder)), isError = true)
                    return@launch
                }

                try {
                    val result: Result<String> = withContext(Dispatchers.Default) {
                        try {
                            val err = preview.ensureReady(
                                libDir = libDir(),
                                modelDir = modelDir(),
                                opts = effective,
                                slots = sourceSlots.toList(),
                                activeSource = activeSource,
                                assignEnabled = assignMode,
                            )
                            if (err != null) return@withContext Result.failure<String>(IllegalStateException(err))

                            val srcNotice = NativePipe.lastDetectionNotice()
                            if (srcNotice.isNotBlank()) {
                                appendLog(getString(R.string.swap_detection_notice, srcNotice))
                            }

                            val makePortraitVideo = imageTarget && (driverFile != null || (effective.lipSync && voiceFile != null))
                            if (makePortraitVideo) {
                                val bmp = targetBitmap ?: error("Missing target bitmap")
                                val soft = bmp.asArgb8888() ?: error("Bitmap error")
                                val (bgr, w, h) = try {
                                    val w0 = soft.width
                                    val h0 = soft.height
                                    val px = IntArray(w0 * h0)
                                    soft.getPixels(px, 0, w0, 0, 0, w0, h0)
                                    Triple(NativePipe.argbToBgr(px, w0, h0), w0, h0)
                                } finally {
                                    if (soft !== bmp) soft.recycle()
                                }
                                if (!NativePipe.setPortrait(bgr, w, h)) {
                                    return@withContext Result.failure(IllegalStateException("Portrait setup failed"))
                                }
                                PortraitVideo(
                                    fps = effective.outputFps.takeIf { it > 0 } ?: 25,
                                    lipSync = effective.lipSync,
                                    voicePath = voiceFile?.absolutePath,
                                    voiceTrimStartUs = (voiceTrimStartMs * 1000f).toLong(),
                                    voiceTrimEndUs = if (voiceTrimEndMs > voiceTrimStartMs) (voiceTrimEndMs * 1000f).toLong() else Long.MAX_VALUE,
                                    onProgress = { d, t ->
                                        val elapsed = (SystemClock.elapsedRealtime() - startedMs) / 1000.0
                                        runOnUiThread {
                                            runUi = RunUi(
                                                busy = true,
                                                preparing = false,
                                                progress = if (t > 0) d.toFloat() / t else 0f,
                                                framesDone = d,
                                                framesTotal = t,
                                                elapsedS = elapsed,
                                            )
                                        }
                                    },
                                    onLog = { appendLog(it) },
                                    isCancelled = { cancelledFlag.get() },
                                ).run(bgr, w, h, driverFile?.absolutePath, dest.absolutePath)
                            } else if (imageTarget) {
                                val bmp = targetBitmap ?: error("Missing target bitmap")
                                val swappedRes = preview.swap(bmp, 0f, voiceFile?.absolutePath)
                                val detNotice = NativePipe.lastDetectionNotice().takeIf { it.isNotBlank() }
                                    ?: swappedRes.detectionNotice
                                if (!detNotice.isNullOrBlank()) {
                                    appendLog(getString(R.string.swap_detection_notice, detNotice))
                                }
                                if (swappedRes.error != null && swappedRes.bitmap == null) {
                                    return@withContext Result.failure<String>(IllegalStateException(swappedRes.error))
                                }
                                val outBmp = swappedRes.bitmap ?: bmp
                                dest.outputStream().use { s ->
                                    if (!outBmp.compress(Bitmap.CompressFormat.PNG, 95, s)) {
                                        error("Failed to save PNG")
                                    }
                                }
                                Result.success(dest.absolutePath)
                            } else {
                                VideoSwapper(
                                    outputFps = effective.outputFps,
                                    outputMaxShortEdge = effective.outputMaxShortEdge,
                                    trimStartUs = (targetTrimStartMs * 1000f).toLong(),
                                    trimEndUs = if (targetTrimEndMs > targetTrimStartMs) (targetTrimEndMs * 1000f).toLong() else Long.MAX_VALUE,
                                    onProgress = { d, t ->
                                        val elapsed = (SystemClock.elapsedRealtime() - startedMs) / 1000.0
                                        runOnUiThread {
                                            runUi = RunUi(
                                                busy = true,
                                                preparing = false,
                                                progress = if (t > 0) d.toFloat() / t else 0f,
                                                framesDone = d,
                                                framesTotal = t,
                                                elapsedS = elapsed,
                                            )
                                        }
                                    },
                                    onLog = { appendLog(it) },
                                    isCancelled = { cancelledFlag.get() },
                                    trackPeriod = effective.trackPeriod,
                                    lipSync = effective.lipSync,
                                    voicePath = voiceFile?.absolutePath,
                                    voiceTrimStartUs = (voiceTrimStartMs * 1000f).toLong(),
                                    voiceTrimEndUs = if (voiceTrimEndMs > voiceTrimStartMs) (voiceTrimEndMs * 1000f).toLong() else Long.MAX_VALUE,
                                ).swap(inFile.absolutePath, dest.absolutePath)
                            }
                        } catch (t: Throwable) {
                            appendLog("Swap error: ${t.message ?: t.javaClass.simpleName}")
                            Result.failure(t)
                        }
                    }

                    val finalNotice = NativePipe.lastDetectionNotice().takeIf { it.isNotBlank() }
                    if (finalNotice != null && finalNotice != previewUi.detectionNotice) {
                        previewUi = previewUi.copy(detectionNotice = finalNotice)
                    }

                    result.onSuccess {
                        outputFile = dest
                        outputPartial = cancelledFlag.get()
                        val kb = (dest.length() / 1024L).toInt().coerceAtLeast(1)
                        setStatusMsg(
                            if (cancelledFlag.get()) getString(R.string.status_cancelled)
                            else getString(R.string.status_done, kb)
                        )
                    }.onFailure { err ->
                        setStatusMsg(getString(R.string.status_failed, err.message ?: "error"), isError = true)
                    }
                } finally {
                    PipeGuard.release()
                    runUi = RunUi()
                }
            }
        }

        fun stopLiveFeed(onStopped: (() -> Unit)? = null) {
            if (liveRecording) {
                val rec = activeLiveRecorder
                activeLiveRecorder = null
                liveRecording = false
                liveFinalizing = true
                scope.launch(Dispatchers.IO) {
                    val savedFile = runCatching { rec?.stop() }.getOrNull()
                    if (savedFile != null && savedFile.exists() && savedFile.length() > 0) {
                        GallerySaver.save(ctx, savedFile, "ff_live_${System.currentTimeMillis()}.mp4")
                    }
                    withContext(Dispatchers.Main) {
                        liveFinalizing = false
                    }
                }
            }
            live.stop {
                PipeGuard.release()
                liveRunning = false
                onStopped?.invoke()
            }
        }

        fun startLiveFeed() {
            if (liveRunning) return
            if (sourceSlots.isEmpty()) {
                setStatusMsg(getString(R.string.live_pick_source), isError = true)
                return
            }
            ensureCameraPermission {
                if (!PipeGuard.acquire("live", waitMs = 300L)) {
                    liveNote = getString(R.string.status_pipe_busy, holderLabel(PipeGuard.holder))
                    return@ensureCameraPermission
                }
                scope.launch {
                    val effective = currentSwapEffectiveOpts()
                    val initOk = withContext(Dispatchers.Default) {
                        NativePipe.init(libDir(), libDir(), modelDir(), effective)
                        val s0 = sourceSlots.first()
                        if (!NativePipe.setSource(s0.bgr, s0.width, s0.height)) {
                            return@withContext false
                        }
                        for (i in 1 until sourceSlots.size) {
                            NativePipe.addSource(sourceSlots[i].bgr, sourceSlots[i].width, sourceSlots[i].height)
                        }
                        NativePipe.setActiveSource(activeSource.coerceIn(0, sourceSlots.lastIndex))
                        NativePipe.setSwapEnabled(liveSwapEnabled)
                        NativePipe.setSwapLargestOnly(liveLargestOnly)
                        NativePipe.setFaceAssignEnabled(liveAssignMode)
                        true
                    }
                    if (!initOk) {
                        PipeGuard.release()
                        liveNote = getString(R.string.status_cannot_read_source)
                        return@launch
                    }
                    live.frontCamera = liveFrontCamera
                    live.mirrorRecording = liveMirror
                    live.faceBoxesEnabled = true
                    liveRunning = true
                    liveNote = null
                    live.start(ctx, lifecycleOwner) { shot ->
                        runOnUiThread {
                            if (shot.bitmap != null) {
                                liveFrame = shot.bitmap
                            }
                            liveFps = shot.fps
                            liveFaces = shot.faces
                            if (shot.error != null) {
                                liveNote = shot.error
                            }
                            val res = NativePipe.takeAssignmentResult()
                            if (res.isNotEmpty()) {
                                if (res[0] < 0f) {
                                    liveNote = getString(R.string.live_assign_missed)
                                } else {
                                    liveAssignBox = res
                                    liveAssignNonce++
                                    liveAssignCount++
                                }
                            }
                            val sel = NativePipe.takeSelectionBox()
                            liveSelectionBox = if (sel.isNotEmpty()) sel else null
                        }
                    }
                }
            }
        }

        fun openLivePlayer() {
            val tf = targetFile ?: return
            if (imageTarget || sourceSlots.isEmpty()) return
            if (!PipeGuard.acquire("player", waitMs = 300L)) {
                setStatusMsg(getString(R.string.status_pipe_busy, holderLabel(PipeGuard.holder)), isError = true)
                return
            }
            scope.launch {
                val ok = withContext(Dispatchers.Default) {
                    NativePipe.init(libDir(), libDir(), modelDir(), currentSwapEffectiveOpts())
                    val s0 = sourceSlots.first()
                    if (!NativePipe.setSource(s0.bgr, s0.width, s0.height)) return@withContext false
                    for (i in 1 until sourceSlots.size) {
                        NativePipe.addSource(sourceSlots[i].bgr, sourceSlots[i].width, sourceSlots[i].height)
                    }
                    NativePipe.setActiveSource(activeSource.coerceIn(0, sourceSlots.lastIndex))
                    true
                }
                if (!ok) {
                    PipeGuard.release()
                    setStatusMsg(getString(R.string.status_cannot_read_source), isError = true)
                    return@launch
                }
                playerOpen = true
                playerPlaying = true
                player.start(tf.absolutePath) { shot ->
                    runOnUiThread {
                        if (shot.bitmap != null) playerFrame = shot.bitmap
                        playerPosMs = shot.positionMs
                        playerDurationMs = player.durationMs
                        playerFps = shot.fps
                        playerFaces = shot.faces
                        playerDropped = shot.dropped
                        playerSeeking = shot.seeking
                        playerNote = shot.error
                        if (shot.ended) playerPlaying = false
                    }
                }
                player.play()
            }
        }

        // Stop Live camera cleanly if navigating away from Live
        LaunchedEffect(screen) {
            if (screen != Screen.Live && liveRunning) {
                stopLiveFeed()
            }
        }

        DisposableEffect(Unit) {
            onDispose {
                runCatching { voicePlayer?.release() }
                runCatching { voiceRecorder?.release() }
            }
        }

        if (facesDialogOpen) {
            SavedFacesDialog(
                faces = savedFaces.toList(),
                onUse = { face ->
                    facesDialogOpen = false
                    loadSourceUri(face.uri, append = sourceSlots.isNotEmpty())
                },
                onDelete = { face ->
                    face.uri.path?.let { p -> runCatching { File(p).delete() } }
                    savedFaces.remove(face)
                },
                onDismiss = { facesDialogOpen = false },
            )
        }

        if (liveFullscreen) {
            LiveFullscreen(
                frame = liveFrame,
                mirror = liveMirror,
                assignMode = liveAssignMode,
                running = liveRunning,
                onAssignFace = { x, y ->
                    NativePipe.requestFaceAssignment(x, y, activeSource, liveKeepOriginalBrush)
                },
                onExit = { liveFullscreen = false },
            )
        }

        if (playerOpen) {
            LivePlayerOverlay(
                frame = playerFrame,
                positionMs = playerPosMs,
                durationMs = playerDurationMs,
                playing = playerPlaying,
                fps = playerFps,
                faces = playerFaces,
                dropped = playerDropped,
                note = playerNote,
                seeking = playerSeeking,
                onPlayPause = {
                    if (player.isPlaying) {
                        player.pause()
                        playerPlaying = false
                    } else {
                        player.play()
                        playerPlaying = true
                    }
                },
                onSeek = { ms -> player.seekTo(ms) },
                onClose = {
                    player.stop()
                    PipeGuard.release()
                    playerOpen = false
                },
            )
        }

        AppScaffold(
            screen = screen,
            onScreen = { screen = it },
            showLive = true,
        ) { innerPadding ->
            when (screen) {
                Screen.Swap -> SwapScreen(
                    sourceThumb = sourceThumb,
                    sourceThumbs = sourceThumbs.toList(),
                    activeSource = activeSource,
                    onSelectSource = { idx ->
                        activeSource = idx.coerceIn(0, (sourceSlots.size - 1).coerceAtLeast(0))
                        NativePipe.setActiveSource(activeSource)
                        if (selectedPerson >= 0 && assignMode) {
                            personAssignments.value = personAssignments.value + (selectedPerson to activeSource)
                            keepOriginalBrush = false
                        }
                        schedulePreview(seekImmediate = false)
                    },
                    assignMode = assignMode,
                    personThumbs = personThumbs.toList(),
                    selectedPerson = selectedPerson,
                    personAssignments = personAssignments.value,
                    keepOriginalBrush = keepOriginalBrush,
                    onKeepOriginal = {
                        keepOriginalBrush = !keepOriginalBrush
                        if (selectedPerson >= 0 && keepOriginalBrush) {
                            personAssignments.value = personAssignments.value + (selectedPerson to -1)
                            NativePipe.setSelectedFaceKeepOriginal(true)
                            schedulePreview(seekImmediate = false)
                        }
                    },
                    onToggleAssignMode = {
                        assignMode = !assignMode
                        NativePipe.setFaceAssignEnabled(assignMode)
                        if (assignMode) {
                            refreshAssignPeopleFromFrame(previewUi.original ?: targetBitmap)
                        } else {
                            personThumbs.clear()
                            personEmbeddings.clear()
                            personAssignments.value = emptyMap()
                            selectedPerson = -1
                            keepOriginalBrush = false
                            NativePipe.clearFaceSourceAssignments()
                        }
                        schedulePreview(seekImmediate = false)
                    },
                    onSelectPerson = { idx ->
                        selectedPerson = idx
                        val emb = personEmbeddings.getOrNull(idx)
                        if (emb != null) {
                            val slot = if (keepOriginalBrush) -1 else activeSource
                            NativePipe.restoreFaceAssignment(emb, slot.coerceAtLeast(0), keepOriginalBrush)
                            personAssignments.value = personAssignments.value + (idx to slot)
                            schedulePreview(seekImmediate = false)
                        }
                    },
                    onClearAssignments = {
                        personAssignments.value = emptyMap()
                        selectedPerson = -1
                        keepOriginalBrush = false
                        NativePipe.clearFaceSourceAssignments()
                        schedulePreview(seekImmediate = false)
                    },
                    hasSource = sourceSlots.isNotEmpty(),
                    hasTarget = targetFile != null,
                    imageTarget = imageTarget,
                    durationMs = targetDurationMs,
                    trimStartMs = targetTrimStartMs,
                    trimEndMs = targetTrimEndMs,
                    onTrimChange = { s, e, _ ->
                        targetTrimStartMs = s
                        targetTrimEndMs = e
                        trimUpdateNonce++
                    },
                    targetAspect = targetAspect,
                    inputFps = targetInputFps,
                    targetW = targetW,
                    targetH = targetH,
                    fmt = { MediaHelpers.fmtMs(it) },
                    preview = previewUi,
                    run = runUi,
                    status = status,
                    statusIsError = statusIsError,
                    log = runLog,
                    opts = opts,
                    onOptsChange = { updated ->
                        opts = updated
                        updated.save(ctx)
                        NativePipe.setOptions(updated)
                        schedulePreview(seekImmediate = false)
                    },
                    hasHyperswap1b = true,
                    hasHyperswap1c = true,
                    hasInswapper = remember(modelsVersion) { OnnxVisionEngine.hasInswapperOnDisk() },
                    hasDriver = driverFile != null,
                    driverName = driverName,
                    onPickDriver = {
                        pickDriverLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                    },
                    onClearDriver = {
                        driverFile = null
                        driverName = null
                    },
                    photoMakesVideo = imageTarget && (driverFile != null || (opts.lipSync && voiceFile != null)),
                    showFaceBoxes = opts.lipSync && targetFile != null,
                    lipPickMode = lipPickMode,
                    onToggleLipPickMode = {
                        lipPickMode = !lipPickMode
                        if (!lipPickMode) {
                            NativePipe.clearLipReferenceFace()
                            lipPickVersion++
                            previewUi = previewUi.copy(lipReferenceBoxes = emptyList())
                        }
                    },
                    onPickLipFace = { nx, ny ->
                        val frame = previewUi.original ?: targetBitmap ?: return@SwapScreen
                        val soft = frame.asArgb8888() ?: return@SwapScreen
                        val box = try {
                            val px = IntArray(soft.width * soft.height)
                            soft.getPixels(px, 0, soft.width, 0, 0, soft.width, soft.height)
                            val bgr = NativePipe.argbToBgr(px, soft.width, soft.height)
                            NativePipe.addLipReferenceFaceAt(bgr, soft.width, soft.height, nx * soft.width, ny * soft.height)
                        } finally {
                            if (soft !== frame) soft.recycle()
                        }
                        if (box.size >= 4) {
                            val list = previewUi.lipReferenceBoxes.toMutableList()
                            list += box.copyOf(4)
                            previewUi = previewUi.copy(lipReferenceBoxes = list)
                            setStatusMsg(getString(R.string.status_lips_set_many, list.size))
                        } else {
                            setStatusMsg(getString(R.string.status_lips_missed))
                        }
                    },
                    onPickLipMiss = {
                        setStatusMsg(getString(R.string.status_lips_wait_boxes))
                    },
                    batch = batchItems.toList(),
                    onRemoveFromBatch = { idx ->
                        if (idx in batchItems.indices) batchItems.removeAt(idx)
                    },
                    onAddToBatch = {
                        pickMoreTargetsLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                    },
                    onLivePlay = { openLivePlayer() },
                    onOpenBatchOutput = { idx ->
                        val item = batchItems.getOrNull(idx)
                        if (item?.output != null) {
                            outputFile = item.output
                            outputAutoSaved = item.savedUri != null
                        }
                    },
                    outputAutoSaved = outputAutoSaved,
                    batchAutoSave = opts.batchAutoSave,
                    onBatchAutoSave = { auto ->
                        val updated = opts.copy(batchAutoSave = auto)
                        opts = updated
                        updated.save(ctx)
                    },
                    openCard = openCard,
                    onToggleCard = { key -> openCard = if (openCard == key) "" else key },
                    hasOutput = outputFile != null && outputFile?.exists() == true,
                    outputFile = outputFile,
                    outputPartial = outputPartial,
                    onSaveFrame = { posMs ->
                        scope.launch {
                            val out = outputFile ?: return@launch
                            val bmp = withContext(Dispatchers.IO) {
                                val mmr = MediaMetadataRetriever()
                                try {
                                    mmr.setDataSource(out.absolutePath)
                                    mmr.getFrameAtTime(posMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                                } catch (_: Throwable) {
                                    null
                                } finally {
                                    runCatching { mmr.release() }
                                }
                            }
                            if (bmp != null) {
                                val res = withContext(Dispatchers.IO) {
                                    GallerySaver.saveImage(ctx, bmp, "ff_frame_${System.currentTimeMillis()}.png")
                                }
                                res.onSuccess {
                                    setStatusMsg(getString(R.string.status_frame_saved))
                                }.onFailure { err ->
                                    setStatusMsg(getString(R.string.status_save_frame_failed, err.message ?: "error"), isError = true)
                                }
                            }
                        }
                    },
                    saved = savedToGallery,
                    savedPath = savedPath,
                    onPickSource = {
                        pickSourceLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                    onPickTarget = {
                        pickTargetLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo))
                    },
                    hasVoice = voiceFile != null,
                    voiceName = voiceName,
                    voiceDurationMs = voiceDurationMs,
                    voiceTrimStartMs = voiceTrimStartMs,
                    voiceTrimEndMs = voiceTrimEndMs,
                    onVoiceTrimChange = { s, e ->
                        voiceTrimStartMs = s
                        voiceTrimEndMs = e
                        schedulePreview(seekImmediate = false)
                    },
                    voicePosMs = voicePosMs,
                    voicePlaying = voicePlaying,
                    onVoicePlayPause = {
                        val vf = voiceFile ?: return@SwapScreen
                        if (voicePlaying) {
                            runCatching { voicePlayer?.pause() }
                            voicePlaying = false
                        } else {
                            val mp = voicePlayer ?: MediaPlayer().apply {
                                setDataSource(vf.absolutePath)
                                prepare()
                                setOnCompletionListener { voicePlaying = false }
                                voicePlayer = this
                            }
                            runCatching {
                                if (voicePosMs < voiceTrimStartMs || voicePosMs >= voiceTrimEndMs) {
                                    mp.seekTo(voiceTrimStartMs.toInt())
                                }
                                mp.start()
                                voicePlaying = true
                            }
                        }
                    },
                    onVoiceSeek = { ms ->
                        voicePosMs = ms
                        runCatching { voicePlayer?.seekTo(ms.toInt()) }
                    },
                    onPickVoice = {
                        pickVoiceLauncher.launch(arrayOf("audio/*", "video/*"))
                    },
                    onClearVoice = {
                        runCatching { voicePlayer?.stop(); voicePlayer?.release() }
                        voicePlayer = null
                        voicePlaying = false
                        voiceFile = null
                        voiceName = null
                        voiceDurationMs = 0L
                        schedulePreview(seekImmediate = false)
                    },
                    recordingVoice = recordingVoice,
                    onToggleRecordVoice = { toggleVoiceRecording() },
                    onSavePreviewFrame = {
                        val bmp = previewUi.swapped ?: return@SwapScreen
                        scope.launch {
                            val res = withContext(Dispatchers.IO) {
                                GallerySaver.saveImage(ctx, bmp, "ff_preview_${System.currentTimeMillis()}.png")
                            }
                            res.onSuccess {
                                setStatusMsg(getString(R.string.status_frame_saved))
                            }.onFailure { err ->
                                setStatusMsg(getString(R.string.status_save_frame_failed, err.message ?: "error"), isError = true)
                            }
                        }
                    },
                    onClearSource = {
                        if (activeSource in sourceSlots.indices) {
                            sourceSlots.removeAt(activeSource)
                            sourceThumbs.removeAt(activeSource)
                            sourceTags.removeAt(activeSource)
                            activeSource = activeSource.coerceIn(0, (sourceSlots.size - 1).coerceAtLeast(0))
                        }
                        if (sourceSlots.isEmpty()) {
                            previewUi = previewUi.copy(swapped = null)
                        } else {
                            schedulePreview(seekImmediate = true)
                        }
                    },
                    onCaptureSource = {
                        ensureCameraPermission {
                            pendingCaptureForSource = true
                            val u = MediaHelpers.newCaptureUri(ctx, "jpg")
                            pendingCaptureUri = u
                            capturePhotoLauncher.launch(u)
                        }
                    },
                    onSaveSource = {
                        val bmp = sourceThumb ?: return@SwapScreen
                        val tag = sourceTags.getOrNull(activeSource) ?: System.currentTimeMillis()
                        val existing = savedFaces.firstOrNull { it.uri.lastPathSegment?.contains("$tag") == true }
                        if (existing != null) {
                            existing.uri.path?.let { runCatching { File(it).delete() } }
                            savedFaces.remove(existing)
                            Toast.makeText(ctx, getString(R.string.faces_unsaved_toast), Toast.LENGTH_SHORT).show()
                        } else {
                            saveFaceToLibrary(facesDir, bmp, tag, savedFaces)
                            Toast.makeText(ctx, getString(R.string.faces_saved_toast), Toast.LENGTH_SHORT).show()
                        }
                    },
                    sourceSaved = sourceTags.getOrNull(activeSource)?.let { t ->
                        savedFaces.any { it.uri.lastPathSegment?.contains("$t") == true }
                    } ?: false,
                    onOpenFaces = { facesDialogOpen = true },
                    onCapturePhoto = {
                        ensureCameraPermission {
                            pendingCaptureForSource = false
                            val u = MediaHelpers.newCaptureUri(ctx, "jpg")
                            pendingCaptureUri = u
                            capturePhotoLauncher.launch(u)
                        }
                    },
                    onCaptureVideo = {
                        ensureCameraPermission {
                            val u = MediaHelpers.newCaptureUri(ctx, "mp4")
                            pendingVideoUri = u
                            captureVideoLauncher.launch(u)
                        }
                    },
                    onClearTarget = {
                        preview.closeTarget()
                        targetFile = null
                        targetBitmap = null
                        imageTarget = false
                        targetDurationMs = 0L
                        previewUi = PreviewUi()
                        batchItems.clear()
                        personThumbs.clear()
                        personAssignments.value = emptyMap()
                        assignMode = false
                    },
                    onDeleteOutput = {
                        outputFile?.delete()
                        outputFile = null
                        outputPartial = false
                        savedToGallery = false
                        savedPath = null
                    },
                    onSwap = { runSwapOrBatch() },
                    onCancel = {
                        cancelledFlag.set(true)
                        BatchStatus.cancelled = true
                        setStatusMsg(getString(R.string.status_cancelling))
                    },
                    onShareLog = { shareBugReport() },
                    onSave = {
                        val out = outputFile ?: return@SwapScreen
                        scope.launch {
                            val isImg = out.extension.equals("png", ignoreCase = true)
                            val res = withContext(Dispatchers.IO) {
                                if (isImg) {
                                    val bmp = MediaHelpers.decodeOriented(out, MediaHelpers.MAX_TARGET_EDGE)
                                        ?: error("decode failed")
                                    GallerySaver.saveImage(ctx, bmp, "ff_swap_${System.currentTimeMillis()}.png")
                                } else {
                                    GallerySaver.save(ctx, out, "ff_swap_${System.currentTimeMillis()}.mp4")
                                }
                            }
                            res.onSuccess {
                                savedToGallery = true
                                val folderMsg = if (isImg) getString(R.string.status_saved_pictures)
                                else getString(R.string.status_saved_movies)
                                savedPath = folderMsg
                                Toast.makeText(ctx, folderMsg, Toast.LENGTH_SHORT).show()
                            }.onFailure { err ->
                                setStatusMsg(getString(R.string.status_save_failed, err.message ?: "error"), isError = true)
                            }
                        }
                    },
                    onShare = {
                        val out = outputFile ?: return@SwapScreen
                        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", out)
                        val isImg = out.extension.equals("png", ignoreCase = true)
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = if (isImg) "image/png" else "video/mp4"
                            putExtra(Intent.EXTRA_STREAM, uri)
                            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        }
                        val title = getString(
                            if (isImg) R.string.share_swapped_image else R.string.share_swapped_video
                        )
                        startActivity(Intent.createChooser(intent, title))
                    },
                    modifier = Modifier.padding(innerPadding),
                )

                Screen.Live -> Box(Modifier.padding(innerPadding)) {
                    LiveScreen(
                        sourceThumb = sourceThumb,
                        sourceThumbs = sourceThumbs.toList(),
                        sourceCount = sourceSlots.size,
                        activeSource = activeSource,
                        onSelectSource = { idx ->
                            activeSource = idx.coerceIn(0, (sourceSlots.size - 1).coerceAtLeast(0))
                            NativePipe.setActiveSource(activeSource)
                        },
                        onPickSource = {
                            pickSourceLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        },
                        onClearSource = {
                            if (activeSource in sourceSlots.indices) {
                                sourceSlots.removeAt(activeSource)
                                sourceThumbs.removeAt(activeSource)
                                sourceTags.removeAt(activeSource)
                                activeSource = activeSource.coerceIn(0, (sourceSlots.size - 1).coerceAtLeast(0))
                            }
                        },
                        onCaptureSource = {
                            ensureCameraPermission {
                                pendingCaptureForSource = true
                                val u = MediaHelpers.newCaptureUri(ctx, "jpg")
                                pendingCaptureUri = u
                                capturePhotoLauncher.launch(u)
                            }
                        },
                        onSaveSource = {
                            val bmp = sourceThumb ?: return@LiveScreen
                            val tag = sourceTags.getOrNull(activeSource) ?: System.currentTimeMillis()
                            val existing = savedFaces.firstOrNull { it.uri.lastPathSegment?.contains("$tag") == true }
                            if (existing != null) {
                                existing.uri.path?.let { runCatching { File(it).delete() } }
                                savedFaces.remove(existing)
                                Toast.makeText(ctx, getString(R.string.faces_unsaved_toast), Toast.LENGTH_SHORT).show()
                            } else {
                                saveFaceToLibrary(facesDir, bmp, tag, savedFaces)
                                Toast.makeText(ctx, getString(R.string.faces_saved_toast), Toast.LENGTH_SHORT).show()
                            }
                        },
                        sourceSaved = sourceTags.getOrNull(activeSource)?.let { t ->
                            savedFaces.any { it.uri.lastPathSegment?.contains("$t") == true }
                        } ?: false,
                        onOpenFaces = { facesDialogOpen = true },
                        frame = liveFrame,
                        running = liveRunning,
                        onToggleRun = {
                            if (liveRunning) stopLiveFeed() else startLiveFeed()
                        },
                        fps = liveFps,
                        faces = liveFaces,
                        useMySettings = liveUseMySettings,
                        onUseMySettings = { mine ->
                            liveUseMySettings = mine
                            NativePipe.setOptions(currentSwapEffectiveOpts())
                        },
                        note = liveNote,
                        frontCamera = liveFrontCamera,
                        onSwitchCamera = {
                            liveFrontCamera = !liveFrontCamera
                            live.frontCamera = liveFrontCamera
                            if (liveRunning) {
                                stopLiveFeed { startLiveFeed() }
                            }
                        },
                        mirror = liveMirror,
                        onToggleMirror = {
                            liveMirror = !liveMirror
                            live.mirrorRecording = liveMirror
                        },
                        recording = liveRecording,
                        microphone = liveMicrophone,
                        finalizing = liveFinalizing,
                        onMicrophoneChange = { micOn ->
                            if (micOn && recordingVoice) {
                                liveNote = getString(R.string.live_mic_busy)
                            } else if (micOn) {
                                ensureMicPermission { liveMicrophone = true }
                            } else {
                                liveMicrophone = false
                            }
                        },
                        largestOnly = liveLargestOnly,
                        onLargestOnlyChange = { one ->
                            liveLargestOnly = one
                            NativePipe.setSwapLargestOnly(one)
                        },
                        swapEnabled = liveSwapEnabled,
                        onToggleSwapEnabled = {
                            liveSwapEnabled = !liveSwapEnabled
                            NativePipe.setSwapEnabled(liveSwapEnabled)
                        },
                        assignMode = liveAssignMode,
                        onEnterFullscreen = { liveFullscreen = true },
                        personThumbs = livePersonThumbs.toList(),
                        selectedPerson = liveSelectedPerson,
                        onSelectPerson = { idx -> liveSelectedPerson = idx },
                        keepOriginalBrush = liveKeepOriginalBrush,
                        onKeepOriginal = {
                            liveKeepOriginalBrush = !liveKeepOriginalBrush
                            NativePipe.setSelectedFaceKeepOriginal(liveKeepOriginalBrush)
                        },
                        onToggleAssignMode = {
                            liveAssignMode = !liveAssignMode
                            NativePipe.setFaceAssignEnabled(liveAssignMode)
                            if (!liveAssignMode) {
                                liveAssignCount = 0
                                liveSelectionBox = null
                            }
                        },
                        onAssignFace = { x, y ->
                            NativePipe.requestFaceAssignment(x, y, activeSource, liveKeepOriginalBrush)
                        },
                        assignBox = liveAssignBox,
                        assignNonce = liveAssignNonce,
                        assignCount = liveAssignCount,
                        selectionBox = liveSelectionBox,
                        onClearAssignments = {
                            NativePipe.clearFaceSourceAssignments()
                            liveAssignCount = 0
                            liveSelectionBox = null
                            liveKeepOriginalBrush = false
                            liveNote = getString(R.string.live_assign_cleared)
                        },
                        onToggleRecord = {
                            if (liveRecording) {
                                val rec = activeLiveRecorder
                                activeLiveRecorder = null
                                activeLiveMic = null
                                liveRecording = false
                                liveFinalizing = true
                                live.recorder = null
                                scope.launch(Dispatchers.IO) {
                                    val savedFile = runCatching { rec?.stop() }.getOrNull()
                                    val count = rec?.frameCount ?: 0
                                    val saved = if (count > 0 && savedFile != null && savedFile.exists()) {
                                        GallerySaver.save(ctx, savedFile, "ff_live_${System.currentTimeMillis()}.mp4").isSuccess
                                    } else false
                                    withContext(Dispatchers.Main) {
                                        liveFinalizing = false
                                        liveNote = if (saved) {
                                            getString(R.string.status_live_rec_saved, count)
                                        } else {
                                            getString(R.string.status_live_rec_empty)
                                        }
                                    }
                                }
                            } else if (liveRunning) {
                                val out = File(ctx.cacheDir, "live_rec_${System.currentTimeMillis()}.mp4")
                                val mic = if (liveMicrophone) LiveMicrophone(ctx) else null
                                val rec = LiveRecorder(out, mic) { appendLog(it) }
                                activeLiveRecFile = out
                                activeLiveMic = mic
                                activeLiveRecorder = rec
                                live.recorder = rec
                                liveRecording = true
                                liveNote = getString(R.string.status_live_recording)
                            }
                        },
                    )
                }

                Screen.Settings -> {
                    var downloadSource by remember { mutableStateOf(ModelDownload.loadSource(ctx)) }
                    SettingsScreen(
                        sections = modelSections,
                        guidanceTier = guidanceTier,
                        onSelectGuidanceTier = { selected ->
                            ModelPaths.setGuidanceTier(ctx, selected)
                            guidanceTier = selected
                        },
                        downloadSource = downloadSource,
                        onSelectDownloadSource = { selected ->
                            ModelDownload.setSource(ctx, selected)
                            downloadSource = selected
                        },
                        extraFiles = extraModelFiles,
                        modelDirPath = modelDir(),
                        device = device,
                        onAcquireFiles = { requestedFiles ->
                            val dir = ModelPaths.dir(ctx)
                            val targets = requestedFiles.filter { name ->
                                val f = File(dir, name)
                                !f.canRead() || f.length() <= 0L
                            }.ifEmpty { requestedFiles }
                            scope.launch {
                                val res = ModelDownload.acquireModelFiles(
                                    context = ctx,
                                    fileNames = targets,
                                    tierHint = guidanceTier,
                                )
                                modelsVersion++
                                NativePipe.invalidateModelCache()
                                preview.invalidate()
                                if (res.imported.size == 1 && res.failed.isEmpty()) {
                                    Toast.makeText(
                                        ctx,
                                        getString(R.string.toast_acquire_one_done, res.imported.first()),
                                        Toast.LENGTH_SHORT,
                                    ).show()
                                } else if (res.imported.isNotEmpty() && res.failed.isEmpty()) {
                                    Toast.makeText(
                                        ctx,
                                        getString(R.string.toast_acquire_bulk_done, res.imported.size),
                                        Toast.LENGTH_SHORT,
                                    ).show()
                                } else if (res.failed.isNotEmpty()) {
                                    Toast.makeText(
                                        ctx,
                                        getString(R.string.toast_download_failed, res.failed.first()),
                                        Toast.LENGTH_LONG,
                                    ).show()
                                }
                            }
                        },
                        onCancelAcquire = { ModelDownload.cancel() },
                        onUploadSlot = { fileName ->
                            pendingUploadSlotName = fileName
                            uploadSingleLauncher.launch(arrayOf("*/*"))
                        },
                        onUploadBulk = {
                            uploadBulkLauncher.launch(arrayOf("*/*"))
                        },
                        onDeleteModel = { row ->
                            ModelDownload.deleteFiles(ctx, row.files)
                            modelsVersion++
                            NativePipe.invalidateModelCache()
                            preview.invalidate()
                        },
                        onDeleteExtraFile = { name ->
                            ModelDownload.deleteFiles(ctx, listOf(name))
                            modelsVersion++
                            NativePipe.invalidateModelCache()
                            preview.invalidate()
                        },
                        onApiToggle = { on, lan ->
                            if (on) ApiService.start(ctx, lan) else ApiService.stop(ctx)
                        },
                        onApiLan = { lan -> ApiService.setLan(ctx, lan) },
                        onShareBugReport = { shareBugReport() },
                        darkTheme = darkTheme,
                        onSetTheme = onSetTheme,
                        modifier = Modifier.padding(innerPadding),
                    )
                }
            }
        }
    }
}
