package com.facefusion.mobile.ui

import android.graphics.Bitmap
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.facefusion.mobile.BatchItem
import com.facefusion.mobile.BatchState
import com.facefusion.mobile.FaceDetectorCard
import com.facefusion.mobile.FaceMaskerCard
import com.facefusion.mobile.FaceSwapperCard
import com.facefusion.mobile.OptionSlider
import com.facefusion.mobile.OptionSteps
import com.facefusion.mobile.R
import com.facefusion.mobile.SwapOptions
import java.io.File
import kotlin.math.roundToInt

@Immutable
data class PreviewUi(
    val original: Bitmap? = null,
    val swapped: Bitmap? = null,
    val timeLabel: String = "",
    val warm: Boolean = false,
    val busy: Boolean = false,
    val note: String? = null,
    val detectionNotice: String? = null,
    val faceBoxes: FloatArray? = null,
    val lipReferenceBoxes: List<FloatArray> = emptyList(),
)

enum class TrimEdge { Start, End }

@Immutable
data class RunUi(
    val busy: Boolean = false,
    val preparing: Boolean = false,
    val progress: Float = 0f,
    val framesDone: Int = 0,
    val framesTotal: Int = 0,
    val elapsedS: Double = 0.0,
)

@Composable
fun SwapScreen(
    sourceThumb: Bitmap?,
    sourceThumbs: List<Bitmap> = emptyList(),
    activeSource: Int = 0,
    onSelectSource: (Int) -> Unit = {},
    assignMode: Boolean = false,
    personThumbs: List<Bitmap> = emptyList(),
    selectedPerson: Int = -1,
    personAssignments: Map<Int, Int> = emptyMap(),
    keepOriginalBrush: Boolean = false,
    onKeepOriginal: () -> Unit = {},
    onToggleAssignMode: () -> Unit = {},
    onSelectPerson: (Int) -> Unit = {},
    onClearAssignments: () -> Unit = {},
    hasSource: Boolean,
    hasTarget: Boolean,
    imageTarget: Boolean,
    durationMs: Long,
    trimStartMs: Float,
    trimEndMs: Float,
    onTrimChange: (Float, Float, TrimEdge) -> Unit,
    targetAspect: Float,
    inputFps: Int,
    targetW: Int,
    targetH: Int,
    fmt: (Float) -> String,
    preview: PreviewUi,
    run: RunUi,
    status: String,
    statusIsError: Boolean,
    log: String,
    opts: SwapOptions,
    onOptsChange: (SwapOptions) -> Unit,
    hasHyperswap1b: Boolean = true,
    hasHyperswap1c: Boolean = true,
    hasInswapper: Boolean = false,
    hasDriver: Boolean = false,
    driverName: String? = null,
    onPickDriver: () -> Unit = {},
    onClearDriver: () -> Unit = {},
    photoMakesVideo: Boolean = false,
    showFaceBoxes: Boolean,
    lipPickMode: Boolean = false,
    onToggleLipPickMode: () -> Unit = {},
    onPickLipFace: (Float, Float) -> Unit = { _, _ -> },
    onPickLipMiss: () -> Unit = {},
    batch: List<BatchItem>,
    onRemoveFromBatch: (Int) -> Unit,
    onAddToBatch: () -> Unit,
    onLivePlay: () -> Unit,
    onOpenBatchOutput: (Int) -> Unit,
    outputAutoSaved: Boolean,
    batchAutoSave: Boolean,
    onBatchAutoSave: (Boolean) -> Unit,
    openCard: String,
    onToggleCard: (String) -> Unit,
    hasOutput: Boolean,
    outputFile: File?,
    outputPartial: Boolean,
    onSaveFrame: (Int) -> Unit,
    saved: Boolean,
    savedPath: String?,
    onPickSource: () -> Unit,
    onPickTarget: () -> Unit,
    hasVoice: Boolean,
    voiceName: String?,
    voiceDurationMs: Long,
    voiceTrimStartMs: Float,
    voiceTrimEndMs: Float,
    onVoiceTrimChange: (Float, Float) -> Unit,
    voicePosMs: Float,
    voicePlaying: Boolean,
    onVoicePlayPause: () -> Unit,
    onVoiceSeek: (Float) -> Unit,
    onPickVoice: () -> Unit,
    onClearVoice: () -> Unit,
    recordingVoice: Boolean,
    onToggleRecordVoice: () -> Unit,
    onSavePreviewFrame: () -> Unit,
    onClearSource: () -> Unit,
    onCaptureSource: () -> Unit,
    onSaveSource: () -> Unit = {},
    sourceSaved: Boolean = false,
    onOpenFaces: () -> Unit = {},
    onCapturePhoto: () -> Unit,
    onCaptureVideo: () -> Unit,
    onClearTarget: () -> Unit,
    onDeleteOutput: () -> Unit,
    onSwap: () -> Unit,
    onCancel: () -> Unit,
    onShareLog: () -> Unit,
    onSave: () -> Unit,
    onShare: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val idle = !run.busy && !run.preparing
    val zoom = remember { ZoomState() }
    val sourceReady = hasSource || !opts.swapsFace

    var settingsFor by rememberSaveable { mutableStateOf<String?>(null) }
    var confirmDeleteOutput by rememberSaveable { mutableStateOf(false) }
    var actionOnScreen by remember { mutableStateOf(true) }

    BoxWithConstraints(modifier.fillMaxSize()) {
        val availH = maxHeight.value.toInt().coerceAtLeast(560)
        val paneHeight = if (targetAspect < 1f) {
            (availH - 360).coerceIn(200, 440).dp
        } else {
            ((availH - 430) / 2).coerceIn(140, 300).dp
        }

        Column(
            Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // Processors
            run {
                Caption(stringResource(R.string.swap_processors))
                @Composable
                fun ProcessorChip(
                    name: String,
                    on: Boolean,
                    available: Boolean,
                    onToggle: () -> Unit,
                    chipTag: String,
                    onSettings: (() -> Unit)? = null,
                ) {
                    val active = on && available
                    val clickable = idle && available
                    Surface(
                        onClick = onToggle,
                        enabled = clickable,
                        shape = RoundedCornerShape(8.dp),
                        color = if (active) FfRed else MaterialTheme.colorScheme.surfaceVariant,
                        border = if (active) null
                        else BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                        modifier = Modifier.testTag(chipTag),
                    ) {
                        Row(
                            Modifier.padding(start = 12.dp, end = if (onSettings != null) 4.dp else 12.dp, top = 4.dp, bottom = 4.dp)
                                .heightIn(min = 40.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Box(
                                Modifier
                                    .size(18.dp)
                                    .clip(CircleShape)
                                    .background(
                                        if (active) FfRedDeep else MaterialTheme.colorScheme.outlineVariant
                                    ),
                                contentAlignment = Alignment.Center,
                            ) {
                                if (active) {
                                    Icon(Icons.Default.Check, null, Modifier.size(12.dp), tint = Color.White)
                                }
                            }
                            Text(
                                name,
                                style = MaterialTheme.typography.labelLarge,
                                color = if (active) Color.White else MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f, fill = false),
                            )
                            if (onSettings != null) {
                                Icon(
                                    Icons.Default.Settings,
                                    stringResource(R.string.swap_proc_settings, name),
                                    Modifier
                                        .minimumInteractiveComponentSize()
                                        .size(18.dp)
                                        .clip(CircleShape)
                                        .clickable(enabled = idle) { onSettings() }
                                        .testTag("${chipTag}_settings"),
                                    tint = if (active) Color.White.copy(alpha = 0.85f)
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                    }
                }

                val ctx = LocalContext.current
                fun explicitOn(o: SwapOptions) = listOf(
                    o.swapEnabled && !o.faceAnimate,
                    o.faceAnimate,
                    o.faceEdit,
                    o.lipSync,
                    o.faceEnhance,
                ).count { it }

                fun change(o: SwapOptions) {
                    if (explicitOn(o) == 0) {
                        android.widget.Toast.makeText(
                            ctx,
                            R.string.swap_last_processor,
                            android.widget.Toast.LENGTH_SHORT,
                        ).show()
                        return
                    }
                    onOptsChange(o)
                }

                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ProcessorChip(
                            name = stringResource(R.string.swap_proc_swapper),
                            on = opts.swapsFace,
                            available = true,
                            chipTag = "proc_chip_swapper",
                            onToggle = {
                                change(
                                    if (opts.swapsFace) opts.copy(swapEnabled = false)
                                    else opts.copy(swapEnabled = true, faceAnimate = false)
                                )
                            },
                            onSettings = {
                                settingsFor = "swapper"
                                if (openCard.isEmpty()) onToggleCard("swapper")
                            },
                        )
                        ProcessorChip(
                            name = stringResource(R.string.swap_proc_animator),
                            on = opts.faceAnimate,
                            available = !hasTarget || imageTarget,
                            chipTag = "proc_chip_animator",
                            onToggle = { change(opts.copy(faceAnimate = !opts.faceAnimate)) },
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ProcessorChip(
                            name = stringResource(R.string.swap_proc_face_editor),
                            on = opts.faceEdit,
                            available = true,
                            chipTag = "proc_chip_editor",
                            onToggle = { change(opts.copy(faceEdit = !opts.faceEdit)) },
                            onSettings = { settingsFor = "editor" },
                        )
                        ProcessorChip(
                            name = stringResource(R.string.swap_proc_lip_syncer),
                            on = opts.lipSync,
                            available = true,
                            chipTag = "proc_chip_lipsync",
                            onToggle = { change(opts.copy(lipSync = !opts.lipSync)) },
                            onSettings = { settingsFor = "lipsync" },
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ProcessorChip(
                            name = stringResource(R.string.swap_proc_enhancer),
                            on = opts.faceEnhance,
                            available = true,
                            chipTag = "proc_chip_enhancer",
                            onToggle = { change(opts.copy(faceEnhance = !opts.faceEnhance)) },
                            onSettings = { settingsFor = "enhancer" },
                        )
                    }
                }
            }

            if (opts.faceAnimate && (!hasTarget || imageTarget)) {
                PreviewPane(
                    label = stringResource(R.string.swap_pane_driver),
                    height = 64.dp,
                    bitmap = null,
                    placeholder = if (hasDriver) (driverName ?: stringResource(R.string.swap_driver_picked))
                    else stringResource(R.string.swap_driver_add),
                    onClick = if (idle && !hasDriver) onPickDriver else null,
                    actionIcon = if (hasDriver) null else Icons.Default.Add,
                ) {
                    if (hasDriver) {
                        IconButton(
                            onClick = onPickDriver,
                            enabled = idle,
                            modifier = Modifier.testTag("pick_driver_button"),
                        ) {
                            Icon(
                                Icons.Default.Add,
                                stringResource(R.string.swap_choose_another_driver),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        IconButton(
                            onClick = onClearDriver,
                            enabled = idle,
                            modifier = Modifier.testTag("clear_driver_button"),
                        ) {
                            Icon(
                                Icons.Default.Delete,
                                stringResource(R.string.swap_remove_driver),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            if (opts.lipSync) {
                PreviewPane(
                    label = stringResource(R.string.swap_pane_voice),
                    height = 64.dp,
                    bitmap = null,
                    placeholder = if (hasVoice) (voiceName ?: stringResource(R.string.swap_voice_picked))
                    else stringResource(R.string.swap_voice_add),
                    onClick = if (idle && !hasVoice && !recordingVoice) onPickVoice else null,
                    actionIcon = if (hasVoice) null else Icons.Default.Add,
                ) {
                    IconButton(
                        onClick = onToggleRecordVoice,
                        enabled = idle,
                        modifier = Modifier.testTag("record_voice_button"),
                    ) {
                        Icon(
                            painterResource(
                                if (recordingVoice) R.drawable.ic_stop else R.drawable.ic_mic
                            ),
                            stringResource(
                                if (recordingVoice) R.string.swap_voice_stop
                                else R.string.swap_voice_record
                            ),
                            Modifier.size(20.dp),
                            tint = if (recordingVoice) MaterialTheme.colorScheme.error
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    if (hasVoice) {
                        IconButton(
                            onClick = onPickVoice,
                            enabled = idle,
                            modifier = Modifier.testTag("pick_voice_button"),
                        ) {
                            Icon(
                                Icons.Default.Add,
                                stringResource(R.string.swap_choose_another_voice),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        IconButton(
                            onClick = onClearVoice,
                            enabled = idle,
                            modifier = Modifier.testTag("clear_voice_button"),
                        ) {
                            Icon(
                                Icons.Default.Delete,
                                stringResource(R.string.swap_remove_voice),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            if (opts.lipSync && hasVoice && voiceDurationMs > 0) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    IconButton(
                        onClick = onVoicePlayPause,
                        enabled = idle,
                        modifier = Modifier.testTag("voice_play_pause_button"),
                    ) {
                        if (voicePlaying) {
                            val pauseTint = MaterialTheme.colorScheme.onSurfaceVariant
                            Canvas(Modifier.size(16.dp)) {
                                val bar = 4.dp.toPx()
                                val gap = 3.dp.toPx()
                                val bottom = size.height
                                drawRoundRect(
                                    color = pauseTint,
                                    topLeft = Offset(0f, 0f),
                                    size = Size(bar, bottom),
                                    cornerRadius = CornerRadius(1.dp.toPx()),
                                )
                                drawRoundRect(
                                    color = pauseTint,
                                    topLeft = Offset(bar + gap, 0f),
                                    size = Size(bar, bottom),
                                    cornerRadius = CornerRadius(1.dp.toPx()),
                                )
                            }
                        } else {
                            Icon(
                                Icons.Default.PlayArrow,
                                stringResource(R.string.swap_voice_play),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    Slider(
                        value = voicePosMs.coerceIn(0f, voiceDurationMs.toFloat()),
                        onValueChange = onVoiceSeek,
                        valueRange = 0f..voiceDurationMs.toFloat(),
                        enabled = idle,
                        modifier = Modifier.weight(1f),
                    )
                    Text(
                        "${fmt(voicePosMs)} / ${fmt(voiceDurationMs.toFloat())}",
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                        modifier = Modifier.padding(start = 8.dp),
                    )
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Caption(stringResource(R.string.swap_voice_trim), Modifier.weight(1f))
                    Text(
                        "${fmt(voiceTrimStartMs)} – ${fmt(voiceTrimEndMs)}",
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                }
                RangeSlider(
                    value = voiceTrimStartMs..voiceTrimEndMs,
                    onValueChange = { r ->
                        onVoiceTrimChange(r.start, maxOf(r.endInclusive, r.start + 333f))
                    },
                    valueRange = 0f..voiceDurationMs.toFloat(),
                    enabled = idle,
                )
                Text(
                    stringResource(R.string.swap_voice_trim_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            val sourceBox = 104.dp
            if (opts.swapsFace) {
                Box(Modifier.fillMaxWidth()) {
                    PreviewPane(
                        label = stringResource(R.string.swap_source_face),
                        height = if (hasSource) sourceBox else paneHeight,
                        bitmap = sourceThumb,
                        placeholder = stringResource(R.string.swap_source_pick),
                        onClick = if (idle) onPickSource else null,
                        actionIcon = if (hasSource) null else Icons.Default.Add,
                        zoom = null,
                        modifier = Modifier.testTag("swap_source_pane"),
                    ) {
                        IconButton(
                            onClick = onOpenFaces,
                            modifier = Modifier.testTag("swap_open_faces"),
                        ) {
                            Icon(
                                painterResource(R.drawable.ic_faces),
                                stringResource(R.string.faces_open),
                                Modifier.size(18.dp),
                            )
                        }
                        if (hasSource && idle) {
                            IconButton(
                                onClick = onSaveSource,
                                modifier = Modifier.testTag("swap_save_source"),
                            ) {
                                Icon(
                                    painterResource(
                                        if (sourceSaved) R.drawable.ic_saved_face
                                        else R.drawable.ic_save_face
                                    ),
                                    stringResource(
                                        if (sourceSaved) R.string.faces_unsave
                                        else R.string.faces_save
                                    ),
                                    Modifier.size(18.dp),
                                    tint = if (sourceSaved) MaterialTheme.colorScheme.primary
                                    else LocalContentColor.current,
                                )
                            }
                        }
                        if (idle) {
                            IconButton(
                                onClick = onCaptureSource,
                                modifier = Modifier.testTag("swap_capture_source"),
                            ) {
                                Icon(
                                    painterResource(R.drawable.ic_photo_camera),
                                    stringResource(R.string.swap_capture_source),
                                    Modifier.size(18.dp),
                                )
                            }
                        }
                        if (hasSource && idle) {
                            IconButton(
                                onClick = onClearSource,
                                modifier = Modifier.testTag("swap_clear_source"),
                            ) {
                                Icon(
                                    Icons.Default.Delete,
                                    stringResource(R.string.swap_remove_source),
                                    Modifier.size(18.dp),
                                )
                            }
                        }
                    }
                }
            }

            if (opts.swapsFace) {
                SourceRow(
                    thumbs = sourceThumbs,
                    active = activeSource,
                    keepOriginalBrush = keepOriginalBrush,
                    onSelect = onSelectSource,
                    onKeepOriginal = if (assignMode) onKeepOriginal else null,
                    enabled = idle,
                )
            }

            if (opts.swapsFace && hasTarget && sourceThumbs.isNotEmpty()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(
                            stringResource(R.string.live_assign_title),
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        Text(
                            stringResource(
                                if (assignMode) R.string.swap_assign_on
                                else R.string.swap_assign_off
                            ),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    if (assignMode && personAssignments.isNotEmpty()) {
                        TextButton(
                            onClick = onClearAssignments,
                            enabled = idle,
                            modifier = Modifier.testTag("swap_assign_clear_button"),
                        ) {
                            Text(stringResource(R.string.live_assign_clear))
                        }
                    }
                    Switch(
                        checked = assignMode,
                        onCheckedChange = { onToggleAssignMode() },
                        enabled = idle,
                        modifier = Modifier.testTag("swap_assign_switch"),
                    )
                }
                if (assignMode) {
                    Text(
                        stringResource(
                            if (personThumbs.isEmpty()) R.string.swap_assign_no_people
                            else R.string.swap_assign_hint
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Row(
                        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        personThumbs.forEachIndexed { index, thumb ->
                            val label = stringResource(R.string.swap_assign_person, index + 1)
                            Column(
                                Modifier
                                    .width(72.dp)
                                    .clickable(enabled = idle) { onSelectPerson(index) }
                                    .testTag("swap_person_tile_$index"),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Box {
                                    Image(
                                        thumb.asImageBitmap(),
                                        contentDescription = label,
                                        modifier = Modifier
                                            .size(62.dp)
                                            .clip(CircleShape)
                                            .border(
                                                BorderStroke(
                                                    if (index == selectedPerson) 3.dp else 1.dp,
                                                    if (index == selectedPerson) FfRed
                                                    else MaterialTheme.colorScheme.outlineVariant,
                                                ),
                                                CircleShape,
                                            ),
                                        contentScale = ContentScale.Crop,
                                    )
                                    personAssignments[index]?.let { slot ->
                                        Text(
                                            if (slot < 0) {
                                                stringResource(R.string.swap_assign_badge_keep)
                                            } else {
                                                stringResource(R.string.swap_assign_badge, slot + 1)
                                            },
                                            color = Color.White,
                                            fontSize = 9.sp,
                                            modifier = Modifier
                                                .align(Alignment.BottomEnd)
                                                .background(FfRed, CircleShape)
                                                .padding(horizontal = 5.dp, vertical = 1.dp),
                                        )
                                    }
                                }
                                Text(
                                    label,
                                    fontSize = 10.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    color = if (index == selectedPerson) {
                                        MaterialTheme.colorScheme.onSurface
                                    } else {
                                        MaterialTheme.colorScheme.onSurfaceVariant
                                    },
                                )
                            }
                        }
                    }
                }
            }

            val portrait = targetAspect < 1f
            val panes: @Composable (Modifier) -> Unit = { paneModifier ->
                PreviewPane(
                    label = when {
                        !hasTarget -> stringResource(R.string.swap_pane_target)
                        portrait || preview.timeLabel.isEmpty() ->
                            stringResource(R.string.swap_pane_original)
                        else -> stringResource(R.string.swap_pane_original_at, preview.timeLabel)
                    },
                    height = paneHeight,
                    bitmap = preview.original,
                    placeholder = stringResource(
                        when {
                            run.preparing -> R.string.swap_reading_video
                            hasTarget -> R.string.swap_seeking
                            else -> R.string.swap_add_target
                        }
                    ),
                    modifier = paneModifier.testTag("swap_target_pane"),
                    onClick = if (idle && !hasTarget) onPickTarget else null,
                    actionIcon = if (hasTarget) null else Icons.Default.Add,
                    zoom = zoom,
                    faceBoxes = if (lipPickMode) preview.faceBoxes else null,
                    lipReferenceBoxes = preview.lipReferenceBoxes,
                    onPickFace = if (showFaceBoxes && idle && lipPickMode) onPickLipFace else null,
                    onPickMiss = if (showFaceBoxes && idle && lipPickMode) onPickLipMiss else null,
                ) {
                    if (!hasTarget) {
                        IconButton(
                            onClick = onCapturePhoto,
                            enabled = idle,
                            modifier = Modifier.testTag("swap_capture_photo"),
                        ) {
                            Icon(
                                painterResource(R.drawable.ic_photo_camera),
                                stringResource(R.string.swap_capture_photo),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        IconButton(
                            onClick = onCaptureVideo,
                            enabled = idle,
                            modifier = Modifier.testTag("swap_capture_video"),
                        ) {
                            Icon(
                                painterResource(R.drawable.ic_videocam),
                                stringResource(R.string.swap_capture_video),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    if (hasTarget) {
                        val lipCount = preview.lipReferenceBoxes.size
                        Box {
                            IconButton(
                                onClick = onToggleLipPickMode,
                                enabled = idle,
                                modifier = Modifier.testTag("swap_lips_pick_button"),
                            ) {
                                Icon(
                                    painterResource(R.drawable.ic_lips),
                                    stringResource(R.string.swap_lips_pick),
                                    Modifier.size(20.dp),
                                    tint = if (lipPickMode || lipCount > 0) Color(0xFF22C55E)
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            if (lipCount > 0) {
                                Text(
                                    "$lipCount",
                                    color = Color.White,
                                    fontSize = 9.sp,
                                    modifier = Modifier
                                        .align(Alignment.BottomEnd)
                                        .background(FfRed, CircleShape)
                                        .padding(horizontal = 5.dp, vertical = 1.dp),
                                )
                            }
                        }
                        IconButton(
                            onClick = onPickTarget,
                            enabled = idle,
                            modifier = Modifier.testTag("swap_pick_another_target"),
                        ) {
                            Icon(
                                Icons.Default.Add,
                                stringResource(R.string.swap_choose_another_target),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        IconButton(
                            onClick = onClearTarget,
                            enabled = idle,
                            modifier = Modifier.testTag("swap_clear_target"),
                        ) {
                            Icon(
                                Icons.Default.Delete,
                                stringResource(R.string.swap_remove_target),
                                Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }

                if (sourceReady && hasTarget) {
                    PreviewPane(
                        label = stringResource(
                            if (opts.swapsFace) R.string.swap_pane_swapped
                            else R.string.swap_pane_result
                        ),
                        height = paneHeight,
                        bitmap = preview.swapped,
                        placeholder = when {
                            preview.note != null -> preview.note
                            preview.busy && !preview.warm -> stringResource(R.string.swap_loading_models)
                            preview.busy -> stringResource(R.string.swap_swapping_frame)
                            !sourceReady -> stringResource(R.string.swap_pick_a_source)
                            else -> stringResource(R.string.swap_preparing_preview)
                        },
                        modifier = paneModifier.testTag("swap_result_pane"),
                        zoom = zoom,
                    ) {
                        if (!preview.busy && preview.swapped != null) {
                            IconButton(
                                onClick = onSavePreviewFrame,
                                enabled = idle,
                                modifier = Modifier.testTag("swap_save_preview_frame"),
                            ) {
                                Icon(
                                    IconDownload,
                                    stringResource(R.string.out_save_frame),
                                    Modifier.size(18.dp),
                                )
                            }
                        }
                        if (preview.busy) {
                            CircularProgressIndicator(
                                Modifier.size(18.dp),
                                strokeWidth = 2.dp,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            if (portrait) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    panes(Modifier.weight(1f))
                }
            } else {
                panes(Modifier)
            }

            if (!preview.detectionNotice.isNullOrBlank()) {
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    modifier = Modifier.testTag("swap_detection_notice"),
                ) {
                    Text(
                        text = stringResource(R.string.swap_detection_notice, preview.detectionNotice),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    )
                }
            }

            if (durationMs > 0) {
                Column {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Caption(stringResource(R.string.swap_clip), Modifier.weight(1f))
                        Text(
                            "${fmt(trimStartMs)} – ${fmt(trimEndMs)}",
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                    RangeSlider(
                        value = trimStartMs..trimEndMs,
                        onValueChange = { r ->
                            val edge = if (r.start != trimStartMs) TrimEdge.Start else TrimEdge.End
                            onTrimChange(r.start, maxOf(r.endInclusive, r.start + 333f), edge)
                        },
                        valueRange = 0f..durationMs.toFloat(),
                        enabled = idle,
                    )
                    val effFps = if (opts.outputFps in 1..inputFps) opts.outputFps else inputFps
                    val estFrames = ((trimEndMs - trimStartMs) / 1000f * effFps).roundToInt()
                    Text(
                        stringResource(
                            R.string.swap_clip_summary,
                            estFrames,
                            fmt(durationMs.toFloat()),
                            effFps,
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    Spacer(Modifier.height(6.dp))
                    var outputOpen by rememberSaveable { mutableStateOf(false) }
                    val srcShort = minOf(targetW, targetH)
                    val srcName = if (srcShort > 0) {
                        stringResource(R.string.swap_size_source_at, srcShort)
                    } else {
                        stringResource(R.string.swap_size_source)
                    }
                    val sizeLabel = if (opts.outputMaxShortEdge > 0) {
                        "${opts.outputMaxShortEdge}p"
                    } else {
                        srcName
                    }
                    val rateLabel = if (opts.outputFps in 1..inputFps) {
                        opts.outputFps.toString()
                    } else {
                        stringResource(R.string.swap_rate_same, inputFps)
                    }
                    Accordion(
                        stringResource(R.string.swap_output_settings),
                        stringResource(R.string.swap_output_summary, sizeLabel, rateLabel),
                        outputOpen,
                        { outputOpen = !outputOpen },
                    ) {
                        val sizes = listOf(480, 720, 1080).filter { it < srcShort }
                            .map { it to "${it}p" } + listOf(0 to srcName)
                        if (sizes.size > 1) {
                            OptionSteps(
                                stringResource(R.string.swap_output_size),
                                sizes,
                                if (opts.outputMaxShortEdge in 1 until srcShort) opts.outputMaxShortEdge else 0,
                                { onOptsChange(opts.copy(outputMaxShortEdge = it)) },
                                hint = if (opts.outputMaxShortEdge in 1 until srcShort) {
                                    stringResource(R.string.swap_size_hint_smaller)
                                } else if (targetW > 0 && targetH > 0) {
                                    stringResource(R.string.swap_size_hint_source_dims, targetW, targetH)
                                } else {
                                    stringResource(R.string.swap_size_hint_source)
                                },
                                enabled = idle,
                            )
                        }

                        val rates = listOf(5, 10, 15, 24, 30, 60).filter { it < inputFps }
                            .map { it to "$it" } +
                            listOf(0 to stringResource(R.string.swap_rate_same, inputFps))
                        if (rates.size > 1) {
                            Spacer(Modifier.height(6.dp))
                            OptionSteps(
                                stringResource(R.string.swap_frame_rate),
                                rates,
                                if (opts.outputFps in 1..inputFps) opts.outputFps else 0,
                                { onOptsChange(opts.copy(outputFps = it)) },
                                hint = if (opts.outputFps == 0 || opts.outputFps >= inputFps) {
                                    stringResource(R.string.swap_rate_hint_every)
                                } else {
                                    stringResource(R.string.swap_rate_hint_drop)
                                },
                                enabled = idle,
                            )
                        }
                    }
                }
            }

            if (!imageTarget || photoMakesVideo) {
                Button(
                    onClick = if (run.busy) onCancel else onSwap,
                    enabled = run.busy || (
                        idle && sourceReady && hasTarget &&
                            (!opts.lipSync || hasVoice) &&
                            (!(opts.faceAnimate && imageTarget) || hasDriver)
                        ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .reportOnScreen { actionOnScreen = it }
                        .testTag(if (run.busy) "swap_cancel_button" else "swap_action_button"),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Text(
                        stringResource(
                            if (run.busy) R.string.swap_cancel
                            else if (batch.size > 1 && !photoMakesVideo) R.string.swap_action_batch
                            else if (opts.swapsFace) R.string.swap_action
                            else R.string.swap_action_run,
                            batch.size,
                        ),
                        fontSize = 16.sp,
                    )
                }
            }

            if (photoMakesVideo && idle) {
                Text(
                    stringResource(R.string.swap_photo_video_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            if (opts.swapsFace && hasSource && hasTarget && !imageTarget && idle) {
                val queued = batch.size > 1
                FilledTonalButton(
                    onClick = onLivePlay,
                    enabled = !queued,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("live_play_button"),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Icon(Icons.Default.PlayArrow, null, Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(stringResource(R.string.player_action))
                }
                if (queued) {
                    Text(
                        stringResource(R.string.player_batch_hint),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            if (hasTarget && !imageTarget && idle) {
                FilledTonalButton(
                    onClick = onAddToBatch,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("add_batch_button"),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Icon(Icons.Default.Add, null, Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(
                        stringResource(
                            if (batch.size > 1) R.string.swap_batch_add_more
                            else R.string.swap_batch_add
                        )
                    )
                }
            }

            if (batch.isNotEmpty()) {
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(vertical = 4.dp)) {
                        Row(
                            Modifier
                                .fillMaxWidth()
                                .clickable(enabled = idle) { onBatchAutoSave(!batchAutoSave) }
                                .padding(start = 6.dp, end = 14.dp, top = 2.dp, bottom = 2.dp)
                                .testTag("batch_autosave_row"),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Checkbox(
                                checked = batchAutoSave,
                                onCheckedChange = { onBatchAutoSave(it) },
                                enabled = idle,
                            )
                            Text(
                                stringResource(R.string.batch_autosave),
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                        batch.forEachIndexed { i, item ->
                            if (i > 0) {
                                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                            }
                            Row(
                                Modifier
                                    .fillMaxWidth()
                                    .clickable(enabled = idle && item.output != null) {
                                        onOpenBatchOutput(i)
                                    }
                                    .padding(horizontal = 14.dp, vertical = 8.dp)
                                    .testTag("batch_item_row_$i"),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                if (item.thumb != null) {
                                    Image(
                                        item.thumb.asImageBitmap(),
                                        null,
                                        Modifier
                                            .size(44.dp, 30.dp)
                                            .clip(RoundedCornerShape(4.dp)),
                                        contentScale = ContentScale.Crop,
                                    )
                                    Spacer(Modifier.width(10.dp))
                                }
                                Column(Modifier.weight(1f)) {
                                    Text(
                                        item.name,
                                        style = MaterialTheme.typography.bodySmall,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                    item.detail?.let { detail ->
                                        Text(
                                            detail,
                                            style = MaterialTheme.typography.bodySmall,
                                            fontSize = 10.sp,
                                            maxLines = 2,
                                            overflow = TextOverflow.Ellipsis,
                                            color = MaterialTheme.colorScheme.error,
                                        )
                                    }
                                }
                                Text(
                                    stringResource(
                                        when (item.state) {
                                            BatchState.Waiting -> R.string.batch_waiting
                                            BatchState.Running -> R.string.batch_running
                                            BatchState.Done -> R.string.batch_done
                                            BatchState.Failed -> R.string.batch_failed
                                            BatchState.Skipped -> R.string.batch_skipped
                                        }
                                    ),
                                    style = MaterialTheme.typography.bodySmall,
                                    fontSize = 10.sp,
                                    fontFamily = FontFamily.Monospace,
                                    color = when (item.state) {
                                        BatchState.Done -> FfRed
                                        BatchState.Failed -> MaterialTheme.colorScheme.error
                                        else -> MaterialTheme.colorScheme.onSurfaceVariant
                                    },
                                )
                                if (idle) {
                                    IconButton(
                                        onClick = { onRemoveFromBatch(i) },
                                        modifier = Modifier.testTag("batch_remove_$i"),
                                    ) {
                                        Icon(
                                            Icons.Default.Delete,
                                            stringResource(R.string.batch_remove),
                                            Modifier.size(18.dp),
                                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (run.busy || run.progress > 0f) {
                LinearProgressIndicator(
                    progress = { run.progress.coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth(),
                )
                if (run.framesTotal > 0) {
                    val fps = if (run.elapsedS > 0) run.framesDone / run.elapsedS else 0.0
                    val eta = if (fps > 0) (run.framesTotal - run.framesDone) / fps else 0.0
                    Text(
                        stringResource(
                            R.string.swap_progress,
                            run.framesDone,
                            run.framesTotal,
                            "%.1f".format(fps),
                            eta.toInt(),
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            if (status.isNotEmpty()) {
                Text(status, style = MaterialTheme.typography.bodyMedium)
                if (statusIsError) {
                    TextButton(
                        onClick = onShareLog,
                        modifier = Modifier.testTag("share_bug_report_button"),
                    ) {
                        Text(stringResource(R.string.swap_share_bug_report))
                    }
                }
            }

            if (outputFile != null) {
                val doneIx = batch.indices.filter { batch[it].output != null }
                val cur = doneIx.indexOfFirst { batch[it].output == outputFile }
                var drag by remember(outputFile) { mutableStateOf(0f) }
                Box(
                    Modifier.pointerInput(doneIx.size, cur) {
                        if (doneIx.size < 2 || cur < 0) return@pointerInput
                        detectHorizontalDragGestures(
                            onDragEnd = {
                                val step = if (drag < -60f) 1 else if (drag > 60f) -1 else 0
                                drag = 0f
                                if (step != 0) doneIx.getOrNull(cur + step)?.let(onOpenBatchOutput)
                            },
                            onDragCancel = { drag = 0f },
                        ) { change, amount ->
                            drag += amount
                            change.consume()
                        }
                    }
                ) {
                    OutputPane(
                        file = outputFile,
                        height = paneHeight,
                        onSaveFrame = onSaveFrame,
                        partial = outputPartial,
                        enabled = idle,
                    )
                }
                if (doneIx.size > 1 && cur >= 0) {
                    Text(
                        stringResource(R.string.batch_output_of, cur + 1, doneIx.size),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.fillMaxWidth(),
                        textAlign = TextAlign.Center,
                    )
                }
            }

            if (hasOutput) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (outputAutoSaved) {
                        Text(
                            stringResource(R.string.swap_autosaved_to_gallery),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.weight(1f),
                        )
                    } else {
                        Button(
                            onClick = onSave,
                            enabled = idle,
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = 48.dp)
                                .testTag("save_output_button"),
                            shape = RoundedCornerShape(14.dp),
                        ) {
                            Text(
                                stringResource(
                                    if (saved) R.string.swap_saved_to_gallery
                                    else R.string.swap_save_to_gallery
                                )
                            )
                        }
                    }
                    OutlinedButton(
                        onClick = onShare,
                        enabled = idle,
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .testTag("share_output_button"),
                        shape = RoundedCornerShape(14.dp),
                    ) {
                        Text(stringResource(R.string.swap_share))
                    }
                    if (outputFile != null) {
                        OutlinedButton(
                            onClick = { confirmDeleteOutput = true },
                            enabled = idle,
                            modifier = Modifier
                                .heightIn(min = 48.dp)
                                .testTag("delete_output_button"),
                            shape = RoundedCornerShape(14.dp),
                        ) {
                            Icon(
                                Icons.Default.Delete,
                                stringResource(R.string.out_delete),
                                Modifier.size(18.dp),
                            )
                        }
                    }
                }
                if (savedPath != null) {
                    Text(
                        savedPath,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            var logOpen by rememberSaveable { mutableStateOf(true) }
            if (log.isNotEmpty()) {
                LogBox(log, logOpen, { logOpen = !logOpen })
            }

            Spacer(Modifier.height(8.dp))
        }

        if ((!imageTarget || photoMakesVideo) && !actionOnScreen) {
            Surface(
                Modifier.align(Alignment.BottomCenter).fillMaxWidth(),
                tonalElevation = 3.dp,
                shadowElevation = 8.dp,
            ) {
                Button(
                    onClick = if (run.busy) onCancel else onSwap,
                    enabled = run.busy || (
                        idle && sourceReady && hasTarget &&
                            (!opts.lipSync || hasVoice) &&
                            (!(opts.faceAnimate && imageTarget) || hasDriver)
                        ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 10.dp)
                        .height(52.dp)
                        .testTag(if (run.busy) "swap_pinned_cancel_button" else "swap_pinned_action_button"),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Text(
                        stringResource(
                            if (run.busy) R.string.swap_cancel
                            else if (batch.size > 1 && !photoMakesVideo) R.string.swap_action_batch
                            else if (opts.swapsFace) R.string.swap_action
                            else R.string.swap_action_run,
                            batch.size,
                        ),
                        fontSize = 16.sp,
                    )
                }
            }
        }
    }

    if (confirmDeleteOutput) {
        AlertDialog(
            onDismissRequest = { confirmDeleteOutput = false },
            title = { Text(stringResource(R.string.out_delete_title)) },
            text = { Text(stringResource(R.string.out_delete_body)) },
            confirmButton = {
                TextButton({
                    confirmDeleteOutput = false
                    onDeleteOutput()
                }) {
                    Text(stringResource(R.string.common_delete))
                }
            },
            dismissButton = {
                TextButton({ confirmDeleteOutput = false }) {
                    Text(stringResource(R.string.common_cancel))
                }
            },
        )
    }

    val sheet = settingsFor
    if (sheet != null) {
        AlertDialog(
            onDismissRequest = { settingsFor = null },
            confirmButton = {
                TextButton({ settingsFor = null }) { Text(stringResource(R.string.swap_close)) }
            },
            title = {
                Text(
                    stringResource(
                        when (sheet) {
                            "enhancer" -> R.string.swap_proc_enhancer
                            "lipsync" -> R.string.swap_proc_lip_syncer
                            "editor" -> R.string.swap_proc_face_editor
                            else -> R.string.swap_proc_swapper
                        }
                    )
                )
            },
            text = {
                Column(
                    Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    when (sheet) {
                        "enhancer" -> {
                            OptionSlider(
                                stringResource(R.string.opt_blend),
                                opts.enhanceBlend,
                                { onOptsChange(opts.copy(enhanceBlend = it)) },
                                hint = when {
                                    opts.enhanceBlend >= 0.95f -> stringResource(R.string.opt_blend_hint_full)
                                    opts.enhanceBlend <= 0.05f -> stringResource(R.string.opt_blend_hint_none)
                                    else -> stringResource(R.string.opt_blend_hint_mixed)
                                },
                            )
                            Text(
                                stringResource(R.string.opt_enhancer_note, opts.pixelBoostLabel),
                                style = MaterialTheme.typography.bodySmall,
                                fontSize = 11.sp,
                            )
                        }
                        "editor" -> FaceEditorSliders(opts, onOptsChange)
                        "lipsync" -> {
                            OptionSlider(
                                stringResource(R.string.opt_weight),
                                opts.lipSyncWeight,
                                { onOptsChange(opts.copy(lipSyncWeight = it)) },
                                hint = stringResource(R.string.opt_lip_sync_weight_hint),
                            )
                        }
                        else -> {
                            FaceSwapperCard(
                                opts,
                                onOptsChange,
                                openCard == "swapper",
                                { onToggleCard("swapper") },
                                hyperswap1bAvailable = hasHyperswap1b,
                                hyperswap1cAvailable = hasHyperswap1c,
                                inswapperAvailable = hasInswapper,
                            )
                            FaceMaskerCard(
                                opts,
                                onOptsChange,
                                openCard == "masker",
                                { onToggleCard("masker") },
                            )
                            FaceDetectorCard(
                                opts,
                                onOptsChange,
                                openCard == "detector",
                                { onToggleCard("detector") },
                            )
                            if (opts != SwapOptions()) {
                                TextButton(
                                    onClick = { onOptsChange(SwapOptions()) },
                                    modifier = Modifier.align(Alignment.End),
                                ) { Text(stringResource(R.string.swap_reset_defaults)) }
                            }
                        }
                    }
                }
            },
        )
    }
}

@Composable
private fun FaceEditorSliders(opts: SwapOptions, onOptsChange: (SwapOptions) -> Unit) {
    val groups = listOf(
        R.string.opt_edit_group_eyes to listOf(
            "eyebrow_direction" to R.string.opt_edit_eyebrow_direction,
            "eye_gaze_horizontal" to R.string.opt_edit_eye_gaze_horizontal,
            "eye_gaze_vertical" to R.string.opt_edit_eye_gaze_vertical,
            "eye_open_ratio" to R.string.opt_edit_eye_open_ratio,
        ),
        R.string.opt_edit_group_mouth to listOf(
            "mouth_smile" to R.string.opt_edit_mouth_smile,
            "lip_open_ratio" to R.string.opt_edit_lip_open_ratio,
            "mouth_grim" to R.string.opt_edit_mouth_grim,
            "mouth_pout" to R.string.opt_edit_mouth_pout,
            "mouth_purse" to R.string.opt_edit_mouth_purse,
            "mouth_position_horizontal" to R.string.opt_edit_mouth_position_horizontal,
            "mouth_position_vertical" to R.string.opt_edit_mouth_position_vertical,
        ),
        R.string.opt_edit_group_head to listOf(
            "head_pitch" to R.string.opt_edit_head_pitch,
            "head_yaw" to R.string.opt_edit_head_yaw,
            "head_roll" to R.string.opt_edit_head_roll,
        ),
    )
    for ((title, sliders) in groups) {
        Text(
            stringResource(title),
            style = MaterialTheme.typography.titleSmall,
            modifier = Modifier.padding(top = 4.dp),
        )
        val mouth = title == R.string.opt_edit_group_mouth
        if (mouth && opts.lipSync) {
            Text(
                stringResource(R.string.opt_edit_mouth_lipsync),
                style = MaterialTheme.typography.bodySmall,
                fontSize = 11.sp,
            )
        }
        for ((key, label) in sliders) {
            val i = SwapOptions.EDITOR_SLIDERS.indexOf(key)
            OptionSlider(
                stringResource(label),
                opts.editor[i],
                { v ->
                    onOptsChange(
                        opts.copy(editor = opts.editor.toMutableList().also { it[i] = v })
                    )
                },
                range = -1f..1f,
                format = { "%+.2f".format(it) },
                enabled = !(mouth && opts.lipSync),
            )
        }
    }
    Text(
        stringResource(R.string.opt_edit_note),
        style = MaterialTheme.typography.bodySmall,
        fontSize = 11.sp,
    )
    if (opts.editor.any { it != 0f }) {
        TextButton(onClick = { onOptsChange(opts.copy(editor = SwapOptions().editor)) }) {
            Text(stringResource(R.string.opt_edit_reset))
        }
    }
}
