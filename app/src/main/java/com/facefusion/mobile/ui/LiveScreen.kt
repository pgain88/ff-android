package com.facefusion.mobile.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Info
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.facefusion.mobile.R
import kotlinx.coroutines.delay

/**
 * Maps a tap in the Live feed surface coordinates to display bitmap coordinates,
 * reversing ContentScale.Crop and horizontal mirroring.
 */
internal fun liveTapToFrame(
    x: Float,
    y: Float,
    boxW: Float,
    boxH: Float,
    frameW: Float,
    frameH: Float,
    mirror: Boolean,
): Pair<Float, Float> {
    if (frameW <= 0f || frameH <= 0f) return 0f to 0f
    val s = maxOf(boxW / frameW, boxH / frameH)
    val ox = (boxW - frameW * s) / 2f
    val oy = (boxH - frameH * s) / 2f
    var bx = (x - ox) / s
    val by = (y - oy) / s
    if (mirror) bx = frameW - bx
    return bx.coerceIn(0f, frameW) to by.coerceIn(0f, frameH)
}

@Composable
fun LiveScreen(
    sourceThumb: Bitmap?,
    sourceThumbs: List<Bitmap> = emptyList(),
    sourceCount: Int = 0,
    activeSource: Int = 0,
    onSelectSource: (Int) -> Unit = {},
    onPickSource: () -> Unit,
    onClearSource: () -> Unit,
    onCaptureSource: () -> Unit,
    onSaveSource: () -> Unit = {},
    sourceSaved: Boolean = false,
    onOpenFaces: () -> Unit = {},
    frame: Bitmap?,
    running: Boolean,
    onToggleRun: () -> Unit,
    fps: Double,
    faces: Int,
    useMySettings: Boolean,
    onUseMySettings: (Boolean) -> Unit,
    note: String?,
    frontCamera: Boolean = true,
    onSwitchCamera: () -> Unit = {},
    mirror: Boolean = true,
    onToggleMirror: () -> Unit = {},
    recording: Boolean = false,
    microphone: Boolean = false,
    finalizing: Boolean = false,
    onMicrophoneChange: (Boolean) -> Unit = {},
    largestOnly: Boolean = false,
    onLargestOnlyChange: (Boolean) -> Unit = {},
    swapEnabled: Boolean = true,
    onToggleSwapEnabled: () -> Unit = {},
    assignMode: Boolean = false,
    onEnterFullscreen: () -> Unit = {},
    personThumbs: List<Bitmap> = emptyList(),
    selectedPerson: Int = -1,
    onSelectPerson: (Int) -> Unit = {},
    keepOriginalBrush: Boolean = false,
    onKeepOriginal: () -> Unit = {},
    onToggleAssignMode: () -> Unit = {},
    onAssignFace: (Float, Float) -> Unit = { _, _ -> },
    assignBox: FloatArray? = null,
    assignNonce: Int = 0,
    assignCount: Int = 0,
    selectionBox: FloatArray? = null,
    onClearAssignments: () -> Unit = {},
    onToggleRecord: () -> Unit = {},
) {
    var actionOnScreen by remember { mutableStateOf(true) }

    Box(Modifier.fillMaxSize()) {
        Column(
            Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                stringResource(R.string.live_title),
                style = MaterialTheme.typography.titleMedium,
            )

            val sourceBox = 148.dp
            val sourceZoom = remember { ZoomState() }
            Box(Modifier.fillMaxWidth()) {
                PreviewPane(
                    label = stringResource(R.string.swap_source_face),
                    height = if (sourceThumb != null) sourceBox else 220.dp,
                    bitmap = sourceThumb,
                    placeholder = stringResource(R.string.swap_source_pick),
                    onClick = if (!running) onPickSource else null,
                    actionIcon = if (sourceThumb != null) null else Icons.Default.Add,
                    zoom = sourceZoom,
                ) {
                    IconButton(
                        onClick = onOpenFaces,
                        modifier = Modifier.testTag("live_open_faces"),
                    ) {
                        Icon(
                            painterResource(R.drawable.ic_faces),
                            contentDescription = stringResource(R.string.faces_open),
                            modifier = Modifier.size(18.dp),
                        )
                    }
                    if (sourceThumb != null && !running) {
                        IconButton(
                            onClick = onSaveSource,
                            modifier = Modifier.testTag("live_save_source"),
                        ) {
                            Icon(
                                painterResource(
                                    if (sourceSaved) R.drawable.ic_saved_face
                                    else R.drawable.ic_save_face
                                ),
                                contentDescription = stringResource(
                                    if (sourceSaved) R.string.faces_unsave
                                    else R.string.faces_save
                                ),
                                modifier = Modifier.size(18.dp),
                                tint = if (sourceSaved) MaterialTheme.colorScheme.primary
                                else LocalContentColor.current,
                            )
                        }
                    }
                    if (!running) {
                        IconButton(
                            onClick = onCaptureSource,
                            modifier = Modifier.testTag("live_capture_source"),
                        ) {
                            Icon(
                                painterResource(R.drawable.ic_photo_camera),
                                contentDescription = stringResource(R.string.swap_capture_source),
                                modifier = Modifier.size(18.dp),
                            )
                        }
                    }
                    if (sourceThumb != null && !running) {
                        IconButton(
                            onClick = onClearSource,
                            modifier = Modifier.testTag("live_clear_source"),
                        ) {
                            Icon(
                                Icons.Default.Delete,
                                contentDescription = stringResource(R.string.swap_remove_source),
                                modifier = Modifier.size(18.dp),
                            )
                        }
                    }
                }
            }

            Text(
                if (running) stringResource(R.string.live_stop_to_change)
                else stringResource(R.string.live_source_hint),
                style = MaterialTheme.typography.bodySmall,
                fontSize = 11.sp,
            )

            SourceRow(
                thumbs = sourceThumbs,
                active = activeSource,
                keepOriginalBrush = keepOriginalBrush,
                onSelect = onSelectSource,
                onKeepOriginal = if (assignMode) onKeepOriginal else null,
                enabled = !finalizing,
            )

            if (assignMode && personThumbs.isNotEmpty()) {
                Text(
                    stringResource(R.string.live_detected_faces),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                DetectedFaceRow(
                    thumbs = personThumbs,
                    selected = selectedPerson,
                    onSelect = onSelectPerson,
                    enabled = running && !recording && !finalizing,
                )
            }

            val raw = frame?.let { it.width.toFloat() / it.height } ?: (3f / 4f)
            val fw = (frame?.width ?: 0).toFloat()
            val fh = (frame?.height ?: 0).toFloat()
            var assignFade by remember { mutableStateOf(false) }
            LaunchedEffect(assignNonce) {
                if (assignNonce > 0) {
                    assignFade = true
                    delay(1500)
                    assignFade = false
                }
            }

            BoxWithConstraints(
                Modifier
                    .fillMaxWidth()
                    .aspectRatio(raw.coerceIn(3f / 4f, 4f / 3f))
                    .clip(RoundedCornerShape(12.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant)
                    .pointerInput(assignMode, running, mirror, fw, fh) {
                        if (assignMode && running && frame != null) {
                            detectTapGestures { off ->
                                val (bx, by) = liveTapToFrame(
                                    off.x, off.y,
                                    size.width.toFloat(), size.height.toFloat(),
                                    fw, fh, mirror,
                                )
                                onAssignFace(bx, by)
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                if (frame != null) {
                    Image(
                        bitmap = frame.asImageBitmap(),
                        contentDescription = stringResource(R.string.live_title),
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .fillMaxSize()
                            .graphicsLayer(scaleX = if (mirror) -1f else 1f),
                    )
                } else {
                    Text(
                        stringResource(
                            when {
                                sourceThumb == null -> R.string.live_pick_source
                                !running -> R.string.live_ready
                                else -> R.string.live_starting
                            }
                        ),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }

                Surface(
                    onClick = onSwitchCamera,
                    color = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f),
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(8.dp)
                        .testTag("live_camera_switch"),
                ) {
                    Text(
                        stringResource(
                            if (frontCamera) R.string.live_lens_front
                            else R.string.live_lens_back
                        ),
                        color = MaterialTheme.colorScheme.onBackground,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    )
                }

                if (frame != null) {
                    IconButton(
                        onClick = onEnterFullscreen,
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(8.dp)
                            .testTag("live_fullscreen_button"),
                        colors = IconButtonDefaults.filledTonalIconButtonColors(),
                    ) {
                        Icon(
                            painterResource(R.drawable.ic_fullscreen),
                            contentDescription = stringResource(R.string.live_fullscreen),
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }

                if (recording) {
                    Surface(
                        color = FfRed,
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier.align(Alignment.BottomStart).padding(8.dp),
                    ) {
                        Text(
                            stringResource(R.string.live_rec_badge),
                            color = Color.White,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        )
                    }
                }

                if (assignFade && assignBox != null && assignBox.size >= 5 && frame != null) {
                    val b = assignBox
                    val label = if (b[4] < 0) stringResource(R.string.assign_keep_original)
                    else stringResource(R.string.live_source_label, b[4].toInt() + 1)
                    Canvas(Modifier.fillMaxSize()) {
                        val fWidth = frame.width.toFloat()
                        val fHeight = frame.height.toFloat()
                        val bw = size.width
                        val bh = size.height
                        val s = maxOf(bw / fWidth, bh / fHeight)
                        val ox = (bw - fWidth * s) / 2f
                        val oy = (bh - fHeight * s) / 2f
                        val l = ox + (if (mirror) fWidth - b[2] else b[0]) * s
                        val r = ox + (if (mirror) fWidth - b[0] else b[2]) * s
                        val t = oy + b[1] * s
                        val bo = oy + b[3] * s
                        drawRect(
                            FfRed,
                            topLeft = Offset(l, t),
                            size = Size(r - l, bo - t),
                            style = Stroke(3.dp.toPx()),
                        )
                        val paint = android.graphics.Paint().apply {
                            color = android.graphics.Color.RED
                            textSize = 13.dp.toPx()
                            isAntiAlias = true
                            typeface = android.graphics.Typeface.DEFAULT_BOLD
                        }
                        drawContext.canvas.nativeCanvas.drawText(
                            label,
                            l + 6.dp.toPx(),
                            if (t - 6.dp.toPx() > 0f) t - 6.dp.toPx() else t + 14.dp.toPx(),
                            paint,
                        )
                    }
                }

                if (selectionBox != null && selectionBox.size >= 5 && frame != null) {
                    val b = selectionBox
                    val label = if (b[4] < 0) stringResource(R.string.assign_keep_original)
                    else stringResource(R.string.live_source_label, b[4].toInt() + 1)
                    Canvas(Modifier.fillMaxSize()) {
                        val fWidth = frame.width.toFloat()
                        val fHeight = frame.height.toFloat()
                        val bw = size.width
                        val bh = size.height
                        val s = maxOf(bw / fWidth, bh / fHeight)
                        val ox = (bw - fWidth * s) / 2f
                        val oy = (bh - fHeight * s) / 2f
                        val l = ox + (if (mirror) fWidth - b[2] else b[0]) * s
                        val r = ox + (if (mirror) fWidth - b[0] else b[2]) * s
                        val t = oy + b[1] * s
                        val bo = oy + b[3] * s
                        drawRect(
                            Color.White,
                            topLeft = Offset(l, t),
                            size = Size(r - l, bo - t),
                            style = Stroke(2.dp.toPx()),
                        )
                        val paint = android.graphics.Paint().apply {
                            color = android.graphics.Color.WHITE
                            textSize = 13.dp.toPx()
                            isAntiAlias = true
                            typeface = android.graphics.Typeface.DEFAULT_BOLD
                        }
                        drawContext.canvas.nativeCanvas.drawText(
                            label,
                            l + 6.dp.toPx(),
                            if (t - 6.dp.toPx() > 0f) t - 6.dp.toPx() else t + 14.dp.toPx(),
                            paint,
                        )
                    }
                }

                if (running) {
                    Surface(
                        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f),
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier.align(Alignment.TopEnd).padding(8.dp),
                    ) {
                        Text(
                            stringResource(
                                R.string.live_stat,
                                "%.1f".format(fps),
                                if (faces > 0) stringResource(R.string.live_faces, faces)
                                else stringResource(R.string.live_no_face),
                            ),
                            color = MaterialTheme.colorScheme.onBackground,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        )
                    }
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.reportOnScreen { actionOnScreen = it },
            ) {
                Button(
                    onClick = onToggleRun,
                    enabled = sourceThumb != null,
                    modifier = Modifier.weight(1f).testTag("live_start_button"),
                ) {
                    Text(stringResource(if (running) R.string.live_stop else R.string.live_start))
                }
                OutlinedButton(
                    onClick = onToggleRecord,
                    enabled = running && !finalizing,
                    modifier = Modifier.weight(1f).testTag("live_record_button"),
                ) {
                    Text(
                        stringResource(
                            if (recording) R.string.live_rec_stop
                            else R.string.live_rec_start
                        ),
                        color = if (recording) FfRed else Color.Unspecified,
                    )
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.live_swap),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        if (swapEnabled) stringResource(R.string.live_swap_on)
                        else stringResource(R.string.live_swap_off),
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                Switch(
                    checked = swapEnabled,
                    onCheckedChange = { onToggleSwapEnabled() },
                    enabled = !finalizing,
                    modifier = Modifier.testTag("live_swap_switch"),
                )
            }

            var showAssignHelp by rememberSaveable { mutableStateOf(false) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.live_assign_title),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        stringResource(
                            if (assignMode) R.string.live_assign_on
                            else R.string.live_assign_off
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        fontSize = 11.sp,
                    )
                }
                IconButton(
                    onClick = { showAssignHelp = true },
                    modifier = Modifier.testTag("live_assign_help_button"),
                ) {
                    Icon(
                        Icons.Filled.Info,
                        contentDescription = stringResource(R.string.live_assign_help),
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(18.dp),
                    )
                }
                if (assignMode && assignCount > 0) {
                    TextButton(
                        onClick = onClearAssignments,
                        modifier = Modifier.testTag("live_assign_clear_button"),
                    ) {
                        Text(stringResource(R.string.live_assign_clear))
                    }
                }
                Switch(
                    checked = assignMode,
                    onCheckedChange = { onToggleAssignMode() },
                    enabled = running && !recording && !finalizing && sourceCount > 0,
                    modifier = Modifier.testTag("live_assign_switch"),
                )
            }
            if (showAssignHelp) {
                AlertDialog(
                    onDismissRequest = { showAssignHelp = false },
                    icon = { Icon(Icons.Filled.Info, contentDescription = null) },
                    title = { Text(stringResource(R.string.live_assign_help_title)) },
                    text = { Text(stringResource(R.string.live_assign_help_body)) },
                    confirmButton = {
                        TextButton(onClick = { showAssignHelp = false }) {
                            Text(stringResource(R.string.live_assign_help_gotit))
                        }
                    },
                )
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.live_target),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        stringResource(
                            if (assignMode) R.string.live_target_locked
                            else if (largestOnly) R.string.live_target_one
                            else R.string.live_target_all
                        ),
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                Switch(
                    checked = !largestOnly,
                    onCheckedChange = { onLargestOnlyChange(!it) },
                    enabled = !assignMode && !recording && !finalizing,
                    modifier = Modifier.testTag("live_target_faces_switch"),
                )
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.live_mirror),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        stringResource(
                            if (mirror) R.string.live_mirror_on
                            else R.string.live_mirror_off
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = mirror,
                    onCheckedChange = { onToggleMirror() },
                    modifier = Modifier.testTag("live_mirror_switch"),
                )
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.live_mic),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        stringResource(
                            if (microphone) R.string.live_mic_on else R.string.live_mic_off
                        ),
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                Switch(
                    checked = microphone,
                    onCheckedChange = onMicrophoneChange,
                    enabled = !recording && !finalizing,
                    modifier = Modifier.testTag("live_mic_switch"),
                )
            }

            var confirmSlow by rememberSaveable { mutableStateOf(false) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.live_fast_mode),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        stringResource(
                            if (useMySettings) R.string.live_fast_off
                            else R.string.live_fast_on
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        fontSize = 11.sp,
                    )
                }
                Switch(
                    checked = !useMySettings,
                    onCheckedChange = { wantFast ->
                        if (wantFast) onUseMySettings(false) else confirmSlow = true
                    },
                    enabled = !running,
                    modifier = Modifier.testTag("live_fast_mode_switch"),
                )
            }

            if (confirmSlow) {
                AlertDialog(
                    onDismissRequest = { confirmSlow = false },
                    title = { Text(stringResource(R.string.live_fast_confirm_title)) },
                    text = { Text(stringResource(R.string.live_fast_confirm_body)) },
                    confirmButton = {
                        TextButton({
                            confirmSlow = false
                            onUseMySettings(true)
                        }) {
                            Text(stringResource(R.string.live_fast_confirm_ok))
                        }
                    },
                    dismissButton = {
                        TextButton({ confirmSlow = false }) {
                            Text(stringResource(R.string.common_cancel))
                        }
                    },
                )
            }

            if (note != null) {
                Text(
                    note,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }

            Spacer(Modifier.height(8.dp))
        }

        if (!actionOnScreen) {
            Surface(
                Modifier.align(Alignment.BottomCenter).fillMaxWidth(),
                tonalElevation = 3.dp,
                shadowElevation = 8.dp,
            ) {
                Row(
                    Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Button(
                        onClick = onToggleRun,
                        enabled = sourceThumb != null,
                        modifier = Modifier.weight(1f).testTag("live_pinned_start_button"),
                    ) {
                        Text(stringResource(if (running) R.string.live_stop else R.string.live_start))
                    }
                    OutlinedButton(
                        onClick = onToggleRecord,
                        enabled = running && !finalizing,
                        modifier = Modifier.weight(1f).testTag("live_pinned_record_button"),
                    ) {
                        Text(
                            stringResource(
                                if (recording) R.string.live_rec_stop
                                else R.string.live_rec_start
                            ),
                            color = if (recording) FfRed else Color.Unspecified,
                        )
                    }
                }
            }
        }
    }
}
