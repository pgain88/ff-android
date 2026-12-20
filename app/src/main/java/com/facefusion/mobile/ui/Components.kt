package com.facefusion.mobile.ui

import android.graphics.Bitmap
import android.widget.VideoView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.facefusion.mobile.R
import kotlinx.coroutines.delay
import java.io.File

@Composable
fun AppMark(size: Dp = 30.dp, modifier: Modifier = Modifier) {
    Box(
        modifier.size(size).clip(CircleShape).background(Color(0xFFEEEEEE)),
        contentAlignment = Alignment.Center,
    ) {
        Image(
            painterResource(R.drawable.ic_ff_mark),
            contentDescription = stringResource(R.string.app_name),
            modifier = Modifier.fillMaxSize().padding(1.5.dp),
        )
    }
}

@Composable
fun Wordmark(modifier: Modifier = Modifier, color: Color = MaterialTheme.colorScheme.onBackground) {
    Text(
        buildAnnotatedString {
            withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append("Face Swapper") }
            withStyle(SpanStyle(fontWeight = FontWeight.Light)) { append(" Android") }
        },
        style = WordmarkStyle,
        color = color,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = modifier,
    )
}

val IconDownload: ImageVector = ImageVector.Builder(
    name = "file_download",
    defaultWidth = 24.dp, defaultHeight = 24.dp,
    viewportWidth = 24f, viewportHeight = 24f,
).apply {
    path(fill = SolidColor(Color.Black)) {
        moveTo(19f, 9f); horizontalLineToRelative(-4f); verticalLineTo(3f)
        horizontalLineTo(9f); verticalLineToRelative(6f); horizontalLineTo(5f)
        lineToRelative(7f, 7f); lineToRelative(7f, -7f); close()
        moveTo(5f, 18f); verticalLineToRelative(2f); horizontalLineToRelative(14f)
        verticalLineToRelative(-2f); horizontalLineTo(5f); close()
    }
}.build()

@Composable
fun Caption(text: String, modifier: Modifier = Modifier, singleLine: Boolean = false) {
    Text(
        text.uppercase(),
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        letterSpacing = 1.5.sp,
        fontSize = 11.sp,
        maxLines = if (singleLine) 1 else Int.MAX_VALUE,
        overflow = if (singleLine) TextOverflow.Ellipsis else TextOverflow.Clip,
        modifier = modifier,
    )
}

@Stable
class ZoomState {
    var scale by mutableFloatStateOf(1f)
        private set
    var offset by mutableStateOf(Offset.Zero)
        private set

    val zoomed get() = scale > 1.01f

    fun reset() {
        scale = 1f
        offset = Offset.Zero
    }

    fun zoomBy(factor: Float, boxW: Float, boxH: Float) {
        val next = (scale * factor).coerceIn(1f, 6f)
        if (next <= 1.01f) {
            reset()
            return
        }
        val ratio = next / scale
        val maxX = (next - 1f) * boxW / 2f
        val maxY = (next - 1f) * boxH / 2f
        val moved = offset * ratio
        scale = next
        offset = Offset(moved.x.coerceIn(-maxX, maxX), moved.y.coerceIn(-maxY, maxY))
    }

    fun toggleZoom(tap: Offset, boxW: Float, boxH: Float, targetScale: Float = 2.5f) {
        if (zoomed) {
            reset()
            return
        }
        val next = targetScale.coerceIn(1f, 6f)
        val maxX = (next - 1f) * boxW / 2f
        val maxY = (next - 1f) * boxH / 2f
        val dx = (boxW / 2f - tap.x) * (next - 1f)
        val dy = (boxH / 2f - tap.y) * (next - 1f)
        scale = next
        offset = Offset(dx.coerceIn(-maxX, maxX), dy.coerceIn(-maxY, maxY))
    }

    fun transform(zoomChange: Float, panChange: Offset, boxW: Float, boxH: Float) {
        val next = (scale * zoomChange).coerceIn(1f, 6f)
        if (next <= 1.01f) {
            reset()
            return
        }
        val maxX = (next - 1f) * boxW / 2f
        val maxY = (next - 1f) * boxH / 2f
        val moved = offset * (next / scale) + panChange
        scale = next
        offset = Offset(moved.x.coerceIn(-maxX, maxX), moved.y.coerceIn(-maxY, maxY))
    }
}

@Composable
fun PreviewPane(
    label: String,
    height: Dp,
    bitmap: Bitmap?,
    placeholder: String,
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null,
    actionIcon: ImageVector? = null,
    overlay: (@Composable BoxScope.() -> Unit)? = null,
    zoom: ZoomState? = null,
    faceBoxes: FloatArray? = null,
    lipReferenceBoxes: List<FloatArray> = emptyList(),
    onPickFace: ((Float, Float) -> Unit)? = null,
    onPickMiss: (() -> Unit)? = null,
    trailing: @Composable RowScope.() -> Unit = {},
) {
    Column(
        modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .background(MaterialTheme.colorScheme.surface)
            .padding(horizontal = 6.dp, vertical = 5.dp)
    ) {
        Row(
            Modifier.fillMaxWidth().padding(start = 4.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Caption(label, Modifier.weight(1f), singleLine = true)
            Box(
                Modifier.heightIn(min = 48.dp),
                contentAlignment = Alignment.Center,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                    content = trailing,
                )
            }
        }
        var boxW by remember { mutableFloatStateOf(0f) }
        var boxH by remember { mutableFloatStateOf(0f) }
        Box(
            Modifier
                .fillMaxWidth()
                .height(height)
                .clip(RoundedCornerShape(12.dp))
                .background(MaterialTheme.colorScheme.surfaceVariant)
                .onSizeChanged {
                    boxW = it.width.toFloat()
                    boxH = it.height.toFloat()
                }
                .then(
                    if (zoom != null && bitmap != null) {
                        Modifier
                            .pointerInput(zoom) {
                                awaitEachGesture {
                                    awaitFirstDown(requireUnconsumed = false)
                                    do {
                                        val ev = awaitPointerEvent()
                                        val mine = ev.changes.size > 1 || zoom.zoomed
                                        if (mine) {
                                            val z = ev.calculateZoom()
                                            val pan = ev.calculatePan()
                                            if (z != 1f || pan != Offset.Zero) {
                                                zoom.transform(
                                                    z, pan,
                                                    size.width.toFloat(), size.height.toFloat(),
                                                )
                                                ev.changes.forEach { it.consume() }
                                            }
                                        }
                                    } while (ev.changes.any { it.pressed })
                                }
                            }
                            .pointerInput(zoom, bitmap, onClick, onPickFace, onPickMiss, faceBoxes) {
                                detectTapGestures(
                                    onDoubleTap = { tap ->
                                        zoom.toggleZoom(tap, size.width.toFloat(), size.height.toFloat())
                                    },
                                    onTap = { tap ->
                                        var picked = false
                                        val boxes = faceBoxes
                                        if (onPickFace != null && boxes != null && boxes.size >= 5) {
                                            val bw = size.width.toFloat()
                                            val bh = size.height.toFloat()
                                            val iw = bitmap.width.toFloat()
                                            val ih = bitmap.height.toFloat()
                                            val z = zoom.scale
                                            val ux = bw / 2f + (tap.x - bw / 2f - zoom.offset.x) / z
                                            val uy = bh / 2f + (tap.y - bh / 2f - zoom.offset.y) / z
                                            val k = minOf(bw / iw, bh / ih)
                                            val ix = (ux - (bw - iw * k) / 2f) / k
                                            val iy = (uy - (bh - ih * k) / 2f) / k
                                            for (i in 0 until boxes.size / 5) {
                                                val b = i * 5
                                                if (ix >= boxes[b] && ix <= boxes[b + 2] &&
                                                    iy >= boxes[b + 1] && iy <= boxes[b + 3]
                                                ) {
                                                    onPickFace(ix, iy)
                                                    picked = true
                                                    break
                                                }
                                            }
                                        }
                                        if (!picked) {
                                            if (onPickFace != null && onPickMiss != null) onPickMiss()
                                            else onClick?.invoke()
                                        }
                                    },
                                )
                            }
                    } else if (onClick != null) {
                        Modifier.clickable(onClick = onClick)
                    } else {
                        Modifier
                    }
                ),
            contentAlignment = Alignment.Center,
        ) {
            if (bitmap != null) {
                Image(
                    bitmap.asImageBitmap(),
                    contentDescription = label,
                    modifier = Modifier
                        .fillMaxSize()
                        .then(
                            if (zoom != null) Modifier.graphicsLayer {
                                scaleX = zoom.scale
                                scaleY = zoom.scale
                                translationX = zoom.offset.x
                                translationY = zoom.offset.y
                            } else Modifier
                        ),
                    contentScale = ContentScale.Fit,
                )
                if ((faceBoxes != null && faceBoxes.size >= 5) || lipReferenceBoxes.isNotEmpty()) {
                    Canvas(
                        Modifier
                            .fillMaxSize()
                            .then(
                                if (zoom != null) Modifier.graphicsLayer {
                                    scaleX = zoom.scale
                                    scaleY = zoom.scale
                                    translationX = zoom.offset.x
                                    translationY = zoom.offset.y
                                } else Modifier
                            )
                    ) {
                        val iw = bitmap.width.toFloat()
                        val ih = bitmap.height.toFloat()
                        if (iw > 0f && ih > 0f) {
                            val k = minOf(size.width / iw, size.height / ih)
                            val ox = (size.width - iw * k) / 2f
                            val oy = (size.height - ih * k) / 2f
                            val w = 2.dp.toPx() / (zoom?.scale ?: 1f)
                            val boxes = faceBoxes
                            if (boxes != null) {
                                for (i in 0 until boxes.size / 5) {
                                    val b = i * 5
                                    drawRect(
                                        color = FfRed,
                                        topLeft = Offset(ox + boxes[b] * k, oy + boxes[b + 1] * k),
                                        size = Size(
                                            (boxes[b + 2] - boxes[b]) * k,
                                            (boxes[b + 3] - boxes[b + 1]) * k,
                                        ),
                                        style = Stroke(width = w),
                                    )
                                }
                            }
                            for (lip in lipReferenceBoxes) {
                                if (lip.size < 4) continue
                                drawRect(
                                    color = Color(0xFF22C55E),
                                    topLeft = Offset(ox + lip[0] * k, oy + lip[1] * k),
                                    size = Size((lip[2] - lip[0]) * k, (lip[3] - lip[1]) * k),
                                    style = Stroke(width = w * 2f),
                                )
                            }
                        }
                    }
                }
            } else {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    if (actionIcon != null) {
                        Icon(
                            actionIcon,
                            contentDescription = null,
                            modifier = Modifier.size(40.dp),
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Text(
                        placeholder,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 24.dp),
                    )
                }
            }
            if (zoom != null && bitmap != null) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surface.copy(alpha = 0.86f),
                    tonalElevation = 2.dp,
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(6.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        IconButton(
                            onClick = { zoom.zoomBy(1f / 1.5f, boxW, boxH) },
                            enabled = zoom.zoomed,
                            modifier = Modifier.testTag("zoom_out_button"),
                        ) {
                            Text(
                                "−",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                            )
                        }
                        Box(
                            modifier = Modifier
                                .minimumInteractiveComponentSize()
                                .clickable(enabled = zoom.zoomed) { zoom.reset() }
                                .padding(horizontal = 4.dp)
                                .testTag("zoom_reset_button"),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                "${(zoom.scale * 100).toInt()}%",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                            )
                        }
                        IconButton(
                            onClick = { zoom.zoomBy(1.5f, boxW, boxH) },
                            enabled = zoom.scale < 5.95f,
                            modifier = Modifier.testTag("zoom_in_button"),
                        ) {
                            Text(
                                "+",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                            )
                        }
                    }
                }
            }
            overlay?.invoke(this)
        }
    }
}

@Composable
fun OutputPane(
    file: File,
    height: Dp,
    onSaveFrame: (Int) -> Unit,
    modifier: Modifier = Modifier,
    partial: Boolean = false,
    enabled: Boolean = true,
) {
    var player by remember(file) { mutableStateOf<VideoView?>(null) }
    var durationMs by remember(file) { mutableStateOf(0) }
    var positionMs by remember(file) { mutableStateOf(0) }
    var playing by remember(file) { mutableStateOf(false) }

    LaunchedEffect(playing, file) {
        while (playing) {
            positionMs = player?.currentPosition ?: 0
            delay(200)
        }
    }

    Column(modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth().padding(bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Caption(
                stringResource(if (partial) R.string.out_output_partial else R.string.out_output),
                Modifier.weight(1f),
            )
            Box(Modifier.heightIn(min = 48.dp), contentAlignment = Alignment.Center) {
                TextButton(
                    onClick = { onSaveFrame(positionMs) },
                    enabled = enabled,
                ) { Text(stringResource(R.string.out_save_frame)) }
            }
        }
        Box(
            Modifier
                .fillMaxWidth()
                .height(height)
                .clip(RoundedCornerShape(14.dp))
                .background(MaterialTheme.colorScheme.surfaceVariant),
            contentAlignment = Alignment.Center,
        ) {
            key(file.absolutePath) {
                AndroidView(
                    factory = { ctx ->
                        VideoView(ctx).apply {
                            setVideoPath(file.absolutePath)
                            setOnPreparedListener { mp ->
                                durationMs = mp.duration
                                seekTo(1)
                            }
                            setOnCompletionListener { playing = false }
                            player = this
                        }
                    },
                    modifier = Modifier.fillMaxSize(),
                )
            }
        }
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            TextButton(
                onClick = {
                    val v = player ?: return@TextButton
                    if (playing) v.pause() else v.start()
                    playing = !playing
                },
                enabled = enabled,
            ) { Text(stringResource(if (playing) R.string.out_pause else R.string.out_play)) }

            Slider(
                value = positionMs.toFloat().coerceIn(0f, durationMs.toFloat()),
                onValueChange = {
                    positionMs = it.toInt()
                    player?.seekTo(it.toInt())
                },
                valueRange = 0f..durationMs.coerceAtLeast(1).toFloat(),
                enabled = enabled && durationMs > 0,
                modifier = Modifier.weight(1f),
            )
            Text(
                "%d.%02ds".format(positionMs / 1000, (positionMs % 1000) / 10),
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(start = 6.dp),
            )
        }
    }
}

@Composable
fun Accordion(
    title: String,
    summary: String?,
    expanded: Boolean,
    onToggle: () -> Unit,
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit,
) {
    val angle by animateFloatAsState(if (expanded) 180f else 0f, label = "chevron")
    Card(modifier.fillMaxWidth()) {
        Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
            Row(
                Modifier
                    .fillMaxWidth()
                    .heightIn(min = 48.dp)
                    .clickable(onClick = onToggle),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text(title, style = MaterialTheme.typography.titleSmall)
                    if (!summary.isNullOrEmpty()) {
                        Text(
                            summary,
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                Icon(
                    Icons.Default.KeyboardArrowDown,
                    stringResource(if (expanded) R.string.out_collapse else R.string.out_expand),
                    Modifier.rotate(angle),
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            AnimatedVisibility(expanded) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Spacer(Modifier.height(4.dp))
                    content()
                }
            }
        }
    }
}

@Composable
fun LogBox(
    text: String,
    expanded: Boolean,
    onToggle: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val scroll = rememberScrollState()
    LaunchedEffect(text, expanded) {
        if (expanded) scroll.animateScrollTo(scroll.maxValue)
    }
    Column(modifier.fillMaxWidth()) {
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .clip(RoundedCornerShape(10.dp))
                .clickable(onClick = onToggle)
                .padding(vertical = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Caption(stringResource(R.string.out_log), Modifier.weight(1f))
            Icon(
                Icons.Default.KeyboardArrowDown,
                stringResource(if (expanded) R.string.common_collapse else R.string.common_expand),
                Modifier.size(20.dp).rotate(if (expanded) 0f else 180f),
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        if (expanded) {
            Surface(
                Modifier.fillMaxWidth().height(170.dp).padding(top = 4.dp),
                shape = RoundedCornerShape(12.dp),
                color = MaterialTheme.colorScheme.surfaceVariant,
            ) {
                Text(
                    text,
                    Modifier.verticalScroll(scroll).padding(12.dp),
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    lineHeight = 14.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

fun Modifier.reportOnScreen(onChange: (Boolean) -> Unit): Modifier =
    onGloballyPositioned { c ->
        val full = c.size.height.toFloat()
        val shown = c.boundsInWindow().height
        onChange(full <= 0f || shown >= full * 0.6f)
    }
