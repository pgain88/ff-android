package com.facefusion.mobile.ui

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.view.ViewGroup
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.facefusion.mobile.R
import kotlinx.coroutines.delay

val IconPause: ImageVector = ImageVector.Builder(
    name = "pause",
    defaultWidth = 24.dp, defaultHeight = 24.dp,
    viewportWidth = 24f, viewportHeight = 24f,
).apply {
    path(fill = SolidColor(Color.Black)) {
        moveTo(6f, 19f); horizontalLineToRelative(4f); verticalLineTo(5f)
        horizontalLineTo(6f); verticalLineToRelative(14f); close()
        moveTo(14f, 5f); verticalLineToRelative(14f); horizontalLineToRelative(4f)
        verticalLineTo(5f); horizontalLineToRelative(-4f); close()
    }
}.build()

val IconRotate: ImageVector = ImageVector.Builder(
    name = "screen_rotation",
    defaultWidth = 24.dp, defaultHeight = 24.dp,
    viewportWidth = 24f, viewportHeight = 24f,
).apply {
    path(fill = SolidColor(Color.Black)) {
        moveTo(16.48f, 2.52f)
        curveToRelative(3.27f, 1.55f, 5.61f, 4.72f, 5.97f, 8.48f)
        horizontalLineToRelative(1.5f)
        curveTo(23.44f, 4.84f, 18.29f, 0f, 12f, 0f)
        lineToRelative(-0.66f, 0.03f)
        lineToRelative(3.81f, 3.81f)
        lineToRelative(1.33f, -1.32f)
        close()
        moveTo(10.23f, 1.75f)
        curveToRelative(-0.59f, -0.59f, -1.54f, -0.59f, -2.12f, 0f)
        lineTo(1.75f, 8.11f)
        curveToRelative(-0.59f, 0.59f, -0.59f, 1.54f, 0f, 2.12f)
        lineToRelative(12.02f, 12.02f)
        curveToRelative(0.59f, 0.59f, 1.54f, 0.59f, 2.12f, 0f)
        lineToRelative(6.36f, -6.36f)
        curveToRelative(0.59f, -0.59f, 0.59f, -1.54f, 0f, -2.12f)
        lineTo(10.23f, 1.75f)
        close()
        moveTo(14.83f, 21.19f)
        lineTo(2.81f, 9.17f)
        lineToRelative(6.36f, -6.36f)
        lineToRelative(12.02f, 12.02f)
        lineToRelative(-6.36f, 6.36f)
        close()
        moveTo(7.52f, 21.48f)
        curveTo(4.25f, 19.94f, 1.91f, 16.76f, 1.55f, 13f)
        horizontalLineTo(0.05f)
        curveTo(0.56f, 19.16f, 5.71f, 24f, 12f, 24f)
        lineToRelative(0.66f, -0.03f)
        lineToRelative(-3.81f, -3.81f)
        lineToRelative(-1.33f, 1.32f)
        close()
    }
}.build()

@Composable
fun LivePlayerOverlay(
    frame: Bitmap?,
    positionMs: Int,
    durationMs: Int,
    playing: Boolean,
    fps: Double,
    faces: Int,
    dropped: Int,
    note: String?,
    seeking: Boolean = false,
    onPlayPause: () -> Unit,
    onSeek: (Int) -> Unit,
    onClose: () -> Unit,
) {
    var showControls by remember { mutableStateOf(true) }
    var forceLandscape by remember { mutableStateOf(false) }
    var scrubMs by remember { mutableStateOf<Int?>(null) }

    val activity = LocalContext.current.findActivity()

    DisposableEffect(forceLandscape, activity) {
        activity?.requestedOrientation =
            if (forceLandscape) ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
            else ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        onDispose {
            activity?.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        }
    }

    LaunchedEffect(showControls, playing, seeking, frame != null) {
        if (showControls && playing && !seeking && frame != null) {
            delay(4500); showControls = false
        }
    }

    Dialog(
        onDismissRequest = onClose,
        properties = DialogProperties(usePlatformDefaultWidth = false),
    ) {
        BackHandler(enabled = true, onBack = onClose)

        val view = LocalView.current
        val dialogWindow = (view.parent as? DialogWindowProvider)?.window
        LaunchedEffect(dialogWindow) {
            dialogWindow?.let { w ->
                w.setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                w.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                WindowCompat.setDecorFitsSystemWindows(w, false)
                WindowInsetsControllerCompat(w, w.decorView).apply {
                    hide(WindowInsetsCompat.Type.systemBars())
                    systemBarsBehavior =
                        WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                }
            }
        }

        val edges = playerEdgeInsets()

        Box(
            Modifier
                .fillMaxSize()
                .background(Color.Black)
                .pointerInput(Unit) {
                    detectTapGestures { showControls = !showControls }
                },
            contentAlignment = Alignment.Center,
        ) {
            if (frame != null) {
                Image(
                    bitmap = frame.asImageBitmap(),
                    contentDescription = stringResource(R.string.swap_pane_swapped),
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Fit,
                )
            } else {
                Text(
                    stringResource(R.string.player_starting),
                    color = Color.White.copy(alpha = 0.7f),
                    style = MaterialTheme.typography.bodyMedium,
                )
            }

            if (seeking) {
                CircularProgressIndicator(
                    color = Color.White,
                    strokeWidth = 3.dp,
                    modifier = Modifier.align(Alignment.Center).size(44.dp),
                )
            }

            if (note != null) {
                Text(
                    note,
                    color = Color.White,
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier
                        .align(Alignment.Center)
                        .padding(24.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(Color.Black.copy(alpha = 0.66f))
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                )
            }

            AnimatedVisibility(
                visible = showControls,
                enter = fadeIn(), exit = fadeOut(),
                modifier = Modifier.align(Alignment.TopCenter),
            ) {
                Row(
                    Modifier
                        .fillMaxWidth()
                        .background(Color.Black.copy(alpha = 0.40f))
                        .padding(edges.topBar())
                        .padding(vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        "%.1f fps  %d face%s  %d dropped".format(
                            fps, faces, if (faces == 1) "" else "s", dropped,
                        ),
                        color = Color.White.copy(alpha = 0.85f),
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp,
                        modifier = Modifier.weight(1f).padding(start = 8.dp),
                    )
                    IconButton(
                        onClick = { forceLandscape = !forceLandscape },
                        modifier = Modifier.testTag("player_rotate_button"),
                    ) {
                        Icon(
                            IconRotate,
                            stringResource(R.string.player_landscape),
                            tint = if (forceLandscape) MaterialTheme.colorScheme.primary else Color.White,
                        )
                    }
                    IconButton(
                        onClick = onClose,
                        modifier = Modifier.testTag("player_close_button"),
                    ) {
                        Icon(Icons.Default.Close, stringResource(R.string.player_close), tint = Color.White)
                    }
                }
            }

            AnimatedVisibility(
                visible = showControls,
                enter = fadeIn(), exit = fadeOut(),
                modifier = Modifier.align(Alignment.BottomCenter),
            ) {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .background(Color.Black.copy(alpha = 0.55f))
                        .padding(edges.bottomBar())
                        .padding(vertical = 6.dp),
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        IconButton(
                            onClick = onPlayPause,
                            modifier = Modifier.testTag("player_play_pause_button"),
                        ) {
                            Icon(
                                if (playing) IconPause else Icons.Default.PlayArrow,
                                stringResource(if (playing) R.string.out_pause else R.string.out_play),
                                tint = Color.White,
                            )
                        }
                        Text(
                            clock(scrubMs ?: positionMs),
                            color = Color.White,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp,
                        )
                        Slider(
                            value = (scrubMs ?: positionMs).toFloat()
                                .coerceIn(0f, durationMs.coerceAtLeast(1).toFloat()),
                            onValueChange = { scrubMs = it.toInt() },
                            onValueChangeFinished = {
                                scrubMs?.let(onSeek)
                                scrubMs = null
                            },
                            valueRange = 0f..durationMs.coerceAtLeast(1).toFloat(),
                            modifier = Modifier.weight(1f).padding(horizontal = 8.dp),
                        )
                        Text(
                            clock(durationMs),
                            color = Color.White.copy(alpha = 0.7f),
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp,
                            modifier = Modifier.padding(end = 8.dp),
                        )
                    }
                }
            }
        }
    }
}

private val kEdgeMin: Dp = 16.dp
private val kEdgeBottomMin: Dp = 32.dp

@Composable
private fun playerEdgeInsets(): PlayerEdges {
    val dir = LocalLayoutDirection.current
    val p = WindowInsets.safeDrawing
        .union(WindowInsets.systemGestures)
        .union(WindowInsets.displayCutout)
        .asPaddingValues()
    return PlayerEdges(
        start = maxOf(p.calculateStartPadding(dir), kEdgeMin),
        end = maxOf(p.calculateEndPadding(dir), kEdgeMin),
        top = maxOf(p.calculateTopPadding(), kEdgeMin),
        bottom = maxOf(p.calculateBottomPadding(), kEdgeBottomMin),
    )
}

private data class PlayerEdges(val start: Dp, val end: Dp, val top: Dp, val bottom: Dp) {
    fun topBar() = PaddingValues(start = start, end = end, top = top)
    fun bottomBar() = PaddingValues(start = start, end = end, bottom = bottom)
}

private fun clock(ms: Int): String {
    val s = (ms / 1000).coerceAtLeast(0)
    return "%d:%02d".format(s / 60, s % 60)
}

private fun Context.findActivity(): Activity? {
    var c: Context? = this
    while (c is ContextWrapper) {
        if (c is Activity) return c
        c = c.baseContext
    }
    return null
}
