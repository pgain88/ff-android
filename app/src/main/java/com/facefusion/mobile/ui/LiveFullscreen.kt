package com.facefusion.mobile.ui

import android.graphics.Bitmap
import android.view.ViewGroup
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.calculateEndPadding
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemGestures
import androidx.compose.foundation.layout.union
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.facefusion.mobile.R

@Composable
fun LiveFullscreen(
    frame: Bitmap?,
    mirror: Boolean,
    assignMode: Boolean,
    running: Boolean,
    onAssignFace: (Float, Float) -> Unit,
    onExit: () -> Unit,
) {
    val fw = (frame?.width ?: 0).toFloat()
    val fh = (frame?.height ?: 0).toFloat()

    Dialog(
        onDismissRequest = onExit,
        properties = DialogProperties(usePlatformDefaultWidth = false),
    ) {
        BackHandler(enabled = true, onBack = onExit)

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

        val dir = LocalLayoutDirection.current
        val edges = WindowInsets.safeDrawing
            .union(WindowInsets.systemGestures)
            .union(WindowInsets.displayCutout)
            .asPaddingValues()
        val edgeEnd = maxOf(edges.calculateEndPadding(dir), 20.dp)
        val edgeBottom = maxOf(edges.calculateBottomPadding(), 28.dp)
        Box(
            Modifier
                .fillMaxSize()
                .background(Color.Black)
                .pointerInput(assignMode, running, mirror, fw, fh) {
                    if (assignMode && running && fw > 0f && fh > 0f) {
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
                    stringResource(R.string.live_starting),
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }

            IconButton(
                onClick = onExit,
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(end = edgeEnd, bottom = edgeBottom)
                    .testTag("live_fullscreen_exit_button"),
                colors = IconButtonDefaults.filledTonalIconButtonColors(),
            ) {
                Icon(
                    painterResource(R.drawable.ic_fullscreen_exit),
                    contentDescription = stringResource(R.string.live_fullscreen_exit),
                    modifier = Modifier.size(20.dp),
                )
            }
        }
    }
}
