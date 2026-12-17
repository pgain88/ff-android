package com.facefusion.mobile.ui

import android.graphics.Bitmap
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.facefusion.mobile.R

@Composable
fun SourceRow(
    thumbs: List<Bitmap>,
    active: Int,
    keepOriginalBrush: Boolean,
    onSelect: (Int) -> Unit,
    onKeepOriginal: (() -> Unit)? = null,
    enabled: Boolean = true,
    modifier: Modifier = Modifier,
) {
    if (thumbs.isEmpty()) return
    Row(
        modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (onKeepOriginal != null) {
            Tile(
                label = stringResource(R.string.assign_keep_original),
                selected = keepOriginalBrush,
                enabled = enabled,
                onClick = onKeepOriginal,
                modifier = Modifier.testTag("source_keep_original_tile"),
            ) {
                Icon(
                    painterResource(R.drawable.ic_person_off),
                    contentDescription = stringResource(R.string.assign_keep_original),
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(26.dp),
                )
            }
        }
        thumbs.forEachIndexed { index, thumb ->
            val label = stringResource(R.string.live_source_label, index + 1)
            Tile(
                label = label,
                selected = index == active && !keepOriginalBrush,
                enabled = enabled,
                onClick = { onSelect(index) },
                modifier = Modifier.testTag("source_tile_$index"),
            ) {
                Image(
                    thumb.asImageBitmap(),
                    contentDescription = label,
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop,
                )
            }
        }
    }
}

@Composable
fun DetectedFaceRow(
    thumbs: List<Bitmap>,
    selected: Int,
    onSelect: (Int) -> Unit,
    enabled: Boolean = true,
) {
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        thumbs.forEachIndexed { index, thumb ->
            val label = stringResource(R.string.swap_assign_person, index + 1)
            Tile(
                label = label,
                selected = index == selected,
                enabled = enabled,
                onClick = { onSelect(index) },
                modifier = Modifier.testTag("detected_face_tile_$index"),
            ) {
                Image(
                    thumb.asImageBitmap(),
                    contentDescription = label,
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop,
                )
            }
        }
    }
}

@Composable
private fun Tile(
    label: String,
    selected: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val shape = RoundedCornerShape(10.dp)
    Column(
        modifier.width(72.dp).clickable(enabled = enabled, onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Box(
            Modifier
                .size(62.dp)
                .clip(shape)
                .background(MaterialTheme.colorScheme.surfaceVariant)
                .border(
                    BorderStroke(
                        if (selected) 3.dp else 1.dp,
                        if (selected) FfRed else MaterialTheme.colorScheme.outlineVariant,
                    ),
                    shape,
                ),
            contentAlignment = Alignment.Center,
        ) { content() }
        Text(
            label,
            fontSize = 10.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center,
            color = if (selected) MaterialTheme.colorScheme.onSurface
            else MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}
