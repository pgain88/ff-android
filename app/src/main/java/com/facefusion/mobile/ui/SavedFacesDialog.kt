package com.facefusion.mobile.ui

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.facefusion.mobile.R
import java.text.DateFormat
import java.util.Date

@Composable
fun SavedFacesDialog(
    faces: List<SavedFace>,
    onUse: (SavedFace) -> Unit,
    onDelete: (SavedFace) -> Unit,
    onDismiss: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(stringResource(R.string.faces_title)) },
        text = {
            if (faces.isEmpty()) {
                Text(
                    stringResource(R.string.faces_empty),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                Column(
                    Modifier.heightIn(max = 380.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    faces.forEachIndexed { idx, face ->
                        Row(
                            Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Image(
                                face.thumb.asImageBitmap(),
                                contentDescription = stringResource(R.string.swap_source_face),
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.size(44.dp).clip(CircleShape),
                            )
                            Spacer(Modifier.width(10.dp))
                            Text(
                                DateFormat.getDateInstance(DateFormat.MEDIUM)
                                    .format(Date(face.addedMs)),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.weight(1f),
                            )
                            TextButton(
                                onClick = { onUse(face) },
                                modifier = Modifier.testTag("saved_face_use_$idx"),
                            ) {
                                Text(stringResource(R.string.faces_use))
                            }
                            TextButton(
                                onClick = { onDelete(face) },
                                modifier = Modifier.testTag("saved_face_delete_$idx"),
                            ) {
                                Text(
                                    stringResource(R.string.set_delete),
                                    color = MaterialTheme.colorScheme.error,
                                )
                            }
                        }
                    }
                }
            }
        },
        confirmButton = {
            TextButton(
                onClick = onDismiss,
                modifier = Modifier.testTag("saved_faces_close_button"),
            ) {
                Text(stringResource(R.string.swap_close))
            }
        },
    )
}
