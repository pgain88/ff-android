package com.facefusion.mobile

import android.graphics.Bitmap
import android.net.Uri
import java.io.File

/**
 * Immutable batch queue item representing one target clip in a multi-target swap queue.
 */
data class BatchItem(
    val uri: Uri,
    val name: String,
    val state: BatchState = BatchState.Waiting,
    val output: File? = null,
    val detail: String? = null,
    val thumb: Bitmap? = null,
    val savedUri: Uri? = null,
)

enum class BatchState { Waiting, Running, Done, Failed, Skipped }
