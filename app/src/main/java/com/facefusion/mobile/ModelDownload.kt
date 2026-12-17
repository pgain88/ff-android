package com.facefusion.mobile

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File

/**
 * Local `.bin` / model upload helper and inventory guide.
 *
 * Replaces remote checksum-enforced downloading:
 * - Zero SHA-256 hash checks and zero expected byte-size rejections.
 * - Users fetch whatever `.bin` (or `.ncnn.param`/`.ncnn.bin`) files they want themselves
 *   and upload them directly from device storage into [ModelPaths.dir].
 * - Missing files never block using the app's swap, live camera, or API features.
 */
object ModelDownload {

    const val SOURCE_HF = "hf"
    const val SOURCE_MIRROR = "mirror"
    private const val PREFS = "model_download"
    private const val KEY_SOURCE = "source"

    @Volatile private var source = SOURCE_HF

    data class ImportResult(
        val imported: List<String>,
        val failed: List<String>,
    )

    var running by mutableStateOf(false); private set
    var currentName by mutableStateOf(""); private set
    var error by mutableStateOf<String?>(null); private set

    fun loadSource(context: Context): String {
        source = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_SOURCE, SOURCE_HF)?.takeIf { it == SOURCE_MIRROR } ?: SOURCE_HF
        return source
    }

    fun setSource(context: Context, value: String) {
        source = if (value == SOURCE_MIRROR) SOURCE_MIRROR else SOURCE_HF
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .edit().putString(KEY_SOURCE, source).apply()
    }

    /**
     * Queries a display filename for a SAF content URI, falling back safely if unavailable.
     */
    fun displayName(context: Context, uri: Uri): String? {
        val queried = runCatching {
            context.contentResolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME),
                null,
                null,
                null,
            )?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
        val raw = queried ?: uri.lastPathSegment?.substringAfterLast('/')
        return raw?.substringAfterLast('/')?.takeIf { it.isNotBlank() }
    }

    /**
     * Copies a single user-selected file into the app's models directory without any
     * hash or size validation.
     *
     * When [targetFileName] is non-null (per-row upload), the uploaded stream is saved under
     * that exact slot filename. Otherwise the source file's own display name is preserved.
     */
    fun importModelFile(
        context: Context,
        uri: Uri,
        targetFileName: String? = null,
    ): Result<String> = runCatching {
        running = true
        error = null
        val chosenName = sanitizeFileName(
            targetFileName?.takeIf { it.isNotBlank() }
                ?: displayName(context, uri)
                ?: "model_${System.currentTimeMillis()}.bin"
        )
        currentName = chosenName
        val destDir = ModelPaths.dir(context)
        val tmp = File(destDir, "$chosenName.uploading")
        val dest = File(destDir, chosenName)
        try {
            val input = context.contentResolver.openInputStream(uri)
                ?: error("Cannot open selected file")
            input.use { src ->
                tmp.outputStream().use { out ->
                    src.copyTo(out, bufferSize = 64 * 1024)
                }
            }
            if (tmp.length() <= 0L) {
                error("Selected file is empty")
            }
            if (dest.exists()) dest.delete()
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
            chosenName
        } catch (t: Throwable) {
            runCatching { tmp.delete() }
            error = t.message ?: "Upload failed"
            throw t
        } finally {
            running = false
            currentName = ""
        }
    }

    /**
     * Copies multiple user-selected `.bin` / `.ncnn.*` files into [ModelPaths.dir] using their
     * display filenames. Zero hash or expected byte-length checks are performed.
     */
    fun importModelFiles(context: Context, uris: List<Uri>): ImportResult {
        val imported = mutableListOf<String>()
        val failed = mutableListOf<String>()
        for (uri in uris) {
            val label = displayName(context, uri) ?: uri.toString()
            val res = importModelFile(context, uri, targetFileName = null)
            if (res.isSuccess) imported += res.getOrThrow()
            else failed += "$label (${res.exceptionOrNull()?.message ?: "error"})"
        }
        return ImportResult(imported = imported, failed = failed)
    }

    fun deleteFiles(context: Context, fileNames: List<String>) {
        val d = ModelPaths.dir(context)
        fileNames.forEach { name ->
            runCatching { File(d, sanitizeFileName(name)).delete() }
        }
    }

    private fun sanitizeFileName(name: String): String =
        name.replace('/', '_').replace('\\', '_').replace("..", "_").trim()
            .ifEmpty { "model_${System.currentTimeMillis()}.bin" }
}
