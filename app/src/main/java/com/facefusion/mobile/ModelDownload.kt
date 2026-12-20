package com.facefusion.mobile

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/**
 * Local `.onnx` model upload & optional self-acquire download helper.
 *
 * Strictly accepts `.onnx` files only; any other extension is rejected.
 */
object ModelDownload {

    const val SOURCE_HF = "hf"
    const val SOURCE_MIRROR = "mirror"
    private const val PREFS = "model_download"
    private const val KEY_SOURCE = "source"

    @Volatile private var source = SOURCE_HF
    @Volatile private var cancelRequested = false

    data class ImportResult(
        val imported: List<String>,
        val failed: List<String>,
    )

    var running by mutableStateOf(false); private set
    var currentName by mutableStateOf(""); private set
    var progress by mutableFloatStateOf(-1f); private set
    var downloadedBytes by mutableLongStateOf(0L); private set
    var totalBytes by mutableLongStateOf(0L); private set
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

    fun cancel() {
        cancelRequested = true
    }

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
     * Copies a single user-selected `.onnx` file into the app's models directory.
     * Rejects any file whose name does not end in `.onnx`.
     */
    fun importModelFile(
        context: Context,
        uri: Uri,
        targetFileName: String? = null,
    ): Result<String> = runCatching {
        running = true
        error = null
        progress = -1f
        downloadedBytes = 0L
        totalBytes = 0L
        val pickedName = displayName(context, uri)
        if (!pickedName.isNullOrBlank() && !ModelPaths.isOnnxFileName(pickedName)) {
            error("Only .onnx files are allowed")
        }
        val rawChosen = targetFileName?.takeIf { it.isNotBlank() } ?: pickedName
        if (rawChosen.isNullOrBlank() || !ModelPaths.isOnnxFileName(rawChosen)) {
            error("Only .onnx files are allowed")
        }
        val chosenName = sanitizeFileName(rawChosen)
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
            progress = -1f
            downloadedBytes = 0L
            totalBytes = 0L
        }
    }

    /**
     * Copies multiple user-selected `.onnx` files into [ModelPaths.dir].
     * Non-`.onnx` selections are rejected and recorded in [ImportResult.failed].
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

    private fun hostRoot(): String =
        if (source == SOURCE_MIRROR) "https://hf-mirror.com/" else "https://huggingface.co/"

    private fun onnxCandidateUrls(fileName: String): List<String> {
        val host = hostRoot()
        return when {
            fileName.startsWith("hyperswap_", ignoreCase = true) -> listOf(
                "${host}facefusion/models-3.3.0/resolve/main/$fileName",
                "${host}facefusion/models-3.0.0/resolve/main/$fileName",
            )
            fileName.equals("inswapper_128.onnx", ignoreCase = true) -> listOf(
                "${host}facefusion/models-3.0.0/resolve/main/inswapper_128.onnx",
                "${host}ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
                "${host}ModelsLab/inswapper/resolve/main/inswapper_128.onnx",
                "${host}mikestealth/inswapper/resolve/main/inswapper_128.onnx",
            )
            else -> listOf(
                "${host}facefusion/models-3.0.0/resolve/main/$fileName",
                "${host}facefusion/models-3.3.0/resolve/main/$fileName",
            )
        }
    }

    /**
     * Self-acquires one or more `.onnx` model files from Hugging Face or hf-mirror.com
     * into [ModelPaths.dir]. Non-`.onnx` names are rejected.
     */
    suspend fun acquireModelFiles(
        context: Context,
        fileNames: List<String>,
    ): ImportResult = withContext(Dispatchers.IO) {
        val requested = fileNames.map(::sanitizeFileName).distinct()
        val cleanNames = requested.filter { ModelPaths.isOnnxFileName(it) }
        val rejected = requested.filterNot { ModelPaths.isOnnxFileName(it) }
            .map { "$it (only .onnx files are allowed)" }
        if (cleanNames.isEmpty()) return@withContext ImportResult(emptyList(), rejected)

        cancelRequested = false
        running = true
        error = null
        progress = -1f
        downloadedBytes = 0L
        totalBytes = 0L

        val imported = mutableListOf<String>()
        val failed = rejected.toMutableList()
        val destDir = ModelPaths.dir(context)

        try {
            for (name in cleanNames) {
                if (cancelRequested) {
                    failed += "$name (cancelled)"
                    break
                }
                currentName = name
                progress = -1f
                downloadedBytes = 0L
                totalBytes = 0L

                val res = downloadFirstAvailable(destDir, name, onnxCandidateUrls(name))
                if (res.isSuccess) {
                    imported += name
                } else {
                    val msg = res.exceptionOrNull()?.message ?: "download failed"
                    failed += "$name ($msg)"
                    error = msg
                    if (cancelRequested) break
                }
            }
        } finally {
            running = false
            currentName = ""
            progress = -1f
            downloadedBytes = 0L
            totalBytes = 0L
            cancelRequested = false
        }

        ImportResult(imported = imported, failed = failed)
    }

    private fun downloadFirstAvailable(
        destDir: File,
        fileName: String,
        candidateUrls: List<String>,
    ): Result<Unit> {
        var lastErr: Throwable = IOException("File not found")
        for (url in candidateUrls) {
            if (cancelRequested) {
                return Result.failure(IOException("cancelled"))
            }
            val tmp = File(destDir, "$fileName.downloading")
            val dest = File(destDir, fileName)
            var conn: HttpURLConnection? = null
            try {
                conn = openRedirectedConnection(url, connectMs = 20_000, readMs = 60_000)
                val code = conn.responseCode
                if (code !in 200..299) {
                    lastErr = IOException("HTTP $code for $fileName")
                    continue
                }
                val contentLen = conn.contentLengthLong
                totalBytes = if (contentLen > 0L) contentLen else 0L
                downloadedBytes = 0L
                progress = if (contentLen > 0L) 0f else -1f

                conn.inputStream.use { input ->
                    tmp.outputStream().use { output ->
                        val buf = ByteArray(64 * 1024)
                        var copied = 0L
                        while (true) {
                            if (cancelRequested) throw IOException("cancelled")
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            copied += n
                            downloadedBytes = copied
                            if (contentLen > 0L) {
                                progress = (copied.toFloat() / contentLen.toFloat()).coerceIn(0f, 1f)
                            }
                        }
                    }
                }
                if (tmp.length() <= 1024L) {
                    val head = runCatching {
                        tmp.inputStream().use { s ->
                            val b = ByteArray(minOf(256, tmp.length().toInt()))
                            val r = s.read(b)
                            if (r > 0) String(b, 0, r) else ""
                        }
                    }.getOrDefault("")
                    if (tmp.length() <= 0L ||
                        head.contains("<html", ignoreCase = true) ||
                        head.contains("<!doctype", ignoreCase = true) ||
                        head.startsWith("version https://git-lfs")
                    ) {
                        throw IOException("Invalid response for $fileName (not a model binary)")
                    }
                }
                if (dest.exists()) dest.delete()
                if (!tmp.renameTo(dest)) {
                    tmp.copyTo(dest, overwrite = true)
                    tmp.delete()
                }
                return Result.success(Unit)
            } catch (t: Throwable) {
                runCatching { tmp.delete() }
                lastErr = t
                if (cancelRequested) break
            } finally {
                runCatching { conn?.disconnect() }
            }
        }
        return Result.failure(lastErr)
    }

    private fun openRedirectedConnection(
        initialUrl: String,
        connectMs: Int,
        readMs: Int,
    ): HttpURLConnection {
        var current = initialUrl
        repeat(8) {
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = connectMs
                readTimeout = readMs
                setRequestProperty("User-Agent", "FaceSwapperAndroid/1.0")
            }
            val code = conn.responseCode
            if (code in listOf(
                    HttpURLConnection.HTTP_MOVED_PERM,
                    HttpURLConnection.HTTP_MOVED_TEMP,
                    HttpURLConnection.HTTP_SEE_OTHER,
                    307,
                    308,
                )
            ) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IOException("Empty redirect from $current")
                }
                current = URL(URL(current), loc).toString()
            } else {
                return conn
            }
        }
        throw IOException("Too many redirects for $initialUrl")
    }

    fun deleteFiles(context: Context, fileNames: List<String>) {
        val d = ModelPaths.dir(context)
        fileNames.forEach { name ->
            runCatching { File(d, sanitizeFileName(name)).delete() }
        }
    }

    private fun sanitizeFileName(name: String): String =
        name.replace('/', '_').replace('\\', '_').replace("..", "_").trim()
            .ifEmpty { "model_${System.currentTimeMillis()}.onnx" }
}
