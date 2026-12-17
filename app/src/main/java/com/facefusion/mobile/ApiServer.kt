package com.facefusion.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.net.URLDecoder
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Local HTTP server exposing the swap pipeline and built-in WebUI to localhost or LAN clients.
 */
class ApiServer(
    private val ctx: Context,
    private val allowLan: Boolean,
    private val log: (String) -> Unit,
) {

    private var socket: ServerSocket? = null
    private val running = AtomicBoolean(false)
    private val workers = Executors.newFixedThreadPool(2)

    private var sourceBgr: ByteArray? = null
    private var sourceW = 0
    private var sourceH = 0
    private var loadedOpts: SwapOptions? = null
    private var sourceApplied = false
    private var lastSeq = -2

    fun start(): Int {
        val addr = if (allowLan) InetAddress.getByName("0.0.0.0")
        else InetAddress.getByName("127.0.0.1")
        val s = ServerSocket()
        s.reuseAddress = true
        s.bind(InetSocketAddress(addr, PORT), 8)
        socket = s
        running.set(true)
        Thread({ acceptLoop(s) }, "ffapi-accept").apply { isDaemon = true }.start()
        log("API listening on " + (if (allowLan) lanUrl(ctx) else "http://127.0.0.1:$PORT"))
        return s.localPort
    }

    fun stop() {
        running.set(false)
        runCatching { socket?.close() }
        socket = null
        workers.shutdownNow()
        if (PipeGuard.acquire("api-stop")) {
            try {
                if (loadedOpts != null) NativePipe.release()
            } finally {
                loadedOpts = null
                sourceApplied = false
                PipeGuard.release()
            }
        }
        log("API stopped")
    }

    private fun acceptLoop(s: ServerSocket) {
        while (running.get()) {
            val conn = try {
                s.accept()
            } catch (e: Exception) {
                if (running.get()) log("accept failed: " + e.message)
                return
            }
            runCatching { workers.execute { handle(conn) } }
                .onFailure { runCatching { conn.close() } }
        }
    }

    private class Request(
        val method: String,
        val path: String,
        val query: Map<String, String>,
        val headers: Map<String, String>,
        val body: ByteArray,
        val bodyFile: File? = null,
    )

    private fun handle(conn: Socket) {
        conn.soTimeout = READ_TIMEOUT_MS
        conn.use { c ->
            val out = c.getOutputStream()
            val req = try {
                readRequest(BufferedInputStream(c.getInputStream()))
            } catch (e: Exception) {
                respond(out, 400, "text/plain", ("bad request: " + e.message).toByteArray())
                return
            }
            if (req == null) {
                respond(out, 400, "text/plain", "bad request".toByteArray())
                return
            }

            try {
                route(req, out)
            } catch (t: Throwable) {
                log("500 " + req.path + ": " + describe(t))
                respond(out, 500, "application/json", json("error" to describe(t)))
            }
        }
    }

    private fun readRequest(input: BufferedInputStream): Request? {
        val head = ByteArrayOutputStream()
        var state = 0
        while (state < 4) {
            val b = input.read()
            if (b < 0) return null
            head.write(b)
            state = when {
                b == '\r'.code && (state == 0 || state == 2) -> state + 1
                b == '\n'.code && (state == 1 || state == 3) -> state + 1
                else -> 0
            }
            if (head.size() > 64 * 1024) return null
        }
        val lines = head.toString("UTF-8").split("\r\n").filter { it.isNotEmpty() }
        if (lines.isEmpty()) return null
        val parts = lines[0].split(" ")
        if (parts.size < 2) return null
        val headers = lines.drop(1).mapNotNull {
            val i = it.indexOf(':')
            if (i <= 0) null else it.substring(0, i).trim().lowercase() to it.substring(i + 1).trim()
        }.toMap()

        val rawPath = parts[1]
        val q = rawPath.indexOf('?')
        val path = if (q < 0) rawPath else rawPath.substring(0, q)
        val query = if (q < 0) emptyMap() else rawPath.substring(q + 1).split("&")
            .mapNotNull {
                val i = it.indexOf('=')
                if (i <= 0) null else it.substring(0, i) to it.substring(i + 1)
            }.toMap()

        val method = parts[0].uppercase()
        val len = headers["content-length"]?.toLongOrNull() ?: 0L

        if (path == "/swap_video") {
            if (len > MAX_UPLOAD) {
                throw IllegalArgumentException("upload over ${MAX_UPLOAD / 1048576} MB")
            }
            val f = File(ctx.cacheDir, "api_in.mp4")
            var left = len
            val buf = ByteArray(64 * 1024)
            f.outputStream().use { o ->
                while (left > 0) {
                    val n = input.read(buf, 0, minOf(buf.size.toLong(), left).toInt())
                    if (n < 0) {
                        throw IllegalStateException("client closed with $left of $len bytes to go")
                    }
                    o.write(buf, 0, n)
                    left -= n
                }
            }
            return Request(method, path, query, headers, ByteArray(0), f)
        }

        if (len > MAX_BODY) throw IllegalArgumentException("body over ${MAX_BODY / 1048576} MB")
        val body = ByteArray(len.toInt())
        var read = 0
        while (read < body.size) {
            val n = input.read(body, read, body.size - read)
            if (n < 0) throw IllegalStateException("client closed after $read of $len bytes")
            read += n
        }
        return Request(method, path, query, headers, body)
    }

    private fun respond(out: OutputStream, code: Int, type: String, body: ByteArray) {
        val reason = when (code) {
            200 -> "OK"
            400 -> "Bad Request"
            401 -> "Unauthorized"
            403 -> "Forbidden"
            404 -> "Not Found"
            409 -> "Conflict"
            503 -> "Service Unavailable"
            else -> "Internal Server Error"
        }
        val head = StringBuilder("HTTP/1.1 $code $reason\r\n")
            .append("Content-Type: ").append(type).append("\r\n")
            .append("Content-Length: ").append(body.size).append("\r\n")
            .append("Connection: close\r\n\r\n")
        runCatching {
            out.write(head.toString().toByteArray())
            out.write(body)
            out.flush()
        }
    }

    private fun respondFile(out: OutputStream, type: String, file: File) {
        val head = StringBuilder("HTTP/1.1 200 OK\r\n")
            .append("Content-Type: ").append(type).append("\r\n")
            .append("Content-Length: ").append(file.length()).append("\r\n")
            .append("Connection: close\r\n\r\n")
        runCatching {
            out.write(head.toString().toByteArray())
            file.inputStream().use { it.copyTo(out, 64 * 1024) }
            out.flush()
        }
    }

    private fun json(vararg pairs: Pair<String, Any?>): ByteArray =
        pairs.joinToString(",", "{", "}") { (k, v) ->
            val value = when (v) {
                null -> "null"
                is Number, is Boolean -> v.toString()
                is List<*> -> v.joinToString(",", "[", "]") { "\"" + esc(it.toString()) + "\"" }
                else -> "\"" + esc(v.toString()) + "\""
            }
            "\"" + esc(k) + "\":" + value
        }.toByteArray()

    private fun describe(t: Throwable): String {
        val parts = generateSequence(t) { it.cause }.take(3).map { e ->
            val m = e.message?.trim().orEmpty()
            if (m.isEmpty()) e.javaClass.simpleName else e.javaClass.simpleName + ": " + m
        }
        log(t.stackTraceToString().lineSequence().take(12).joinToString(" | "))
        return parts.joinToString(" <- ")
    }

    private fun esc(s: String) = s.replace("\\", "\\\\").replace("\"", "\\\"")
        .replace("\n", " ").replace("\r", " ")

    private fun route(req: Request, out: OutputStream) = when {
        req.method == "GET" && req.path == "/" -> page(out)
        req.method == "GET" && req.path == "/health" -> health(out)
        req.method == "POST" && req.path == "/source" -> source(req, out)
        req.method == "POST" && req.path == "/swap" -> swap(req, out)
        req.method == "POST" && req.path == "/swap_video" -> swapVideo(req, out)
        else -> respond(
            out, 404, "application/json",
            json("error" to "no route ${req.method} ${req.path}")
        )
    }

    private fun page(out: OutputStream) {
        val html = runCatching { ctx.assets.open("webui.html").use { it.readBytes() } }
            .getOrElse {
                return respond(
                    out, 500, "text/plain",
                    "webui.html missing from assets".toByteArray()
                )
            }
        respond(out, 200, "text/html; charset=utf-8", html)
    }

    private fun health(out: OutputStream) {
        val tier = ModelPaths.tier(ctx)
        val opts = SwapOptions.load(ctx)
        val blockingMissing = ModelPaths.missing(ctx, tier, opts.swapper)
        val missingOnDisk = ModelPaths.missingOnDisk(ctx, tier, opts.swapper)
        respond(
            out, 200, "application/json",
            json(
                "ok" to true,
                "version" to appVersion(ctx),
                "tier" to tier,
                "models_missing" to blockingMissing,
                "models_missing_on_disk" to missingOnDisk,
                "models_uploaded" to ModelPaths.uploadedFilesCount(ctx),
                "ready" to blockingMissing.isEmpty(),
                "source_set" to (sourceBgr != null),
                "busy" to (PipeGuard.holder != null),
                "holder" to PipeGuard.holder,
                "enhancer" to ModelPaths.present(ModelPaths.dir(ctx), tier, "gpen"),
                "face_editor" to ModelPaths.present(ModelPaths.dir(ctx), tier, ModelPaths.LIVEPORTRAIT),
            )
        )
    }

    private fun source(req: Request, out: OutputStream) {
        val bmp = decode(req.body)
            ?: return respond(out, 400, "application/json", json("error" to "cannot decode image"))
        withPipeline(out, SwapOptions.load(ctx).overrides(req.query), applySource = false) { _ ->
            val soft = bmp.asArgb8888()
                ?: return@withPipeline respond(out, 400, "application/json", json("error" to "bitmap conversion failed"))
            val px = IntArray(soft.width * soft.height)
            soft.getPixels(px, 0, soft.width, 0, 0, soft.width, soft.height)
            val bgr = NativePipe.argbToBgr(px, soft.width, soft.height)
            if (!NativePipe.setSource(bgr, soft.width, soft.height)) {
                respond(
                    out, 400, "application/json",
                    json("error" to "no face found in the source image")
                )
                return@withPipeline
            }
            sourceBgr = bgr
            sourceW = soft.width
            sourceH = soft.height
            sourceApplied = true
            respond(
                out, 200, "application/json",
                json("ok" to true, "width" to soft.width, "height" to soft.height)
            )
        }
    }

    private fun swap(req: Request, out: OutputStream) {
        if (sourceBgr == null) {
            return respond(out, 409, "application/json", json("error" to "POST /source first"))
        }
        val bmp = decode(req.body)
            ?: return respond(out, 400, "application/json", json("error" to "cannot decode image"))
        withPipeline(out, SwapOptions.load(ctx).overrides(req.query)) { _ ->
            val soft = bmp.asArgb8888()
                ?: return@withPipeline respond(out, 400, "application/json", json("error" to "bitmap conversion failed"))
            val w = soft.width
            val h = soft.height
            val px = IntArray(w * h)
            soft.getPixels(px, 0, w, 0, 0, w, h)
            val bgr = NativePipe.argbToBgr(px, w, h)
            val faces = NativePipe.processFrame(bgr, w, h)
            if (faces < 0) {
                respond(out, 500, "application/json", json("error" to NativePipe.lastError()))
                return@withPipeline
            }
            if (faces == 0) {
                respond(out, 422, "application/json", json("error" to "no face detected"))
                return@withPipeline
            }
            val argb = NativePipe.bgrToArgb(bgr, w, h, w, h)
            val outBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                setPixels(argb, 0, w, 0, 0, w, h)
            }
            val png = ByteArrayOutputStream()
            outBmp.compress(Bitmap.CompressFormat.PNG, 100, png)
            respond(out, 200, "image/png", png.toByteArray())
        }
    }

    private fun swapVideo(req: Request, out: OutputStream) {
        if (sourceBgr == null) {
            return respond(out, 409, "application/json", json("error" to "POST /source first"))
        }
        val inFile = req.bodyFile ?: File(ctx.cacheDir, "api_in.mp4").apply {
            writeBytes(req.body)
        }
        val outFile = File(ctx.cacheDir, "api_out.mp4")
        withPipeline(out, SwapOptions.load(ctx).overrides(req.query)) { opts ->
            val t0 = System.currentTimeMillis()
            var frames = 0
            val r = VideoSwapper(
                outputFps = opts.outputFps,
                onProgress = { done, _ -> frames = done },
                onLog = { log(it) },
                lipSync = opts.lipSync,
            ).swap(inFile.absolutePath, outFile.absolutePath)
            r.fold({
                val secs = (System.currentTimeMillis() - t0) / 1000.0
                log("api video: %d frames in %.1f s".format(frames, secs))
                respondFile(out, "video/mp4", outFile)
            }, {
                respond(out, 500, "application/json", json("error" to describe(it)))
            })
        }
    }

    private inline fun withPipeline(
        out: OutputStream,
        opts: SwapOptions,
        applySource: Boolean = true,
        block: (SwapOptions) -> Unit,
    ) {
        if (!PipeGuard.acquire("api", ACQUIRE_WAIT_MS)) {
            respond(out, 503, "application/json", json("error" to PipeGuard.busyMessage()))
            return
        }
        try {
            if (!PipeGuard.uninterrupted(lastSeq)) {
                loadedOpts = null
                sourceApplied = false
            }
            lastSeq = PipeGuard.sequence

            val tier = ModelPaths.tier(ctx)
            val missing = ModelPaths.missing(ctx, tier, opts.swapper)
            if (missing.isNotEmpty()) {
                respond(
                    out, 503, "application/json",
                    json("error" to "pipeline unavailable", "missing" to missing)
                )
                return
            }
            if (loadedOpts != opts) {
                val lib = ctx.applicationInfo.nativeLibraryDir
                val ok = NativePipe.init(lib, lib, ModelPaths.dir(ctx).absolutePath, opts)
                ModelPaths.rejectTier(ctx, NativePipe.rejectedTier(), NativePipe.rejectedReason())
                if (!ok) {
                    respond(
                        out, 500, "application/json",
                        json("error" to ("init: " + NativePipe.lastError()))
                    )
                    return
                }
                loadedOpts = opts
                sourceApplied = false
            }
            if (applySource && !sourceApplied) {
                val bgr = sourceBgr
                if (bgr == null) {
                    respond(out, 409, "application/json", json("error" to "POST /source first"))
                    return
                }
                if (!NativePipe.setSource(bgr, sourceW, sourceH)) {
                    respond(
                        out, 500, "application/json",
                        json("error" to "source no longer usable: " + NativePipe.lastError())
                    )
                    return
                }
                sourceApplied = true
            }
            block(opts)
        } finally {
            PipeGuard.release()
        }
    }

    private fun decode(bytes: ByteArray): Bitmap? = runCatching {
        ImageDecoder.decodeBitmap(ImageDecoder.createSource(ByteBuffer.wrap(bytes))) { d, _, _ ->
            d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            d.isMutableRequired = true
        }
    }.getOrNull()

    companion object {
        const val PORT = 8760
        const val MAX_BODY = 64 * 1024 * 1024
        const val MAX_UPLOAD = 512L * 1024 * 1024
        const val READ_TIMEOUT_MS = 120_000
        const val ACQUIRE_WAIT_MS = 15_000L

        private fun appVersion(ctx: Context): String = runCatching {
            ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionName ?: "?"
        }.getOrDefault("?")

        fun lanUrl(ctx: Context): String {
            val ip = runCatching {
                NetworkInterface.getNetworkInterfaces().toList()
                    .filter { it.isUp && !it.isLoopback }
                    .flatMap { it.inetAddresses.toList() }
                    .firstOrNull { !it.isLoopbackAddress && it.hostAddress?.contains('.') == true }
                    ?.hostAddress
            }.getOrNull()
            return "http://" + (ip ?: "127.0.0.1") + ":" + PORT
        }
    }
}

private fun SwapOptions.overrides(q: Map<String, String>): SwapOptions {
    if (q.isEmpty()) return this
    fun f(k: String) = q[k]?.toFloatOrNull()
    fun i(k: String) = q[k]?.toIntOrNull()
    fun b(k: String) = q[k]?.let { it == "1" || it.equals("true", true) }
    return copy(
        weight = f("weight")?.coerceIn(0f, 1f) ?: weight,
        maskBlur = f("blur")?.coerceIn(0f, 1f) ?: maskBlur,
        detectorScore = f("detector")?.coerceIn(0f, 1f) ?: detectorScore,
        pixelBoost = i("boost")?.coerceIn(1, 4) ?: pixelBoost,
        largestOnly = b("largest") ?: largestOnly,
        faceEnhance = b("enhancer") ?: faceEnhance,
        lipSync = b("lip_sync") ?: lipSync,
        faceEdit = b("face_edit") ?: (q["edit"]?.let { true } ?: faceEdit),
        editor = q["edit"]?.let {
            SwapOptions.parseEditor(runCatching { URLDecoder.decode(it, "UTF-8") }.getOrDefault(it))
        } ?: editor,
        enhanceBlend = f("enhance_blend")?.coerceIn(0f, 1f) ?: enhanceBlend,
        outputFps = i("fps")?.coerceIn(0, 240) ?: outputFps,
        swapper = q["swapper"]?.takeIf {
            it == "hyperswap" || it == "hyperswap_1b" || it == "hyperswap_1c"
        } ?: swapper,
    )
}
