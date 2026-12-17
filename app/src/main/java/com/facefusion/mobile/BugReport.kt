package com.facefusion.mobile

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.content.Intent
import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Captures uncaught exceptions and recent system process exit history so the user can compose
 * and share an on-demand diagnostic report via ACTION_SEND.
 */
object BugReport {

    private const val CRASH = "last_crash.txt"
    private const val MAX_TRACE_CHARS = 12 * 1024
    private const val MAX_SHARE_CHARS = 128 * 1024

    fun install(context: Context) {
        val app = context.applicationContext
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            runCatching {
                File(app.filesDir, CRASH).writeText(
                    "when   : ${stamp()}\nthread : ${thread.name}\n\n" +
                        error.stackTraceToString()
                )
            }
            previous?.uncaughtException(thread, error)
        }
    }

    fun crashFile(context: Context) = File(context.filesDir, CRASH)

    fun hasCrash(context: Context) = crashFile(context).canRead()

    fun clearCrash(context: Context) {
        crashFile(context).delete()
    }

    private fun stamp() =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())

    private fun stamp(millis: Long) =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date(millis))

    private fun exitHistory(context: Context): String {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            ?: return "(no ActivityManager)"
        val infos = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                am.getHistoricalProcessExitReasons(context.packageName, 0, 6)
            } else {
                emptyList()
            }
        }.getOrNull() ?: return "(unavailable)"
        if (infos.isEmpty()) return "(nothing recorded)"

        val sb = StringBuilder()
        for (i in infos) {
            sb.append("  ").append(stamp(i.timestamp)).append("  ").append(reasonName(i.reason))
            if (i.status != 0) sb.append(" status=").append(i.status)
            i.description?.let { if (it.isNotBlank()) sb.append("  ").append(it) }
            sb.appendLine()
            if (i.reason == ApplicationExitInfo.REASON_CRASH_NATIVE ||
                i.reason == ApplicationExitInfo.REASON_ANR
            ) {
                trace(i)?.let { sb.append(it) }
            }
        }
        return sb.toString()
    }

    private fun reasonName(reason: Int) = when (reason) {
        ApplicationExitInfo.REASON_ANR -> "ANR"
        ApplicationExitInfo.REASON_CRASH -> "crash (JVM)"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH (native)"
        ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "dependency died"
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "excessive resource use"
        ApplicationExitInfo.REASON_EXIT_SELF -> "exited itself"
        ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "init failure"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "low memory"
        ApplicationExitInfo.REASON_OTHER -> "other"
        ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "permission change"
        ApplicationExitInfo.REASON_SIGNALED -> "signalled"
        ApplicationExitInfo.REASON_USER_REQUESTED -> "user closed it"
        ApplicationExitInfo.REASON_USER_STOPPED -> "user stopped it"
        else -> "reason $reason"
    }

    private fun trace(info: ApplicationExitInfo): String? {
        val bytes = runCatching {
            info.traceInputStream?.use { it.readBytes() }
        }.getOrNull() ?: return null
        if (bytes.isEmpty()) return null

        val nl = 10.toByte()
        val printable = bytes.count { (it >= 0x20 && it < 0x7F) || it == nl }
        val text = if (printable > bytes.size / 10 * 9) {
            String(bytes, Charsets.UTF_8)
        } else {
            val out = StringBuilder()
            val run = StringBuilder()
            fun flush() {
                if (run.length >= 8) out.append("    ").append(run).appendLine()
                run.setLength(0)
            }
            for (b in bytes) {
                val c = b.toInt() and 0xFF
                if (c in 0x20..0x7E) run.append(c.toChar()) else flush()
            }
            flush()
            out.toString()
        }
        if (text.isBlank()) return null
        val body = if (text.length <= MAX_TRACE_CHARS) {
            text
        } else {
            text.take(MAX_TRACE_CHARS) + "    ... [trace truncated] ..."
        }
        return "  -- trace --" + System.lineSeparator() + body.trimEnd('\n') +
            System.lineSeparator()
    }

    fun compose(
        context: Context,
        log: String,
        device: String,
        models: List<String>,
        status: String,
    ): String {
        val v = runCatching {
            val pi = context.packageManager.getPackageInfo(context.packageName, 0)
            val code = if (Build.VERSION.SDK_INT >= 28) pi.longVersionCode
            else @Suppress("DEPRECATION") pi.versionCode.toLong()
            pi.versionName + " (" + code + ")"
        }.getOrNull() ?: "?"
        val sb = StringBuilder()
        sb.append("FaceCraft bug report\n")
        sb.append("generated : ").append(stamp()).append('\n')
        sb.append("app       : ").append(v).append('\n')
        sb.append("device    : ").append(Build.MANUFACTURER).append(' ').append(Build.MODEL)
            .append("  (Android ").append(Build.VERSION.RELEASE)
            .append(", API ").append(Build.VERSION.SDK_INT).append(")\n")
        sb.append("runtime   : ").append(device).append('\n')
        if (status.isNotEmpty()) sb.append("status    : ").append(status).append('\n')

        sb.append("\n-- capabilities --\n")
        if (models.isEmpty()) sb.append("(none)\n")
        else models.forEach { sb.append("  ").append(it).append('\n') }

        sb.append("\n-- run log --\n")
        sb.append(if (log.isBlank()) "(empty)\n" else log)

        val crash = crashFile(context)
        if (crash.canRead()) {
            sb.append("\n-- last crash --\n")
            sb.append(runCatching { crash.readText() }.getOrDefault("(unreadable)"))
        }

        sb.append("\n-- how this app last died (system record) --\n")
        sb.append(runCatching { exitHistory(context) }.getOrDefault("(unavailable)"))
        sb.append('\n')
        return sb.toString()
    }

    fun share(context: Context, text: String): String? {
        val body = if (text.length <= MAX_SHARE_CHARS) {
            text
        } else {
            val half = MAX_SHARE_CHARS / 2
            text.take(half) + "\n\n... [" + (text.length - MAX_SHARE_CHARS) +
                " characters omitted] ...\n\n" + text.takeLast(half)
        }
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "FaceCraft bug report")
            putExtra(Intent.EXTRA_TEXT, body)
        }
        return try {
            context.startActivity(Intent.createChooser(send, "Send bug report"))
            null
        } catch (t: Throwable) {
            t.message ?: t.javaClass.simpleName
        }
    }
}
