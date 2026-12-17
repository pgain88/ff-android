package com.facefusion.mobile

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.drawable.Icon
import android.os.Build
import android.os.IBinder
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/**
 * Shared progress and cancellation state between the batch runner and the foreground service
 * notification.
 */
object BatchStatus {
    var running by mutableStateOf(false); private set
    @Volatile var index = 0; private set
    @Volatile var total = 0; private set
    @Volatile var name = ""; private set
    @Volatile var cancelled = false

    fun begin(count: Int) {
        running = true
        index = 0
        total = count
        name = ""
        cancelled = false
    }

    fun item(i: Int, itemName: String) {
        index = i
        name = itemName
    }

    fun end() {
        running = false
        index = 0
        total = 0
        name = ""
    }
}

/**
 * Keeps the process alive while a multi-clip batch swap runs and shows progress/cancel in
 * the notification shade.
 */
class BatchService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_CANCEL) {
            BatchStatus.cancelled = true
            return START_NOT_STICKY
        }
        createChannel()
        startForeground(NOTIF_ID, build())
        Thread({
            while (BatchStatus.running) {
                runCatching { Thread.sleep(500) }
                if (!BatchStatus.running) break
                runCatching {
                    getSystemService(NotificationManager::class.java).notify(NOTIF_ID, build())
                }
            }
            runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
            stopSelf()
        }, "batch-notify").start()
        return START_NOT_STICKY
    }

    private fun build(): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val cancel = PendingIntent.getService(
            this, 1, Intent(this, BatchService::class.java).setAction(ACTION_CANCEL),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val b = Notification.Builder(this, CHANNEL)
            .setContentTitle(getString(R.string.notif_batch_title))
            .setContentText(
                if (BatchStatus.total > 0) {
                    getString(
                        R.string.notif_batch_text,
                        BatchStatus.index,
                        BatchStatus.total,
                        BatchStatus.name
                    )
                } else {
                    getString(R.string.notif_batch_title)
                }
            )
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentIntent(open)
            .setOnlyAlertOnce(true)
            .setOngoing(true)
            .setAutoCancel(false)
        if (BatchStatus.total > 0) {
            b.setProgress(BatchStatus.total, BatchStatus.index, false)
        }
        b.addAction(
            Notification.Action.Builder(
                null as Icon?,
                getString(R.string.notif_cancel),
                cancel
            ).build()
        )
        return b.build()
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val ch = NotificationChannel(
            CHANNEL,
            getString(R.string.notif_batch_channel),
            NotificationManager.IMPORTANCE_LOW
        )
        getSystemService(NotificationManager::class.java).createNotificationChannel(ch)
    }

    companion object {
        private const val CHANNEL = "batch_run"
        private const val NOTIF_ID = 1002
        private const val ACTION_CANCEL = "com.facefusion.mobile.CANCEL_BATCH"

        fun start(context: Context) {
            runCatching {
                context.startForegroundService(Intent(context, BatchService::class.java))
            }
        }

        fun stop(context: Context) {
            runCatching { context.stopService(Intent(context, BatchService::class.java)) }
        }
    }
}
