package com.facefusion.mobile

import android.os.SystemClock
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock

/**
 * Serializes access to the shared pipeline across Preview, Swap, Live, Player, and API.
 */
object PipeGuard {

    private val lock = ReentrantLock()
    @Volatile var holder: String? = null
        private set
    @Volatile var sequence: Int = 0
        private set

    fun acquire(who: String, waitMs: Long = 0L): Boolean {
        val ok = if (waitMs <= 0L) lock.tryLock()
                 else try { lock.tryLock(waitMs, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) { false }
        if (!ok) return false
        holder = who
        sequence++
        return true
    }

    fun release() {
        if (lock.isHeldByCurrentThread) {
            holder = null
            lock.unlock()
        }
    }

    fun uninterrupted(sinceSeq: Int): Boolean = sequence == sinceSeq

    fun busyMessage(): String = "busy (${holder ?: "unknown"})"

    fun sleepQuiet(ms: Long) = SystemClock.sleep(ms)
}
