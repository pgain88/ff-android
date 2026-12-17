package com.facefusion.mobile

import android.content.Context
import android.graphics.Bitmap
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Drives the CameraX ImageAnalysis stream, runs the real-time face swap pipeline on each latest
 * upright frame, feeds double-buffered preview bitmaps to Compose, and forwards full-res frames
 * to an active LiveRecorder.
 */
class LiveEngine {

    data class Shot(
        val bitmap: Bitmap?,
        val faces: Int,
        val fps: Double,
        val error: String?,
        val originalBgr: ByteArray? = null,
        val originalW: Int = 0,
        val originalH: Int = 0,
        val faceBoxes: FloatArray? = null,
    )

    @Volatile var faceBoxesEnabled: Boolean = false
    @Volatile var mirrorRecording: Boolean = false
    @Volatile private var faceSnapshotRequested: Boolean = false

    fun requestFaceSnapshot() {
        faceSnapshotRequested = true
    }

    fun cancelFaceSnapshot() {
        faceSnapshotRequested = false
    }

    @Volatile var frontCamera: Boolean = true
    @Volatile var recorder: LiveRecorder? = null
    private var recBuf: ByteArray? = null

    private var nStat = 0
    private var msPump = 0.0

    private var provider: ProcessCameraProvider? = null
    private var exec: ExecutorService? = null

    @Volatile private var running = false

    private val bufs = arrayOfNulls<Bitmap>(2)
    private var bufIx = 0

    private var windowStart = 0L
    private var windowFrames = 0
    @Volatile private var fps = 0.0

    val isRunning: Boolean get() = running

    private val kMaxPreview = 1080

    fun start(ctx: Context, owner: LifecycleOwner, onShot: (Shot) -> Unit) {
        if (running) return
        running = true
        windowStart = System.nanoTime()
        windowFrames = 0
        val e = Executors.newSingleThreadExecutor()
        exec = e
        val future = ProcessCameraProvider.getInstance(ctx)
        future.addListener({
            if (!running) return@addListener
            val p = runCatching { future.get() }.getOrNull()
            if (p == null) {
                onShot(Shot(null, 0, 0.0, "camera unavailable"))
                running = false
                return@addListener
            }
            provider = p
            val resolution = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(1280, 720),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                    )
                )
                .build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolution)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .setOutputImageRotationEnabled(true)
                .build()
            analysis.setAnalyzer(e) { img -> onImage(img, onShot) }
            val want = if (frontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }
            if (!runCatching { p.hasCamera(want) }.getOrDefault(false)) {
                onShot(
                    Shot(
                        null, 0, 0.0,
                        if (frontCamera) "no front camera on this device"
                        else "no back camera on this device"
                    )
                )
                running = false
                return@addListener
            }
            runCatching {
                p.unbindAll()
                p.bindToLifecycle(owner, want, analysis)
                android.util.Log.i("fflive", "granted ${analysis.resolutionInfo?.resolution}")
            }.onFailure {
                onShot(Shot(null, 0, 0.0, "camera: ${it.javaClass.simpleName}"))
                running = false
            }
        }, ContextCompat.getMainExecutor(ctx))
    }

    fun stop(onDrained: (() -> Unit)? = null) {
        running = false
        runCatching { provider?.unbindAll() }
        provider = null
        val e = exec
        exec = null
        bufs[0] = null
        bufs[1] = null
        recBuf = null
        fps = 0.0
        if (e == null) {
            onDrained?.invoke()
            return
        }
        e.shutdown()

        val drained = runCatching {
            e.awaitTermination(2, TimeUnit.SECONDS)
        }.getOrDefault(false)
        if (drained) {
            onDrained?.invoke()
            return
        }

        android.util.Log.w("fflive", "pump did not drain in 2 s; deferring teardown")
        Thread({
            runCatching { e.awaitTermination(30, TimeUnit.SECONDS) }
            onDrained?.invoke()
        }, "live-drain").start()
    }

    private fun onImage(img: ImageProxy, onShot: (Shot) -> Unit) {
        try {
            if (!running) return
            val w = img.width
            val h = img.height
            val p = img.planes

            val scale = maxOf(1, (maxOf(w, h) + kMaxPreview - 1) / kMaxPreview)
            val dw = w / scale
            val dh = h / scale
            bufIx = bufIx xor 1
            var bmp = bufs[bufIx]
            if (bmp == null || bmp.width != dw || bmp.height != dh) {
                bmp = Bitmap.createBitmap(dw, dh, Bitmap.Config.ARGB_8888)
                bufs[bufIx] = bmp
            }

            val rec = recorder
            val takeFaceSnapshot = faceSnapshotRequested
            val wantFaceBoxes = faceBoxesEnabled || takeFaceSnapshot
            val originalOut = if (takeFaceSnapshot) ByteArray(w * h * 3) else null
            val boxesOut = if (wantFaceBoxes) FloatArray(5 * 64) else null
            val t = System.nanoTime()
            val faces = NativePipe.liveFrame(
                p[0].buffer, p[0].rowStride,
                p[1].buffer, p[1].rowStride, p[1].pixelStride,
                p[2].buffer, p[2].rowStride, p[2].pixelStride,
                w, h, bmp, dw, dh,
                mirrorRecording,
                if (rec != null) {
                    val need = w * h * 3
                    var b = recBuf
                    if (b == null || b.size != need) {
                        b = ByteArray(need)
                        recBuf = b
                    }
                    b
                } else {
                    null
                },
                originalOut,
                boxesOut,
            )
            msPump += (System.nanoTime() - t) / 1e6
            if (faces < 0) {
                onShot(Shot(null, 0, fps, NativePipe.lastError()))
                return
            }

            if (rec != null) recBuf?.let { rec.frame(it, w, h) }

            if (++nStat == 30) {
                android.util.Log.i(
                    "fflive",
                    "%dx%d -> %dx%d  pump %.1f ms/frame  faces %d".format(
                        w, h, dw, dh, msPump / 30, faces
                    )
                )
                NativePipe.stageMillis().takeIf { it.isNotEmpty() }
                    ?.let { android.util.Log.i("fflive", "  $it") }
                NativePipe.resetStats()
                nStat = 0
                msPump = 0.0
            }

            ++windowFrames
            val now = System.nanoTime()
            val elapsed = (now - windowStart) / 1e9
            if (elapsed >= 0.5) {
                fps = windowFrames / elapsed
                windowStart = now
                windowFrames = 0
            }
            val boxCount = minOf(faces, boxesOut?.size?.div(5) ?: 0)
            val boxes = if (boxesOut != null) boxesOut.copyOf(boxCount * 5) else null
            if (takeFaceSnapshot && faces > 0) faceSnapshotRequested = false
            onShot(
                Shot(
                    bmp, faces, fps, null,
                    originalOut?.takeIf { faces > 0 }, w, h, boxes
                )
            )
        } catch (t: Throwable) {
            onShot(Shot(null, 0, fps, "${t.javaClass.simpleName}: ${t.message ?: ""}"))
        } finally {
            img.close()
        }
    }
}
