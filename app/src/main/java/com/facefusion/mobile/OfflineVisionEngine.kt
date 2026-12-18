package com.facefusion.mobile

import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import android.graphics.Shader
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.facemesh.FaceMesh
import com.google.mlkit.vision.facemesh.FaceMeshDetection
import com.google.mlkit.vision.facemesh.FaceMeshDetector
import com.google.mlkit.vision.facemesh.FaceMeshDetectorOptions
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.Segmenter
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Bundled 100% offline neural vision engine:
 *  - ML Kit 468-point 3D Face Mesh + triangle topology for true 3D contour-locked warping
 *  - ML Kit Neural Selfie Segmentation for foreground/background silhouette awareness
 *  - 4-level Burt-Adelson Laplacian Pyramid multi-band seamless blending
 */
object OfflineVisionEngine {

    data class MeshData(
        val box: RectF,
        val xs: FloatArray,      // 468 x coords
        val ys: FloatArray,      // 468 y coords
        val zs: FloatArray,      // 468 z coords (3D depth)
        val triangles: ShortArray, // 3 * T indices into 0..467
        val ovalXs: FloatArray,
        val ovalYs: FloatArray,
    )

    data class SegMask(
        val width: Int,
        val height: Int,
        val data: FloatArray, // [0f..1f] person foreground probability
    ) {
        fun sample(normX: Float, normY: Float): Float {
            if (width <= 0 || height <= 0 || data.isEmpty()) return 1f
            val fx = (normX.coerceIn(0f, 1f) * (width - 1))
            val fy = (normY.coerceIn(0f, 1f) * (height - 1))
            val x0 = fx.toInt().coerceIn(0, width - 1)
            val y0 = fy.toInt().coerceIn(0, height - 1)
            val x1 = min(x0 + 1, width - 1)
            val y1 = min(y0 + 1, height - 1)
            val wx = fx - x0
            val wy = fy - y0
            val v00 = data[y0 * width + x0]
            val v10 = data[y0 * width + x1]
            val v01 = data[y1 * width + x0]
            val v11 = data[y1 * width + x1]
            val top = v00 + (v10 - v00) * wx
            val bot = v01 + (v11 - v01) * wx
            return (top + (bot - top) * wy).coerceIn(0f, 1f)
        }
    }

    private var meshDetector: FaceMeshDetector? = null
    private var stillSegmenter: Segmenter? = null
    private var streamSegmenter: Segmenter? = null

    private fun getMeshDetector(): FaceMeshDetector {
        meshDetector?.let { return it }
        val opts = FaceMeshDetectorOptions.Builder()
            .setUseCase(FaceMeshDetectorOptions.FACE_MESH)
            .build()
        return FaceMeshDetection.getClient(opts).also { meshDetector = it }
    }

    private fun getSegmenter(stream: Boolean): Segmenter {
        if (stream) {
            streamSegmenter?.let { return it }
            val opts = SelfieSegmenterOptions.Builder()
                .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
                .enableRawSizeMask()
                .build()
            return Segmentation.getClient(opts).also { streamSegmenter = it }
        } else {
            stillSegmenter?.let { return it }
            val opts = SelfieSegmenterOptions.Builder()
                .setDetectorMode(SelfieSegmenterOptions.SINGLE_IMAGE_MODE)
                .enableRawSizeMask()
                .build()
            return Segmentation.getClient(opts).also { stillSegmenter = it }
        }
    }

    fun warmUp() {
        runCatching {
            getMeshDetector()
            getSegmenter(stream = false)
            getSegmenter(stream = true)
        }
    }

    fun detectMeshes(bmp: Bitmap, fallbackOrientations: List<Int> = emptyList()): List<MeshData> {
        val primary = detectMeshesAtRotation(bmp, 0)
        if (primary.isNotEmpty() || fallbackOrientations.isEmpty()) return primary
        for (deg in fallbackOrientations) {
            if (deg == 0) continue
            val m = detectMeshesAtRotation(bmp, deg)
            if (m.isNotEmpty()) return m
        }
        return emptyList()
    }

    fun detectMeshesAtRotation(bmp: Bitmap, rotDeg: Int = 0): List<MeshData> {
        val maxEdge = 1280
        val longEdge = max(bmp.width, bmp.height)
        val scaleToDet = if (longEdge > maxEdge) maxEdge.toFloat() / longEdge else 1f
        val detW = (bmp.width * scaleToDet).roundToInt().coerceAtLeast(16)
        val detH = (bmp.height * scaleToDet).roundToInt().coerceAtLeast(16)

        var scaledBmp: Bitmap? = null
        var rotBmp: Bitmap? = null
        return try {
            val baseBmp = if (scaleToDet < 1f) {
                Bitmap.createScaledBitmap(bmp, detW, detH, true).also { scaledBmp = it }
            } else {
                bmp
            }
            val normDeg = ((rotDeg % 360) + 360) % 360
            val fwdMatrix = Matrix().apply {
                if (scaleToDet < 1f) postScale(baseBmp.width.toFloat() / bmp.width, baseBmp.height.toFloat() / bmp.height)
                if (normDeg != 0) postRotate(normDeg.toFloat())
            }
            val targetForMlKit = if (normDeg != 0) {
                val rMat = Matrix().apply { setRotate(normDeg.toFloat()) }
                Bitmap.createBitmap(baseBmp, 0, 0, baseBmp.width, baseBmp.height, rMat, true).also { rotBmp = it }
            } else {
                baseBmp
            }
            // Account for translation added by Bitmap.createBitmap(..., rMat, true) so invMatrix maps exact pixels back
            val mappedRect = RectF(0f, 0f, bmp.width.toFloat(), bmp.height.toFloat())
            fwdMatrix.mapRect(mappedRect)
            if (normDeg != 0) {
                fwdMatrix.postTranslate(-mappedRect.left, -mappedRect.top)
            }
            val invMatrix = Matrix()
            if (!fwdMatrix.invert(invMatrix)) return emptyList()

            val raw = runCatching {
                val img = InputImage.fromBitmap(targetForMlKit, 0)
                Tasks.await(getMeshDetector().process(img), 3, TimeUnit.SECONDS)
            }.getOrElse { emptyList() }
            if (raw.isEmpty()) return emptyList()

            raw.mapNotNull { fm ->
                val pts = fm.allPoints
                if (pts.size < 468) return@mapNotNull null
                val xs = FloatArray(pts.size)
                val ys = FloatArray(pts.size)
                val zs = FloatArray(pts.size)
                for (p in pts) {
                    val idx = p.index
                    if (idx in xs.indices) {
                        xs[idx] = p.position.x
                        ys[idx] = p.position.y
                        zs[idx] = p.position.z
                    }
                }
                val tris = fm.allTriangles
                val indices = ShortArray(tris.size * 3)
                var ti = 0
                for (tri in tris) {
                    val tp = tri.allPoints
                    if (tp.size == 3) {
                        val i0 = tp[0].index
                        val i1 = tp[1].index
                        val i2 = tp[2].index
                        if (i0 in xs.indices && i1 in xs.indices && i2 in xs.indices) {
                            indices[ti++] = i0.toShort()
                            indices[ti++] = i1.toShort()
                            indices[ti++] = i2.toShort()
                        }
                    }
                }
                val finalIndices = if (ti == indices.size) indices else indices.copyOf(ti)
                if (finalIndices.size < 3) return@mapNotNull null

                val oval = fm.getPoints(FaceMesh.FACE_OVAL)
                val ox = FloatArray(oval.size) { oval[it].position.x }
                val oy = FloatArray(oval.size) { oval[it].position.y }

                val rawMesh = MeshData(
                    box = RectF(fm.boundingBox),
                    xs = xs,
                    ys = ys,
                    zs = zs,
                    triangles = finalIndices,
                    ovalXs = ox,
                    ovalYs = oy,
                )
                if (normDeg != 0 || scaleToDet < 1f) transformMesh(rawMesh, invMatrix) else rawMesh
            }
        } catch (_: Throwable) {
            emptyList()
        } finally {
            rotBmp?.recycle()
            scaledBmp?.recycle()
        }
    }

    fun transformMesh(mesh: MeshData, matrix: Matrix): MeshData {
        val n = mesh.xs.size
        val pts = FloatArray(n * 2)
        for (i in 0 until n) {
            pts[i * 2] = mesh.xs[i]
            pts[i * 2 + 1] = mesh.ys[i]
        }
        matrix.mapPoints(pts)
        val nxs = FloatArray(n) { pts[it * 2] }
        val nys = FloatArray(n) { pts[it * 2 + 1] }

        val on = mesh.ovalXs.size
        val opts = FloatArray(on * 2)
        for (i in 0 until on) {
            opts[i * 2] = mesh.ovalXs[i]
            opts[i * 2 + 1] = mesh.ovalYs[i]
        }
        matrix.mapPoints(opts)
        val nox = FloatArray(on) { opts[it * 2] }
        val noy = FloatArray(on) { opts[it * 2 + 1] }

        val box = RectF(mesh.box)
        matrix.mapRect(box)
        return MeshData(
            box = box,
            xs = nxs,
            ys = nys,
            zs = mesh.zs.copyOf(),
            triangles = mesh.triangles,
            ovalXs = nox,
            ovalYs = noy,
        )
    }

    fun matchMeshToBox(meshes: List<MeshData>, box: RectF): MeshData? {
        if (meshes.isEmpty()) return null
        val cx = box.centerX()
        val cy = box.centerY()
        val maxDist = hypot(box.width(), box.height()) * 0.45f
        return meshes.minByOrNull { hypot(it.box.centerX() - cx, it.box.centerY() - cy) }
            ?.takeIf { hypot(it.box.centerX() - cx, it.box.centerY() - cy) <= maxDist }
    }

    fun segmentPerson(bmp: Bitmap, stream: Boolean): SegMask? {
        val maxEdge = 1024
        val longEdge = max(bmp.width, bmp.height)
        var scaled: Bitmap? = null
        return try {
            val segBmp = if (longEdge > maxEdge) {
                val s = maxEdge.toFloat() / longEdge
                val sw = (bmp.width * s).roundToInt().coerceAtLeast(16)
                val sh = (bmp.height * s).roundToInt().coerceAtLeast(16)
                Bitmap.createScaledBitmap(bmp, sw, sh, true).also { scaled = it }
            } else {
                bmp
            }
            val mask = runCatching {
                val img = InputImage.fromBitmap(segBmp, 0)
                Tasks.await(getSegmenter(stream).process(img), 2, TimeUnit.SECONDS)
            }.getOrNull() ?: return null

            val w = mask.width
            val h = mask.height
            if (w <= 0 || h <= 0) return null
            val buf = mask.buffer.duplicate().order(ByteOrder.nativeOrder())
            buf.rewind()
            val total = w * h
            val arr = FloatArray(total)
            val fb = buf.asFloatBuffer()
            if (fb.remaining() >= total) {
                fb.get(arr)
            } else {
                val avail = min(fb.remaining(), total)
                for (i in 0 until avail) arr[i] = fb.get()
            }
            SegMask(w, h, arr)
        } catch (_: Throwable) {
            null
        } finally {
            scaled?.recycle()
        }
    }

    /**
     * Warps [sourcePatch] onto a newly allocated [pw] x [ph] bitmap using exact 468-point
     * 3D FaceMesh triangle topology mapped to local target coordinates via [toLocal].
     *
     * Returns null if vertex count mismatch prevents triangle warping.
     */
    fun warpWith3DFaceMesh(
        sourcePatch: Bitmap,
        sourceMesh: MeshData,
        targetMesh: MeshData,
        pw: Int,
        ph: Int,
        toLocal: (PointF) -> PointF,
    ): Bitmap? {
        val count = min(sourceMesh.xs.size, targetMesh.xs.size)
        if (count < 468 || targetMesh.triangles.size < 3) return null

        val verts = FloatArray(count * 2)
        val texs = FloatArray(count * 2)
        for (i in 0 until count) {
            val lp = toLocal(PointF(targetMesh.xs[i], targetMesh.ys[i]))
            verts[i * 2] = lp.x
            verts[i * 2 + 1] = lp.y
            texs[i * 2] = sourceMesh.xs[i].coerceIn(0f, sourcePatch.width.toFloat())
            texs[i * 2 + 1] = sourceMesh.ys[i].coerceIn(0f, sourcePatch.height.toFloat())
        }

        val out = Bitmap.createBitmap(pw, ph, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
            shader = BitmapShader(sourcePatch, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
        }
        canvas.drawVertices(
            Canvas.VertexMode.TRIANGLES,
            verts.size,
            verts,
            0,
            texs,
            0,
            null,
            0,
            targetMesh.triangles,
            0,
            targetMesh.triangles.size,
            paint,
        )
        return out
    }

    /**
     * Computes foreground occlusion attenuation for hair bangs, dark glasses rims, or
     * extreme non-skin contrast inside the face oval so foreground elements show through.
     */
    fun applyOcclusionAwareness(
        alphaMask: FloatArray,
        tgtY: FloatArray,
        tgtCb: FloatArray,
        tgtCr: FloatArray,
        meanTY: Float,
        meanTCb: Float,
        meanTCr: Float,
        pw: Int,
        ph: Int,
    ) {
        for (y in 0 until ph) {
            val ny = y.toFloat() / ph
            val rowOff = y * pw
            for (x in 0 until pw) {
                val i = rowOff + x
                val a = alphaMask[i]
                if (a <= 0.02f) continue

                // Chroma distance from target face skin mean
                val dChroma = hypot(tgtCb[i] - meanTCb, tgtCr[i] - meanTCr)
                val lumDiff = tgtY[i] - meanTY

                // Hair bangs / hairline occlusions along top 28% of face box
                if (ny < 0.28f && lumDiff < -34f && dChroma > 10f) {
                    val keepOrig = ((-lumDiff - 34f) / 48f).coerceIn(0f, 0.85f)
                    alphaMask[i] = a * (1f - keepOrig)
                } else if (ny in 0.25f..0.52f && dChroma > 24f && lumDiff < -45f) {
                    // Strong dark eyeglass frame outside pupil core
                    val frameKeep = ((dChroma - 24f) / 36f).coerceIn(0f, 0.65f)
                    alphaMask[i] = a * (1f - frameKeep)
                }
            }
        }
    }

    /**
     * Extra photorealistic refinement layer: transfers subtle target skin-pore micro-texture and
     * specular highlight sheen from [tgtY] into [adjY] across cheek/forehead/chin regions while
     * suppressing ghosting over swapped eyes and mouth so skin matches native camera grain.
     */
    fun injectHighFreqSkinDetail(
        adjY: FloatArray,
        tgtY: FloatArray,
        alphaMask: FloatArray,
        pw: Int,
        ph: Int,
        strength: Float,
    ) {
        if (pw < 5 || ph < 5 || strength <= 0.01f) return
        val out = adjY.copyOf()
        for (y in 1 until ph - 1) {
            val ny = y.toFloat() / ph
            // Protect swapped eyes/brows (0.27..0.46) and mouth (0.66..0.82) from target crease ghosting
            val eyeProtect = if (ny in 0.27f..0.46f) 0.25f else 1f
            val mouthProtect = if (ny in 0.66f..0.82f) 0.25f else 1f
            val featureWeight = min(eyeProtect, mouthProtect)
            val r0 = (y - 1) * pw
            val r1 = y * pw
            val r2 = (y + 1) * pw
            for (x in 1 until pw - 1) {
                val i = r1 + x
                val a = alphaMask[i]
                if (a <= 0.15f) continue
                val localMeanT = (
                    tgtY[r0 + x - 1] + tgtY[r0 + x] + tgtY[r0 + x + 1] +
                    tgtY[r1 + x - 1] + tgtY[i] + tgtY[r1 + x + 1] +
                    tgtY[r2 + x - 1] + tgtY[r2 + x] + tgtY[r2 + x + 1]
                ) / 9f
                val highFreq = (tgtY[i] - localMeanT).coerceIn(-16f, 16f)
                out[i] = (adjY[i] + highFreq * strength * featureWeight * a).coerceIn(0f, 255f)
            }
        }
        out.copyInto(adjY)
    }

    /**
     * Burt-Adelson 4-level Multi-Band Laplacian Pyramid seamless blending.
     *
     * Fuses coarse lighting/skin-tone smoothly across a broad mask band while preserving
     * crisp facial structure and skin micro-texture inside the core mask, eliminating
     * hard edges and "pasted sticker" seams.
     */
    fun laplacianPyramidBlend(
        srcR: FloatArray, srcG: FloatArray, srcB: FloatArray,
        tgtR: FloatArray, tgtG: FloatArray, tgtB: FloatArray,
        mask: FloatArray,
        w: Int,
        h: Int,
    ): IntArray {
        val out = IntArray(w * h)
        if (w < 16 || h < 16) {
            for (i in out.indices) {
                val a = mask[i].coerceIn(0f, 1f)
                val r = (tgtR[i] + (srcR[i] - tgtR[i]) * a).roundToInt().coerceIn(0, 255)
                val g = (tgtG[i] + (srcG[i] - tgtG[i]) * a).roundToInt().coerceIn(0, 255)
                val b = (tgtB[i] + (srcB[i] - tgtB[i]) * a).roundToInt().coerceIn(0, 255)
                out[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            return out
        }

        val levels = if (min(w, h) >= 48) 4 else 3
        val widths = IntArray(levels)
        val heights = IntArray(levels)
        widths[0] = w
        heights[0] = h
        for (l in 1 until levels) {
            widths[l] = max(4, (widths[l - 1] + 1) / 2)
            heights[l] = max(4, (heights[l - 1] + 1) / 2)
        }

        // Gaussian pyramids for mask and RGB channels
        val gMask = Array(levels) { FloatArray(0) }
        val gSrcR = Array(levels) { FloatArray(0) }
        val gSrcG = Array(levels) { FloatArray(0) }
        val gSrcB = Array(levels) { FloatArray(0) }
        val gTgtR = Array(levels) { FloatArray(0) }
        val gTgtG = Array(levels) { FloatArray(0) }
        val gTgtB = Array(levels) { FloatArray(0) }

        gMask[0] = mask
        gSrcR[0] = srcR; gSrcG[0] = srcG; gSrcB[0] = srcB
        gTgtR[0] = tgtR; gTgtG[0] = tgtG; gTgtB[0] = tgtB

        for (l in 1 until levels) {
            val pw = widths[l - 1]
            val ph = heights[l - 1]
            val cw = widths[l]
            val ch = heights[l]
            gMask[l] = downsample5Tap(gMask[l - 1], pw, ph, cw, ch)
            gSrcR[l] = downsample5Tap(gSrcR[l - 1], pw, ph, cw, ch)
            gSrcG[l] = downsample5Tap(gSrcG[l - 1], pw, ph, cw, ch)
            gSrcB[l] = downsample5Tap(gSrcB[l - 1], pw, ph, cw, ch)
            gTgtR[l] = downsample5Tap(gTgtR[l - 1], pw, ph, cw, ch)
            gTgtG[l] = downsample5Tap(gTgtG[l - 1], pw, ph, cw, ch)
            gTgtB[l] = downsample5Tap(gTgtB[l - 1], pw, ph, cw, ch)
        }

        // Coarsest residual blend
        val top = levels - 1
        var recR = blendPlane(gSrcR[top], gTgtR[top], gMask[top])
        var recG = blendPlane(gSrcG[top], gTgtG[top], gMask[top])
        var recB = blendPlane(gSrcB[top], gTgtB[top], gMask[top])

        // Reconstruct from coarse to fine: rec = upsample(rec) + (L_tgt + mask * (L_src - L_tgt))
        for (l in levels - 2 downTo 0) {
            val cw = widths[l]
            val ch = heights[l]
            val nw = widths[l + 1]
            val nh = heights[l + 1]

            val upRecR = upsampleBilinear(recR, nw, nh, cw, ch)
            val upRecG = upsampleBilinear(recG, nw, nh, cw, ch)
            val upRecB = upsampleBilinear(recB, nw, nh, cw, ch)

            val upSrcR = upsampleBilinear(gSrcR[l + 1], nw, nh, cw, ch)
            val upSrcG = upsampleBilinear(gSrcG[l + 1], nw, nh, cw, ch)
            val upSrcB = upsampleBilinear(gSrcB[l + 1], nw, nh, cw, ch)

            val upTgtR = upsampleBilinear(gTgtR[l + 1], nw, nh, cw, ch)
            val upTgtG = upsampleBilinear(gTgtG[l + 1], nw, nh, cw, ch)
            val upTgtB = upsampleBilinear(gTgtB[l + 1], nw, nh, cw, ch)

            val m = gMask[l]
            val sR = gSrcR[l]; val sG = gSrcG[l]; val sB = gSrcB[l]
            val tR = gTgtR[l]; val tG = gTgtG[l]; val tB = gTgtB[l]

            val n = cw * ch
            val nextR = FloatArray(n)
            val nextG = FloatArray(n)
            val nextB = FloatArray(n)
            for (i in 0 until n) {
                val a = m[i].coerceIn(0f, 1f)
                val lSrcR = sR[i] - upSrcR[i]
                val lTgtR = tR[i] - upTgtR[i]
                nextR[i] = upRecR[i] + lTgtR + (lSrcR - lTgtR) * a

                val lSrcG = sG[i] - upSrcG[i]
                val lTgtG = tG[i] - upTgtG[i]
                nextG[i] = upRecG[i] + lTgtG + (lSrcG - lTgtG) * a

                val lSrcB = sB[i] - upSrcB[i]
                val lTgtB = tB[i] - upTgtB[i]
                nextB[i] = upRecB[i] + lTgtB + (lSrcB - lTgtB) * a
            }
            recR = nextR; recG = nextG; recB = nextB
        }

        for (i in out.indices) {
            val r = recR[i].roundToInt().coerceIn(0, 255)
            val g = recG[i].roundToInt().coerceIn(0, 255)
            val b = recB[i].roundToInt().coerceIn(0, 255)
            out[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return out
    }

    private fun blendPlane(src: FloatArray, tgt: FloatArray, mask: FloatArray): FloatArray {
        val out = FloatArray(src.size)
        for (i in src.indices) {
            val a = mask[i].coerceIn(0f, 1f)
            out[i] = tgt[i] + (src[i] - tgt[i]) * a
        }
        return out
    }

    private fun downsample5Tap(src: FloatArray, sw: Int, sh: Int, dw: Int, dh: Int): FloatArray {
        val horiz = FloatArray(sw * sh)
        for (y in 0 until sh) {
            val row = y * sw
            for (x in 0 until sw) {
                val xm2 = max(0, x - 2)
                val xm1 = max(0, x - 1)
                val xp1 = min(sw - 1, x + 1)
                val xp2 = min(sw - 1, x + 2)
                horiz[row + x] = (
                    src[row + xm2] +
                    src[row + xm1] * 4f +
                    src[row + x] * 6f +
                    src[row + xp1] * 4f +
                    src[row + xp2]
                ) * (1f / 16f)
            }
        }
        val out = FloatArray(dw * dh)
        for (dy in 0 until dh) {
            val sy = min(sh - 1, dy * 2)
            val ym2 = max(0, sy - 2) * sw
            val ym1 = max(0, sy - 1) * sw
            val y0 = sy * sw
            val yp1 = min(sh - 1, sy + 1) * sw
            val yp2 = min(sh - 1, sy + 2) * sw
            val outRow = dy * dw
            for (dx in 0 until dw) {
                val sx = min(sw - 1, dx * 2)
                out[outRow + dx] = (
                    horiz[ym2 + sx] +
                    horiz[ym1 + sx] * 4f +
                    horiz[y0 + sx] * 6f +
                    horiz[yp1 + sx] * 4f +
                    horiz[yp2 + sx]
                ) * (1f / 16f)
            }
        }
        return out
    }

    private fun upsampleBilinear(src: FloatArray, sw: Int, sh: Int, dw: Int, dh: Int): FloatArray {
        val out = FloatArray(dw * dh)
        val scaleX = if (dw > 1) (sw - 1).toFloat() / (dw - 1) else 0f
        val scaleY = if (dh > 1) (sh - 1).toFloat() / (dh - 1) else 0f
        for (dy in 0 until dh) {
            val fy = dy * scaleY
            val y0 = fy.toInt().coerceIn(0, sh - 1)
            val y1 = min(y0 + 1, sh - 1)
            val wy = fy - y0
            val r0 = y0 * sw
            val r1 = y1 * sw
            val outRow = dy * dw
            for (dx in 0 until dw) {
                val fx = dx * scaleX
                val x0 = fx.toInt().coerceIn(0, sw - 1)
                val x1 = min(x0 + 1, sw - 1)
                val wx = fx - x0
                val v00 = src[r0 + x0]
                val v10 = src[r0 + x1]
                val v01 = src[r1 + x0]
                val v11 = src[r1 + x1]
                val top = v00 + (v10 - v00) * wx
                val bot = v01 + (v11 - v01) * wx
                out[outRow + dx] = top + (bot - top) * wy
            }
        }
        return out
    }
}
