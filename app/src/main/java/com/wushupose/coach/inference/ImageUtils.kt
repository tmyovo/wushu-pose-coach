package com.wushupose.coach.inference

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * Reusable image preprocessing helpers for CameraX / Video frames -> YOLO letterbox NCHW tensor.
 * Includes a pure-Kotlin YUV_420_888 decoder so live camera analysis never depends on vendor-fragile
 * RGBA_8888 ImageWriter / libimage_processing_util_jni.so paths across Android 8–16 devices.
 */
object ImageUtils {

    private const val LETTERBOX_BG_COLOR: Int = 0xFF727272.toInt()

    fun rotateBitmapIfNeeded(source: Bitmap, rotationDegrees: Int): Bitmap {
        val normalized = ((rotationDegrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    /**
     * Converts a CameraX [ImageProxy] (YUV_420_888 or RGBA_8888 fallback) into a compact upright
     * ARGB_8888 Bitmap (longest edge <= [maxEdge]) without invoking native YUV JNI converters.
     */
    fun imageProxyToUprightBitmap(imageProxy: ImageProxy, maxEdge: Int = 640): Bitmap? {
        val rotation = imageProxy.imageInfo.rotationDegrees
        val rawBitmap: Bitmap = when (imageProxy.format) {
            ImageFormat.YUV_420_888 -> yuv420ImageProxyToBitmap(imageProxy, maxEdge) ?: return null
            else -> {
                val bmp = runCatching { imageProxy.toBitmap() }.getOrNull() ?: return null
                downscaleIfNeeded(bmp, maxEdge)
            }
        }
        val upright = rotateBitmapIfNeeded(rawBitmap, rotation)
        if (upright !== rawBitmap) {
            rawBitmap.recycle()
        }
        return upright
    }

    private fun yuv420ImageProxyToBitmap(imageProxy: ImageProxy, maxEdge: Int): Bitmap? {
        val planes = imageProxy.planes
        if (planes.size < 3) return null

        val srcW = imageProxy.width
        val srcH = imageProxy.height
        if (srcW <= 0 || srcH <= 0) return null

        val scale = min(1f, maxEdge.toFloat() / max(srcW, srcH))
        val outW = max(2, (srcW * scale).toInt())
        val outH = max(2, (srcH * scale).toInt())

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        val yBytes = bufferToByteArray(yPlane.buffer)
        val uBytes = bufferToByteArray(uPlane.buffer)
        val vBytes = bufferToByteArray(vPlane.buffer)

        val argb = yuv420ToArgbPixels(
            yBytes = yBytes,
            uBytes = uBytes,
            vBytes = vBytes,
            srcWidth = srcW,
            srcHeight = srcH,
            yRowStride = yPlane.rowStride,
            yPixelStride = yPlane.pixelStride,
            uRowStride = uPlane.rowStride,
            uPixelStride = uPlane.pixelStride,
            vRowStride = vPlane.rowStride,
            vPixelStride = vPlane.pixelStride,
            outWidth = outW,
            outHeight = outH
        )

        return Bitmap.createBitmap(argb, outW, outH, Bitmap.Config.ARGB_8888)
    }

    /**
     * Pure-Kotlin bounds-safe YUV_420_888 -> ARGB_8888 converter with on-the-fly downsampling.
     * Supports planar I420 (pixelStride=1), semi-planar NV12/NV21 (pixelStride=2), and padded OEM strides.
     */
    fun yuv420ToArgbPixels(
        yBytes: ByteArray,
        uBytes: ByteArray,
        vBytes: ByteArray,
        srcWidth: Int,
        srcHeight: Int,
        yRowStride: Int,
        yPixelStride: Int,
        uRowStride: Int,
        uPixelStride: Int,
        vRowStride: Int,
        vPixelStride: Int,
        outWidth: Int,
        outHeight: Int
    ): IntArray {
        val out = IntArray(outWidth * outHeight)
        if (yBytes.isEmpty() || uBytes.isEmpty() || vBytes.isEmpty()) return out

        val yMax = yBytes.size - 1
        val uMax = uBytes.size - 1
        val vMax = vBytes.size - 1

        val xMap = IntArray(outWidth) { ox ->
            ((ox.toLong() * srcWidth) / outWidth).toInt().coerceIn(0, srcWidth - 1)
        }

        var outIdx = 0
        for (oy in 0 until outHeight) {
            val sy = ((oy.toLong() * srcHeight) / outHeight).toInt().coerceIn(0, srcHeight - 1)
            val yRowOff = sy * yRowStride
            val uvRow = sy ushr 1
            val uRowOff = uvRow * uRowStride
            val vRowOff = uvRow * vRowStride

            for (ox in 0 until outWidth) {
                val sx = xMap[ox]
                val yIdx = (yRowOff + sx * yPixelStride).coerceIn(0, yMax)
                val uvCol = sx ushr 1
                val uIdx = (uRowOff + uvCol * uPixelStride).coerceIn(0, uMax)
                val vIdx = (vRowOff + uvCol * vPixelStride).coerceIn(0, vMax)

                val y = (yBytes[yIdx].toInt() and 0xFF)
                val u = (uBytes[uIdx].toInt() and 0xFF) - 128
                val v = (vBytes[vIdx].toInt() and 0xFF) - 128

                // Fast integer BT.601 YUV -> RGB
                val y1192 = 1192 * max(0, y - 16)
                var r = (y1192 + 1634 * v) shr 10
                var g = (y1192 - 833 * v - 400 * u) shr 10
                var b = (y1192 + 2066 * u) shr 10

                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255

                out[outIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return out
    }

    private fun bufferToByteArray(buffer: ByteBuffer): ByteArray {
        val dup = buffer.duplicate()
        dup.rewind()
        val bytes = ByteArray(dup.remaining())
        dup.get(bytes)
        return bytes
    }

    private fun downscaleIfNeeded(src: Bitmap, maxEdge: Int): Bitmap {
        val longest = max(src.width, src.height)
        if (longest <= maxEdge) return src
        val scale = maxEdge.toFloat() / longest
        val w = max(2, (src.width * scale).toInt())
        val h = max(2, (src.height * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(src, w, h, true)
        if (scaled !== src) src.recycle()
        return scaled
    }

    fun computeLetterbox(srcWidth: Int, srcHeight: Int, inputWidth: Int, inputHeight: Int): LetterboxInfo {
        val scale = min(inputWidth.toFloat() / srcWidth, inputHeight.toFloat() / srcHeight)
        val newW = srcWidth * scale
        val newH = srcHeight * scale
        val padX = (inputWidth - newW) * 0.5f
        val padY = (inputHeight - newH) * 0.5f
        return LetterboxInfo(
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            scale = scale,
            padX = padX,
            padY = padY,
            srcWidth = srcWidth,
            srcHeight = srcHeight
        )
    }

    /**
     * Renders [src] into [letterboxBitmap] with gray letterbox padding and converts pixels to
     * NCHW float32 normalized [0, 1] inside [outFloatArray].
     */
    fun bitmapToLetterboxNchw(
        src: Bitmap,
        inputWidth: Int,
        inputHeight: Int,
        letterboxBitmap: Bitmap,
        pixelScratch: IntArray,
        outFloatArray: FloatArray
    ): LetterboxInfo {
        val info = computeLetterbox(src.width, src.height, inputWidth, inputHeight)
        val canvas = Canvas(letterboxBitmap)
        canvas.drawColor(LETTERBOX_BG_COLOR)
        val dstRect = RectF(
            info.padX,
            info.padY,
            info.padX + src.width * info.scale,
            info.padY + src.height * info.scale
        )
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, null, dstRect, paint)

        letterboxBitmap.getPixels(pixelScratch, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        val planeSize = inputWidth * inputHeight
        val inv255 = 1f / 255f
        for (i in 0 until planeSize) {
            val px = pixelScratch[i]
            outFloatArray[i] = ((px shr 16) and 0xFF) * inv255
            outFloatArray[planeSize + i] = ((px shr 8) and 0xFF) * inv255
            outFloatArray[planeSize * 2 + i] = (px and 0xFF) * inv255
        }
        return info
    }

    /**
     * Converts a Bitmap (downsampled if large) into a compact grayscale [LumaFrame] for fast
     * wrist-extension weapon edge analysis (< 1 ms per frame).
     */
    fun bitmapToLumaFrame(bitmap: Bitmap, maxDim: Int = 360): LumaFrame {
        val scale = min(1f, maxDim.toFloat() / maxOf(bitmap.width, bitmap.height))
        val targetW = maxOf(1, (bitmap.width * scale).toInt())
        val targetH = maxOf(1, (bitmap.height * scale).toInt())
        val working = if (scale < 0.99f) {
            Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
        } else {
            bitmap
        }
        val pixels = IntArray(targetW * targetH)
        working.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)
        if (working !== bitmap) {
            working.recycle()
        }
        val luma = ByteArray(targetW * targetH)
        for (i in pixels.indices) {
            val px = pixels[i]
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            // ITU-R BT.601 integer luminance
            luma[i] = ((77 * r + 150 * g + 29 * b) shr 8).toByte()
        }
        return LumaFrame(
            width = targetW,
            height = targetH,
            srcWidth = bitmap.width,
            srcHeight = bitmap.height,
            luma = luma
        )
    }
}
