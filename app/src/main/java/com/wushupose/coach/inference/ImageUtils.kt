package com.wushupose.coach.inference

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import kotlin.math.min

/**
 * Reusable image preprocessing helpers for CameraX / Video frames -> YOLO letterbox NCHW tensor.
 */
object ImageUtils {

    private val letterboxBgColor = Color.rgb(114, 114, 114)

    fun rotateBitmapIfNeeded(source: Bitmap, rotationDegrees: Int): Bitmap {
        val normalized = ((rotationDegrees % 360) + 360) % 360
        if (normalized == 0) return source
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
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
        canvas.drawColor(letterboxBgColor)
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
