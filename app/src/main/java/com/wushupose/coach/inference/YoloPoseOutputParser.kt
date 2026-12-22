package com.wushupose.coach.inference

import com.wushupose.coach.model.BoundingBox
import com.wushupose.coach.model.CocoKeypoint
import com.wushupose.coach.model.Keypoint
import com.wushupose.coach.model.PersonDetection
import kotlin.math.max
import kotlin.math.min

/**
 * Geometric letterbox parameters mapping original upright image -> square YOLO input tensor.
 */
data class LetterboxInfo(
    val inputWidth: Int,
    val inputHeight: Int,
    val scale: Float,
    val padX: Float,
    val padY: Float,
    val srcWidth: Int,
    val srcHeight: Int
) {
    fun unmapX(xInModel: Float): Float =
        ((xInModel - padX) / scale).coerceIn(0f, srcWidth.toFloat())

    fun unmapY(yInModel: Float): Float =
        ((yInModel - padY) / scale).coerceIn(0f, srcHeight.toFloat())
}

/**
 * Pure Kotlin decoder for Ultralytics YOLOv8n-pose / YOLO11n-pose ONNX raw outputs.
 * Supports both [1, 56, N] (standard Ultralytics ONNX) and [1, N, 56] layouts, as well as
 * pixel-scale [0, inputSize] and normalized [0, 1] coordinate exports.
 */
object YoloPoseOutputParser {

    private const val CHANNELS_COCO_POSE = 56 // 4 bbox + 1 obj conf + 17 * 3 keypoints

    fun parse(
        rawOutput: FloatArray,
        shape: LongArray,
        letterbox: LetterboxInfo,
        confThreshold: Float = 0.35f,
        nmsIouThreshold: Float = 0.45f,
        maxDetections: Int = 30
    ): List<PersonDetection> {
        if (shape.size < 2 || rawOutput.isEmpty()) return emptyList()

        val dim1: Int
        val dim2: Int
        if (shape.size == 3) {
            dim1 = shape[1].toInt()
            dim2 = shape[2].toInt()
        } else {
            dim1 = shape[0].toInt()
            dim2 = shape[1].toInt()
        }

        val channelsFirst: Boolean
        val numAnchors: Int
        when {
            dim1 == CHANNELS_COCO_POSE -> {
                channelsFirst = true
                numAnchors = dim2
            }
            dim2 == CHANNELS_COCO_POSE -> {
                channelsFirst = false
                numAnchors = dim1
            }
            else -> return emptyList()
        }

        if (rawOutput.size < numAnchors * CHANNELS_COCO_POSE) return emptyList()

        fun read(channel: Int, anchor: Int): Float =
            if (channelsFirst) rawOutput[channel * numAnchors + anchor]
            else rawOutput[anchor * CHANNELS_COCO_POSE + channel]

        val rawCandidates = ArrayList<RawCandidate>(32)
        var maxCoordObserved = 0f

        for (i in 0 until numAnchors) {
            val score = read(4, i)
            if (score < confThreshold) continue

            val cx = read(0, i)
            val cy = read(1, i)
            val bw = read(2, i)
            val bh = read(3, i)
            if (bw <= 0f || bh <= 0f) continue

            maxCoordObserved = max(maxCoordObserved, max(max(cx, cy), max(bw, bh)))
            rawCandidates.add(RawCandidate(i, cx, cy, bw, bh, score))
        }

        if (rawCandidates.isEmpty()) return emptyList()

        // Detect normalized [0..1] vs pixel-scale [0..inputSize]
        val isNormalized = maxCoordObserved <= 1.5f
        val xScale = if (isNormalized) letterbox.inputWidth.toFloat() else 1f
        val yScale = if (isNormalized) letterbox.inputHeight.toFloat() else 1f

        val detections = ArrayList<PersonDetection>(rawCandidates.size)
        for (c in rawCandidates) {
            val cx = c.cx * xScale
            val cy = c.cy * yScale
            val halfW = c.bw * xScale * 0.5f
            val halfH = c.bh * yScale * 0.5f

            val x1 = letterbox.unmapX(cx - halfW)
            val y1 = letterbox.unmapY(cy - halfH)
            val x2 = letterbox.unmapX(cx + halfW)
            val y2 = letterbox.unmapY(cy + halfH)
            if (x2 - x1 < 4f || y2 - y1 < 4f) continue

            val keypoints = ArrayList<Keypoint>(CocoKeypoint.COUNT)
            for (k in 0 until CocoKeypoint.COUNT) {
                val base = 5 + k * 3
                val kx = letterbox.unmapX(read(base, c.anchorIndex) * xScale)
                val ky = letterbox.unmapY(read(base + 1, c.anchorIndex) * yScale)
                val kc = read(base + 2, c.anchorIndex).coerceIn(0f, 1f)
                keypoints.add(Keypoint(kx, ky, kc))
            }

            detections.add(
                PersonDetection(
                    box = BoundingBox(x1, y1, x2, y2),
                    score = c.score.coerceIn(0f, 1f),
                    keypoints = keypoints
                )
            )
        }

        return applyNms(detections, nmsIouThreshold, maxDetections)
    }

    fun applyNms(
        detections: List<PersonDetection>,
        iouThreshold: Float,
        maxDetections: Int
    ): List<PersonDetection> {
        if (detections.size <= 1) return detections
        val sorted = detections.sortedByDescending { it.score }
        val kept = ArrayList<PersonDetection>(min(sorted.size, maxDetections))

        for (candidate in sorted) {
            var suppressed = false
            for (existing in kept) {
                if (candidate.box.iou(existing.box) > iouThreshold) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) {
                kept.add(candidate)
                if (kept.size >= maxDetections) break
            }
        }
        return kept
    }

    private data class RawCandidate(
        val anchorIndex: Int,
        val cx: Float,
        val cy: Float,
        val bw: Float,
        val bh: Float,
        val score: Float
    )
}
