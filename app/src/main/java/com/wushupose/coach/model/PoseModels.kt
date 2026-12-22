package com.wushupose.coach.model

import kotlin.math.max
import kotlin.math.min

/**
 * Standard COCO 17 human pose keypoints emitted by YOLOv8-pose / YOLO11-pose.
 */
enum class CocoKeypoint(val index: Int, val zhName: String) {
    NOSE(0, "鼻"),
    LEFT_EYE(1, "左眼"),
    RIGHT_EYE(2, "右眼"),
    LEFT_EAR(3, "左耳"),
    RIGHT_EAR(4, "右耳"),
    LEFT_SHOULDER(5, "左肩"),
    RIGHT_SHOULDER(6, "右肩"),
    LEFT_ELBOW(7, "左肘"),
    RIGHT_ELBOW(8, "右肘"),
    LEFT_WRIST(9, "左腕"),
    RIGHT_WRIST(10, "右腕"),
    LEFT_HIP(11, "左髋"),
    RIGHT_HIP(12, "右髋"),
    LEFT_KNEE(13, "左膝"),
    RIGHT_KNEE(14, "右膝"),
    LEFT_ANKLE(15, "左踝"),
    RIGHT_ANKLE(16, "右踝");

    companion object {
        const val COUNT = 17
    }
}

data class BoneEdge(val start: Int, val end: Int) {
    fun normalized(): BoneEdge = if (start <= end) this else BoneEdge(end, start)
}

object SkeletonTopology {
    val BONES: List<BoneEdge> = listOf(
        // Head / upper face (lightweight reference)
        BoneEdge(CocoKeypoint.NOSE.index, CocoKeypoint.LEFT_EYE.index),
        BoneEdge(CocoKeypoint.NOSE.index, CocoKeypoint.RIGHT_EYE.index),
        BoneEdge(CocoKeypoint.LEFT_EYE.index, CocoKeypoint.LEFT_EAR.index),
        BoneEdge(CocoKeypoint.RIGHT_EYE.index, CocoKeypoint.RIGHT_EAR.index),
        // Torso
        BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.RIGHT_SHOULDER.index),
        BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_HIP.index),
        BoneEdge(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_HIP.index),
        BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.RIGHT_HIP.index),
        // Left arm
        BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_ELBOW.index),
        BoneEdge(CocoKeypoint.LEFT_ELBOW.index, CocoKeypoint.LEFT_WRIST.index),
        // Right arm
        BoneEdge(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_ELBOW.index),
        BoneEdge(CocoKeypoint.RIGHT_ELBOW.index, CocoKeypoint.RIGHT_WRIST.index),
        // Left leg
        BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.LEFT_KNEE.index),
        BoneEdge(CocoKeypoint.LEFT_KNEE.index, CocoKeypoint.LEFT_ANKLE.index),
        // Right leg
        BoneEdge(CocoKeypoint.RIGHT_HIP.index, CocoKeypoint.RIGHT_KNEE.index),
        BoneEdge(CocoKeypoint.RIGHT_KNEE.index, CocoKeypoint.RIGHT_ANKLE.index)
    )
}

data class Keypoint(
    val x: Float,
    val y: Float,
    val confidence: Float
)

data class BoundingBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    val width: Float get() = max(0f, right - left)
    val height: Float get() = max(0f, bottom - top)
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
    val area: Float get() = width * height

    fun iou(other: BoundingBox): Float {
        val interLeft = max(left, other.left)
        val interTop = max(top, other.top)
        val interRight = min(right, other.right)
        val interBottom = min(bottom, other.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val unionArea = area + other.area - interArea
        return if (unionArea <= 1e-5f) 0f else interArea / unionArea
    }
}

/**
 * Estimated axis of a handheld elongated martial arts weapon (bayonet, rifle, staff, spear, sword).
 */
data class WeaponEstimate(
    val startX: Float,
    val startY: Float,
    val endX: Float,
    val endY: Float,
    /** Directed shaft angle in degrees [-180, 180], 0 = pointing right, -90 = pointing up. */
    val axisAngleDeg: Float,
    /** Angle in degrees [0, 180] between forearm extension and weapon shaft. */
    val wristWeaponAngleDeg: Float,
    /** Detection confidence in [0, 1]. Low confidence causes evaluator to gracefully skip weapon checks. */
    val confidence: Float,
    val methodTag: String
)

data class PersonDetection(
    val box: BoundingBox,
    val score: Float,
    val keypoints: List<Keypoint>,
    val weapon: WeaponEstimate? = null
)

data class TrackedPerson(
    val trackId: Int,
    val box: BoundingBox,
    val score: Float,
    val keypoints: List<Keypoint>,
    val weapon: WeaponEstimate? = null,
    val ageFrames: Int = 1,
    val coastingFrames: Int = 0
) {
    val label: String get() = "P$trackId"
}
