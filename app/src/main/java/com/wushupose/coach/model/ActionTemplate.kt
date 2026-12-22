package com.wushupose.coach.model

/**
 * Weapon handling mode for an action template.
 */
enum class WeaponMode(val zhLabel: String) {
    NONE("徒手"),
    ONE_HAND("单手持械(刺刀/短棍/刀剑)"),
    TWO_HAND("双手长械(刺杀枪/长棍/长枪)")
}

/**
 * Scale-invariant and translation-invariant biomechanical & weapon metrics.
 * Each metric defines its base tolerance, DTW normalization scale, Chinese error diagnostics,
 * and exact skeleton segments/joints to highlight in red when violated.
 */
enum class MetricType(
    val zhName: String,
    val issueTooSmall: String,
    val issueTooLarge: String,
    val issueGeneral: String,
    val baseTolerance: Float,
    val dtwScale: Float,
    val weight: Float,
    val highlightBones: List<BoneEdge>,
    val highlightJoints: List<Int>,
    val isWeaponMetric: Boolean = false
) {
    LEFT_ELBOW(
        zhName = "左肘角",
        issueTooSmall = "左肘过弯",
        issueTooLarge = "左肘伸展过度",
        issueGeneral = "左肘角度偏差",
        baseTolerance = 22f,
        dtwScale = 45f,
        weight = 1.15f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_ELBOW.index),
            BoneEdge(CocoKeypoint.LEFT_ELBOW.index, CocoKeypoint.LEFT_WRIST.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_ELBOW.index, CocoKeypoint.LEFT_WRIST.index)
    ),
    RIGHT_ELBOW(
        zhName = "右肘角",
        issueTooSmall = "右肘过弯",
        issueTooLarge = "右肘伸展过度",
        issueGeneral = "右肘角度偏差",
        baseTolerance = 22f,
        dtwScale = 45f,
        weight = 1.15f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_ELBOW.index),
            BoneEdge(CocoKeypoint.RIGHT_ELBOW.index, CocoKeypoint.RIGHT_WRIST.index)
        ),
        highlightJoints = listOf(CocoKeypoint.RIGHT_ELBOW.index, CocoKeypoint.RIGHT_WRIST.index)
    ),
    LEFT_SHOULDER(
        zhName = "左肩抬举",
        issueTooSmall = "左臂抬起不足",
        issueTooLarge = "左臂抬起过高",
        issueGeneral = "左肩角度偏差",
        baseTolerance = 24f,
        dtwScale = 45f,
        weight = 1.0f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.LEFT_SHOULDER.index),
            BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_ELBOW.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_ELBOW.index)
    ),
    RIGHT_SHOULDER(
        zhName = "右肩抬举",
        issueTooSmall = "右臂抬起不足",
        issueTooLarge = "右臂抬起过高",
        issueGeneral = "右肩角度偏差",
        baseTolerance = 24f,
        dtwScale = 45f,
        weight = 1.0f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.RIGHT_HIP.index, CocoKeypoint.RIGHT_SHOULDER.index),
            BoneEdge(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_ELBOW.index)
        ),
        highlightJoints = listOf(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_ELBOW.index)
    ),
    LEFT_KNEE(
        zhName = "左膝角",
        issueTooSmall = "左膝弯曲过度",
        issueTooLarge = "左膝弯曲不足",
        issueGeneral = "左膝角度偏差",
        baseTolerance = 20f,
        dtwScale = 40f,
        weight = 1.2f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.LEFT_KNEE.index),
            BoneEdge(CocoKeypoint.LEFT_KNEE.index, CocoKeypoint.LEFT_ANKLE.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_KNEE.index, CocoKeypoint.LEFT_ANKLE.index)
    ),
    RIGHT_KNEE(
        zhName = "右膝角",
        issueTooSmall = "右膝弯曲过度",
        issueTooLarge = "右膝弯曲不足",
        issueGeneral = "右膝角度偏差",
        baseTolerance = 20f,
        dtwScale = 40f,
        weight = 1.2f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.RIGHT_HIP.index, CocoKeypoint.RIGHT_KNEE.index),
            BoneEdge(CocoKeypoint.RIGHT_KNEE.index, CocoKeypoint.RIGHT_ANKLE.index)
        ),
        highlightJoints = listOf(CocoKeypoint.RIGHT_KNEE.index, CocoKeypoint.RIGHT_ANKLE.index)
    ),
    LEFT_HIP(
        zhName = "左髋屈曲",
        issueTooSmall = "左髋折叠过度",
        issueTooLarge = "左髋下沉不足",
        issueGeneral = "左髋姿态偏差",
        baseTolerance = 22f,
        dtwScale = 42f,
        weight = 0.9f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_HIP.index),
            BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.LEFT_KNEE.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_HIP.index)
    ),
    RIGHT_HIP(
        zhName = "右髋屈曲",
        issueTooSmall = "右髋折叠过度",
        issueTooLarge = "右髋下沉不足",
        issueGeneral = "右髋姿态偏差",
        baseTolerance = 22f,
        dtwScale = 42f,
        weight = 0.9f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_HIP.index),
            BoneEdge(CocoKeypoint.RIGHT_HIP.index, CocoKeypoint.RIGHT_KNEE.index)
        ),
        highlightJoints = listOf(CocoKeypoint.RIGHT_HIP.index)
    ),
    TRUNK_LEAN(
        zhName = "躯干倾角",
        issueTooSmall = "躯干过于直立",
        issueTooLarge = "躯干倾斜过度",
        issueGeneral = "躯干姿态不正",
        baseTolerance = 16f,
        dtwScale = 30f,
        weight = 1.1f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.LEFT_HIP.index),
            BoneEdge(CocoKeypoint.RIGHT_SHOULDER.index, CocoKeypoint.RIGHT_HIP.index),
            BoneEdge(CocoKeypoint.LEFT_SHOULDER.index, CocoKeypoint.RIGHT_SHOULDER.index),
            BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.RIGHT_HIP.index)
        ),
        highlightJoints = listOf(
            CocoKeypoint.LEFT_SHOULDER.index,
            CocoKeypoint.RIGHT_SHOULDER.index,
            CocoKeypoint.LEFT_HIP.index,
            CocoKeypoint.RIGHT_HIP.index
        )
    ),
    STANCE_HEIGHT(
        zhName = "重心高度",
        issueTooSmall = "重心偏低",
        issueTooLarge = "重心偏高",
        issueGeneral = "重心高度偏差",
        baseTolerance = 0.24f,
        dtwScale = 0.45f,
        weight = 1.15f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.RIGHT_HIP.index),
            BoneEdge(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.LEFT_KNEE.index),
            BoneEdge(CocoKeypoint.RIGHT_HIP.index, CocoKeypoint.RIGHT_KNEE.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_HIP.index, CocoKeypoint.RIGHT_HIP.index)
    ),
    STANCE_WIDTH(
        zhName = "步幅宽度",
        issueTooSmall = "步幅偏窄",
        issueTooLarge = "步幅过大",
        issueGeneral = "步幅偏差",
        baseTolerance = 0.30f,
        dtwScale = 0.55f,
        weight = 0.85f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_KNEE.index, CocoKeypoint.LEFT_ANKLE.index),
            BoneEdge(CocoKeypoint.RIGHT_KNEE.index, CocoKeypoint.RIGHT_ANKLE.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_ANKLE.index, CocoKeypoint.RIGHT_ANKLE.index)
    ),
    WEAPON_AXIS(
        zhName = "持械指向",
        issueTooSmall = "持械指向偏移",
        issueTooLarge = "持械指向偏移",
        issueGeneral = "持械指向偏移",
        baseTolerance = 24f,
        dtwScale = 50f,
        weight = 0.95f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.LEFT_ELBOW.index, CocoKeypoint.LEFT_WRIST.index),
            BoneEdge(CocoKeypoint.RIGHT_ELBOW.index, CocoKeypoint.RIGHT_WRIST.index)
        ),
        highlightJoints = listOf(CocoKeypoint.LEFT_WRIST.index, CocoKeypoint.RIGHT_WRIST.index),
        isWeaponMetric = true
    ),
    WEAPON_WRIST_ANGLE(
        zhName = "持械手腕角",
        issueTooSmall = "持械手腕偏移",
        issueTooLarge = "持械手腕偏移",
        issueGeneral = "持械手腕偏移",
        baseTolerance = 25f,
        dtwScale = 50f,
        weight = 0.9f,
        highlightBones = listOf(
            BoneEdge(CocoKeypoint.RIGHT_ELBOW.index, CocoKeypoint.RIGHT_WRIST.index),
            BoneEdge(CocoKeypoint.LEFT_ELBOW.index, CocoKeypoint.LEFT_WRIST.index)
        ),
        highlightJoints = listOf(CocoKeypoint.RIGHT_WRIST.index, CocoKeypoint.LEFT_WRIST.index),
        isWeaponMetric = true
    );

    fun mirrored(): MetricType = when (this) {
        LEFT_ELBOW -> RIGHT_ELBOW
        RIGHT_ELBOW -> LEFT_ELBOW
        LEFT_SHOULDER -> RIGHT_SHOULDER
        RIGHT_SHOULDER -> LEFT_SHOULDER
        LEFT_KNEE -> RIGHT_KNEE
        RIGHT_KNEE -> LEFT_KNEE
        LEFT_HIP -> RIGHT_HIP
        RIGHT_HIP -> LEFT_HIP
        else -> this
    }
}

data class NormalizedPoint(
    val x: Float,
    val y: Float,
    val confidence: Float
)

data class TemplateFrame(
    val timestampMs: Long,
    val normalizedKeypoints: List<NormalizedPoint> = emptyList(),
    /** MetricType.name -> numeric feature value */
    val metrics: Map<String, Float> = emptyMap(),
    /** MetricType.name -> confidence [0, 1] */
    val metricConfidences: Map<String, Float> = emptyMap()
)

data class ActionTemplate(
    val id: String,
    val name: String,
    val description: String = "",
    val weaponMode: WeaponMode = WeaponMode.NONE,
    val sampleFps: Float = 10f,
    val durationMs: Long = 0L,
    val createdAtMs: Long = System.currentTimeMillis(),
    val isPreset: Boolean = false,
    val sourceType: String = "VIDEO",
    val schemaVersion: Int = 1,
    val frames: List<TemplateFrame> = emptyList()
)
