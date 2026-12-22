package com.wushupose.coach.model

data class MetricViolation(
    val metric: MetricType,
    val actualValue: Float,
    val expectedValue: Float,
    val delta: Float,
    val allowedTolerance: Float,
    val severityRatio: Float,
    val label: String
)

data class PersonEvaluation(
    val person: TrackedPerson,
    val isStandard: Boolean,
    /** Similarity score in [0, 100]. */
    val matchScore: Float,
    /** Aligned progress in template [0, 1]. */
    val matchedPhaseRatio: Float,
    val primaryIssue: String?,
    val violations: List<MetricViolation>,
    val errorBones: Set<BoneEdge>,
    val errorJoints: Set<Int>,
    val weaponError: Boolean
)

data class DetectionConfig(
    /** Multiplier on base joint tolerances: 0.6 = strict, 1.0 = standard, 1.8 = relaxed. */
    val toleranceScale: Float = 1.0f,
    val minPersonConfidence: Float = 0.35f,
    val minKeypointConfidence: Float = 0.35f,
    val showSkeleton: Boolean = true,
    val showLabels: Boolean = true,
    val showWeaponAxis: Boolean = true,
    val mirrorInvariant: Boolean = false,
    val enableWeaponAnalysis: Boolean = true,
    val useNnapi: Boolean = false
)

data class OverlayRenderState(
    val sourceWidth: Int = 0,
    val sourceHeight: Int = 0,
    val mirrorX: Boolean = false,
    val evaluations: List<PersonEvaluation> = emptyList(),
    val inferenceTimeMs: Long = 0L,
    val fps: Float = 0f,
    val activeTemplateName: String? = null
)

data class ModelStatus(
    val isReady: Boolean,
    val modelName: String,
    val inputSize: Int,
    val providerName: String,
    val message: String
)
