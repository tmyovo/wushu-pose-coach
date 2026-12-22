package com.wushupose.coach.pose

import com.wushupose.coach.model.MetricType
import kotlin.math.abs
import kotlin.math.min

data class DtwMatchResult(
    val matchedTemplateIndex: Int,
    val matchedPhaseRatio: Float,
    /** Normalized average alignment cost (0 = identical, ~1 = boundary of tolerance). */
    val normalizedCost: Float,
    /** Friendly 0..100 match score. */
    val score: Float,
    val usedMirror: Boolean
)

/**
 * Online sliding-window Subsequence DTW matcher.
 * - Allows trainees to move slightly slower or faster than the standard template (tempo invariant).
 * - Starts matching from any phase of the template (supports looped practice & staggered starts).
 * - Automatically degrades to single-frame keyframe matching for short/static stance templates.
 * - Gracefully skips occluded metrics absent from either observed or template frame.
 */
object SubsequenceDtwMatcher {

    private const val MIN_COMMON_METRICS = 2

    fun match(
        recentWindow: List<PoseFeatureFrame>,
        templateFrames: List<PoseFeatureFrame>,
        includeWeapon: Boolean = true,
        mirrorInvariant: Boolean = false
    ): DtwMatchResult {
        if (recentWindow.isEmpty() || templateFrames.isEmpty()) {
            return DtwMatchResult(0, 0f, 0f, 100f, false)
        }

        val direct = runSubsequenceDtw(recentWindow, templateFrames, includeWeapon, usedMirror = false)
        if (!mirrorInvariant) return direct

        val mirroredWindow = recentWindow.map { it.mirrored() }
        val mirrored = runSubsequenceDtw(mirroredWindow, templateFrames, includeWeapon, usedMirror = true)
        return if (mirrored.normalizedCost < direct.normalizedCost) mirrored else direct
    }

    private fun runSubsequenceDtw(
        query: List<PoseFeatureFrame>,
        template: List<PoseFeatureFrame>,
        includeWeapon: Boolean,
        usedMirror: Boolean
    ): DtwMatchResult {
        val m = query.size
        val n = template.size

        // Rolling two-row DP buffer (O(N) memory, zero matrix allocation GC overhead)
        var prevRow = FloatArray(n)
        var currRow = FloatArray(n)

        // Row 0: free start anywhere in the template
        val q0 = query[0]
        for (j in 0 until n) {
            prevRow[j] = frameDistance(q0, template[j], includeWeapon)
        }

        for (i in 1 until m) {
            val qi = query[i]
            for (j in 0 until n) {
                val d = frameDistance(qi, template[j], includeWeapon)
                // Prefer diagonal alignment slightly to avoid degenerate vertical/horizontal stalling
                val fromUp = prevRow[j] + d * 1.06f
                val fromDiag = if (j > 0) prevRow[j - 1] + d else Float.POSITIVE_INFINITY
                val fromLeft = if (j > 0) currRow[j - 1] + d * 1.06f else Float.POSITIVE_INFINITY
                currRow[j] = min(fromDiag, min(fromUp, fromLeft))
            }
            val tmp = prevRow
            prevRow = currRow
            currRow = tmp
        }

        // Best current template phase is minimum entry in the final row
        var bestIdx = 0
        var bestTotalCost = Float.POSITIVE_INFINITY
        for (j in 0 until n) {
            if (prevRow[j] < bestTotalCost) {
                bestTotalCost = prevRow[j]
                bestIdx = j
            }
        }

        val normalizedCost = (bestTotalCost / m).coerceAtLeast(0f)
        // Map normalized cost [0 .. 2.0] smoothly to score [100 .. 0]
        val score = (100f * (1f - (normalizedCost / 1.85f))).coerceIn(0f, 100f)
        val phaseRatio = if (n <= 1) 1f else bestIdx.toFloat() / (n - 1)

        return DtwMatchResult(
            matchedTemplateIndex = bestIdx,
            matchedPhaseRatio = phaseRatio,
            normalizedCost = normalizedCost,
            score = score,
            usedMirror = usedMirror
        )
    }

    /**
     * Weighted normalized distance between one observed frame and one template frame.
     * Returns ~0.0 when poses match closely, ~0.5 at typical tolerance boundary, >1.0 on clear errors.
     */
    fun frameDistance(
        obs: PoseFeatureFrame,
        tmpl: PoseFeatureFrame,
        includeWeapon: Boolean
    ): Float {
        var weightedErrSum = 0f
        var weightSum = 0f
        var commonCount = 0

        for ((type, expectedVal) in tmpl.metrics) {
            if (type.isWeaponMetric && !includeWeapon) continue
            val actualVal = obs.metrics[type] ?: continue

            val obsConf = obs.confidences[type] ?: 1f
            val tmplConf = tmpl.confidences[type] ?: 1f
            val w = type.weight * min(obsConf, tmplConf).coerceIn(0.3f, 1f)

            val delta = abs(PoseFeatureExtractor.metricDelta(type, actualVal, expectedVal))
            val normErr = (delta / type.dtwScale).coerceAtMost(2.5f)
            weightedErrSum += normErr * w
            weightSum += w
            commonCount++
        }

        if (commonCount < MIN_COMMON_METRICS || weightSum <= 1e-4f) {
            return 0.65f // Neutral fallback when heavily occluded
        }
        return weightedErrSum / weightSum
    }
}
