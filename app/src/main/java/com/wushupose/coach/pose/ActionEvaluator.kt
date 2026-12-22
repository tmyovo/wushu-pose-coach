package com.wushupose.coach.pose

import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.BoneEdge
import com.wushupose.coach.model.DetectionConfig
import com.wushupose.coach.model.MetricType
import com.wushupose.coach.model.MetricViolation
import com.wushupose.coach.model.PersonEvaluation
import com.wushupose.coach.model.TrackedPerson
import com.wushupose.coach.model.WeaponMode
import kotlin.math.abs
import kotlin.math.max

/**
 * Stateful per-person real-time martial arts action evaluator.
 * - Maintains each person's sliding feature history for Subsequence DTW phase alignment.
 * - Compares visible joints/weapon against the matched template phase using user tolerance scaling.
 * - Applies hysteresis persistence debounce + alert-label cooldown to eliminate red-box flickering.
 * - Maps failing metrics directly to red skeleton bones, red joint dots, and concise Chinese diagnostics.
 */
class ActionEvaluator(
    private val slidingWindowSize: Int = 14,
    private val triggerStreakFrames: Int = 3,
    private val clearStreakFrames: Int = 4,
    private val labelCooldownMs: Long = 650L,
    private val staleTrackExpiryMs: Long = 3500L
) {

    private class MetricDebounceState {
        var badStreak: Int = 0
        var goodStreak: Int = 0
        var isAlerting: Boolean = false
        var lastViolation: MetricViolation? = null
    }

    private class PersonState {
        val window = ArrayDeque<PoseFeatureFrame>()
        val metricStates = HashMap<MetricType, MetricDebounceState>()
        var lastSeenMs: Long = 0L
        var stickyPrimaryLabel: String? = null
        var stickyLabelUpdatedMs: Long = 0L
        var smoothedScore: Float = 100f
    }

    private var activeTemplateId: String? = null
    private var activeTemplateFrames: List<PoseFeatureFrame> = emptyList()
    private var templateUsesWeapon: Boolean = false
    private val personStates = HashMap<Int, PersonState>()

    fun setTemplate(template: ActionTemplate?) {
        if (template == null) {
            activeTemplateId = null
            activeTemplateFrames = emptyList()
            templateUsesWeapon = false
            personStates.clear()
            return
        }
        if (template.id == activeTemplateId && activeTemplateFrames.isNotEmpty()) return

        activeTemplateId = template.id
        templateUsesWeapon = template.weaponMode != WeaponMode.NONE
        val converted = template.frames.map { PoseFeatureFrame.fromTemplateFrame(it) }
        // Downsample very long templates (> 64 frames) uniformly so DTW stays < 0.4ms per person
        activeTemplateFrames = downsampleTemplate(converted, maxFrames = 64)
        personStates.clear()
    }

    fun reset() {
        personStates.clear()
    }

    fun evaluateFrame(
        trackedPeople: List<TrackedPerson>,
        config: DetectionConfig,
        timestampMs: Long
    ): List<PersonEvaluation> {
        pruneStaleTracks(timestampMs)

        val includeWeapon = config.enableWeaponAnalysis && templateUsesWeapon

        return trackedPeople.map { person ->
            val features = PoseFeatureExtractor.extract(
                keypoints = person.keypoints,
                weapon = person.weapon,
                timestampMs = timestampMs,
                minKeypointConf = config.minKeypointConfidence,
                includeWeapon = includeWeapon
            )

            if (activeTemplateFrames.isEmpty()) {
                return@map PersonEvaluation(
                    person = person,
                    isStandard = true,
                    matchScore = 100f,
                    matchedPhaseRatio = 0f,
                    primaryIssue = null,
                    violations = emptyList(),
                    errorBones = emptySet(),
                    errorJoints = emptySet(),
                    weaponError = false
                )
            }

            val state = personStates.getOrPut(person.trackId) { PersonState() }
            state.lastSeenMs = timestampMs
            state.window.addLast(features)
            while (state.window.size > slidingWindowSize) {
                state.window.removeFirst()
            }

            val dtw = SubsequenceDtwMatcher.match(
                recentWindow = state.window.toList(),
                templateFrames = activeTemplateFrames,
                includeWeapon = includeWeapon,
                mirrorInvariant = config.mirrorInvariant
            )

            val alignedObs = if (dtw.usedMirror) features.mirrored() else features
            val targetFrame = activeTemplateFrames[dtw.matchedTemplateIndex]

            val activeViolations = evaluateMetricsWithDebounce(
                state = state,
                obs = alignedObs,
                target = targetFrame,
                config = config,
                includeWeapon = includeWeapon,
                usedMirror = dtw.usedMirror
            )

            val isStandard = activeViolations.isEmpty()
            val errorBones = LinkedHashSet<BoneEdge>()
            val errorJoints = LinkedHashSet<Int>()
            var weaponError = false

            for (v in activeViolations) {
                val drawMetric = if (dtw.usedMirror) v.metric.mirrored() else v.metric
                for (b in drawMetric.highlightBones) {
                    errorBones.add(b.normalized())
                }
                errorJoints.addAll(drawMetric.highlightJoints)
                if (drawMetric.isWeaponMetric) {
                    weaponError = true
                }
            }

            // Choose primary issue with label cooldown so HUD text stays legible
            val topViolation = activeViolations.maxByOrNull { it.severityRatio }
            val primaryLabel = resolveStickyLabel(state, topViolation?.label, timestampMs)

            // Smooth displayed similarity score
            state.smoothedScore = 0.35f * dtw.score + 0.65f * state.smoothedScore

            PersonEvaluation(
                person = person,
                isStandard = isStandard,
                matchScore = state.smoothedScore,
                matchedPhaseRatio = dtw.matchedPhaseRatio,
                primaryIssue = primaryLabel,
                violations = activeViolations,
                errorBones = errorBones,
                errorJoints = errorJoints,
                weaponError = weaponError
            )
        }
    }

    private fun evaluateMetricsWithDebounce(
        state: PersonState,
        obs: PoseFeatureFrame,
        target: PoseFeatureFrame,
        config: DetectionConfig,
        includeWeapon: Boolean,
        usedMirror: Boolean
    ): List<MetricViolation> {
        val active = ArrayList<MetricViolation>()
        val toleranceScale = config.toleranceScale.coerceIn(0.4f, 2.5f)

        for ((type, expectedVal) in target.metrics) {
            if (type.isWeaponMetric && !includeWeapon) continue

            val dbState = state.metricStates.getOrPut(type) { MetricDebounceState() }
            val actualVal = obs.metrics[type]

            if (actualVal == null) {
                // Occluded keypoint: skip判定 & slowly decay prior alert so occluded joints don't false-alarm
                dbState.badStreak = max(0, dbState.badStreak - 1)
                dbState.goodStreak++
                if (dbState.goodStreak >= clearStreakFrames) {
                    dbState.isAlerting = false
                    dbState.lastViolation = null
                }
                continue
            }

            val delta = PoseFeatureExtractor.metricDelta(type, actualVal, expectedVal)
            val absDelta = abs(delta)
            val allowedTol = type.baseTolerance * toleranceScale
            val clearTol = allowedTol * 0.78f // Hysteresis margin prevents threshold chatter

            if (absDelta > allowedTol) {
                dbState.badStreak++
                dbState.goodStreak = 0
                val severity = absDelta / allowedTol
                val displayMetric = if (usedMirror) type.mirrored() else type
                val label = when {
                    type.isWeaponMetric -> displayMetric.issueGeneral
                    delta < 0f -> displayMetric.issueTooSmall
                    else -> displayMetric.issueTooLarge
                }
                val violation = MetricViolation(
                    metric = type,
                    actualValue = actualVal,
                    expectedValue = expectedVal,
                    delta = delta,
                    allowedTolerance = allowedTol,
                    severityRatio = severity,
                    label = label
                )
                dbState.lastViolation = violation

                // Trigger alert once error persists across debounce window (or faster for severe mistakes)
                if (dbState.badStreak >= triggerStreakFrames || (severity >= 1.85f && dbState.badStreak >= 2)) {
                    dbState.isAlerting = true
                }
            } else if (absDelta <= clearTol) {
                dbState.goodStreak++
                dbState.badStreak = 0
                if (dbState.goodStreak >= clearStreakFrames) {
                    dbState.isAlerting = false
                    dbState.lastViolation = null
                }
            } else {
                // Inside hysteresis deadband: preserve current state without flipping
                dbState.badStreak = max(0, dbState.badStreak - 1)
            }

            if (dbState.isAlerting) {
                dbState.lastViolation?.let { active.add(it) }
            }
        }

        // Clear any leftover metric alerts no longer present in target frame
        for ((type, dbState) in state.metricStates) {
            if (type !in target.metrics && dbState.isAlerting) {
                dbState.isAlerting = false
                dbState.lastViolation = null
            }
        }

        return active.sortedByDescending { it.severityRatio }
    }

    private fun resolveStickyLabel(
        state: PersonState,
        candidateLabel: String?,
        timestampMs: Long
    ): String? {
        if (candidateLabel == null) {
            state.stickyPrimaryLabel = null
            return null
        }
        val prev = state.stickyPrimaryLabel
        if (prev == null || prev == candidateLabel) {
            state.stickyPrimaryLabel = candidateLabel
            if (prev == null) state.stickyLabelUpdatedMs = timestampMs
            return candidateLabel
        }
        return if (timestampMs - state.stickyLabelUpdatedMs >= labelCooldownMs) {
            state.stickyPrimaryLabel = candidateLabel
            state.stickyLabelUpdatedMs = timestampMs
            candidateLabel
        } else {
            prev
        }
    }

    private fun pruneStaleTracks(nowMs: Long) {
        val it = personStates.entries.iterator()
        while (it.hasNext()) {
            if (nowMs - it.next().value.lastSeenMs > staleTrackExpiryMs) {
                it.remove()
            }
        }
    }

    private fun downsampleTemplate(
        frames: List<PoseFeatureFrame>,
        maxFrames: Int
    ): List<PoseFeatureFrame> {
        if (frames.size <= maxFrames) return frames
        val result = ArrayList<PoseFeatureFrame>(maxFrames)
        val step = (frames.size - 1).toFloat() / (maxFrames - 1)
        for (i in 0 until maxFrames) {
            val idx = (i * step).toInt().coerceIn(0, frames.lastIndex)
            result.add(frames[idx])
        }
        return result
    }
}
