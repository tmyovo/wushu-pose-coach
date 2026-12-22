package com.wushupose.coach.pose

import com.wushupose.coach.model.CocoKeypoint
import com.wushupose.coach.model.Keypoint
import com.wushupose.coach.model.MetricType
import com.wushupose.coach.model.NormalizedPoint
import com.wushupose.coach.model.TemplateFrame
import com.wushupose.coach.model.WeaponEstimate
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Extracted per-frame pose features with explicit per-metric confidence gating.
 */
data class PoseFeatureFrame(
    val timestampMs: Long,
    val metrics: Map<MetricType, Float>,
    val confidences: Map<MetricType, Float>,
    val normalizedKeypoints: List<NormalizedPoint>
) {
    fun toTemplateFrame(): TemplateFrame = TemplateFrame(
        timestampMs = timestampMs,
        normalizedKeypoints = normalizedKeypoints,
        metrics = metrics.mapKeys { it.key.name },
        metricConfidences = confidences.mapKeys { it.key.name }
    )

    fun mirrored(): PoseFeatureFrame {
        val mMetrics = LinkedHashMap<MetricType, Float>(metrics.size)
        val mConfs = LinkedHashMap<MetricType, Float>(confidences.size)
        for ((type, value) in metrics) {
            val target = type.mirrored()
            val mappedValue = if (type == MetricType.WEAPON_AXIS) {
                // Mirror horizontal angle across vertical axis: theta -> 180 - theta normalized to [-180, 180]
                wrapAngleDeg(180f - value)
            } else {
                value
            }
            mMetrics[target] = mappedValue
            mConfs[target] = confidences[type] ?: 0f
        }
        return copy(metrics = mMetrics, confidences = mConfs)
    }

    companion object {
        fun fromTemplateFrame(frame: TemplateFrame): PoseFeatureFrame {
            val metrics = LinkedHashMap<MetricType, Float>(frame.metrics.size)
            val confs = LinkedHashMap<MetricType, Float>(frame.metricConfidences.size)
            for ((name, value) in frame.metrics) {
                val type = runCatching { MetricType.valueOf(name) }.getOrNull() ?: continue
                metrics[type] = value
                confs[type] = frame.metricConfidences[name] ?: 1.0f
            }
            return PoseFeatureFrame(
                timestampMs = frame.timestampMs,
                metrics = metrics,
                confidences = confs,
                normalizedKeypoints = frame.normalizedKeypoints
            )
        }

        fun wrapAngleDeg(deg: Float): Float {
            var a = deg % 360f
            if (a > 180f) a -= 360f
            if (a < -180f) a += 360f
            return a
        }

        /** Signed shortest angular difference (actual - expected) in [-180, 180]. */
        fun shortestAngleDeltaDeg(actualDeg: Float, expectedDeg: Float): Float =
            wrapAngleDeg(actualDeg - expectedDeg)
    }
}

/**
 * Computes scale-invariant & translation-invariant joint angles, center-of-gravity ratios,
 * stance width ratios, and optional handheld weapon orientation from 17 COCO keypoints.
 * Any metric relying on an occluded keypoint (< minKeypointConf) is cleanly omitted.
 */
object PoseFeatureExtractor {

    fun extract(
        keypoints: List<Keypoint>,
        weapon: WeaponEstimate? = null,
        timestampMs: Long = 0L,
        minKeypointConf: Float = 0.35f,
        includeWeapon: Boolean = true
    ): PoseFeatureFrame {
        if (keypoints.size < CocoKeypoint.COUNT) {
            return PoseFeatureFrame(timestampMs, emptyMap(), emptyMap(), emptyList())
        }

        val metrics = LinkedHashMap<MetricType, Float>(13)
        val confs = LinkedHashMap<MetricType, Float>(13)

        fun kp(k: CocoKeypoint): Keypoint = keypoints[k.index]

        fun addAngle(type: MetricType, a: CocoKeypoint, b: CocoKeypoint, c: CocoKeypoint) {
            val pa = kp(a)
            val pb = kp(b)
            val pc = kp(c)
            val minC = min(pa.confidence, min(pb.confidence, pc.confidence))
            if (minC < minKeypointConf) return
            val angle = jointAngleDeg(pa, pb, pc) ?: return
            metrics[type] = angle
            confs[type] = minC
        }

        // Upper limb joint angles
        addAngle(MetricType.LEFT_ELBOW, CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.LEFT_ELBOW, CocoKeypoint.LEFT_WRIST)
        addAngle(MetricType.RIGHT_ELBOW, CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW, CocoKeypoint.RIGHT_WRIST)
        addAngle(MetricType.LEFT_SHOULDER, CocoKeypoint.LEFT_HIP, CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.LEFT_ELBOW)
        addAngle(MetricType.RIGHT_SHOULDER, CocoKeypoint.RIGHT_HIP, CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_ELBOW)

        // Lower limb joint angles
        addAngle(MetricType.LEFT_KNEE, CocoKeypoint.LEFT_HIP, CocoKeypoint.LEFT_KNEE, CocoKeypoint.LEFT_ANKLE)
        addAngle(MetricType.RIGHT_KNEE, CocoKeypoint.RIGHT_HIP, CocoKeypoint.RIGHT_KNEE, CocoKeypoint.RIGHT_ANKLE)
        addAngle(MetricType.LEFT_HIP, CocoKeypoint.LEFT_SHOULDER, CocoKeypoint.LEFT_HIP, CocoKeypoint.LEFT_KNEE)
        addAngle(MetricType.RIGHT_HIP, CocoKeypoint.RIGHT_SHOULDER, CocoKeypoint.RIGHT_HIP, CocoKeypoint.RIGHT_KNEE)

        // Torso reference geometry (mid-shoulder & mid-hip)
        val midShoulder = midpointIfVisible(kp(CocoKeypoint.LEFT_SHOULDER), kp(CocoKeypoint.RIGHT_SHOULDER), minKeypointConf)
        val midHip = midpointIfVisible(kp(CocoKeypoint.LEFT_HIP), kp(CocoKeypoint.RIGHT_HIP), minKeypointConf)

        var torsoLength = 0f
        if (midShoulder != null && midHip != null) {
            val dx = midShoulder.x - midHip.x
            val dy = midShoulder.y - midHip.y // negative when upright (screen y points down)
            torsoLength = hypot(dx, dy)
            if (torsoLength > 8f) {
                // Trunk lean relative to upward vertical vector (0, -1): 0° = upright, 90° = horizontal
                val verticalCos = ((-dy) / torsoLength).coerceIn(-1f, 1f)
                val leanDeg = (acos(verticalCos) * 180.0 / PI).toFloat()
                metrics[MetricType.TRUNK_LEAN] = leanDeg
                confs[MetricType.TRUNK_LEAN] = min(midShoulder.confidence, midHip.confidence)
            }
        }

        // Center-of-gravity stance height ratio & stance width ratio (normalized by torsoLength)
        if (torsoLength > 8f && midHip != null) {
            val lAnkle = kp(CocoKeypoint.LEFT_ANKLE)
            val rAnkle = kp(CocoKeypoint.RIGHT_ANKLE)
            val lVis = lAnkle.confidence >= minKeypointConf
            val rVis = rAnkle.confidence >= minKeypointConf

            if (lVis || rVis) {
                val ankleY = when {
                    lVis && rVis -> max(lAnkle.y, rAnkle.y) // ground-contact foot
                    lVis -> lAnkle.y
                    else -> rAnkle.y
                }
                val ankleConf = when {
                    lVis && rVis -> min(lAnkle.confidence, rAnkle.confidence)
                    lVis -> lAnkle.confidence
                    else -> rAnkle.confidence
                }
                val stanceHeightRatio = ((ankleY - midHip.y) / torsoLength).coerceIn(0.2f, 2.8f)
                metrics[MetricType.STANCE_HEIGHT] = stanceHeightRatio
                confs[MetricType.STANCE_HEIGHT] = min(midHip.confidence, ankleConf)
            }

            if (lVis && rVis) {
                val widthRatio = (abs(lAnkle.x - rAnkle.x) / torsoLength).coerceIn(0f, 3.5f)
                metrics[MetricType.STANCE_WIDTH] = widthRatio
                confs[MetricType.STANCE_WIDTH] = min(midHip.confidence, min(lAnkle.confidence, rAnkle.confidence))
            }
        }

        // Handheld weapon metrics (gracefully skipped whenever occluded or confidence is low)
        if (includeWeapon && weapon != null && weapon.confidence >= 0.40f) {
            metrics[MetricType.WEAPON_AXIS] = PoseFeatureFrame.wrapAngleDeg(weapon.axisAngleDeg)
            confs[MetricType.WEAPON_AXIS] = weapon.confidence
            metrics[MetricType.WEAPON_WRIST_ANGLE] = weapon.wristWeaponAngleDeg.coerceIn(0f, 180f)
            confs[MetricType.WEAPON_WRIST_ANGLE] = weapon.confidence
        }

        // Torso-centered normalized skeleton points (useful for template inspection/preview)
        val normKps = normalizeKeypoints(keypoints, midHip, torsoLength)
        return PoseFeatureFrame(
            timestampMs = timestampMs,
            metrics = metrics,
            confidences = confs,
            normalizedKeypoints = normKps
        )
    }

    /**
     * Computes angle ABC in degrees [0, 180].
     */
    fun jointAngleDeg(a: Keypoint, b: Keypoint, c: Keypoint): Float? {
        val bax = a.x - b.x
        val bay = a.y - b.y
        val bcx = c.x - b.x
        val bcy = c.y - b.y
        val ma = hypot(bax, bay)
        val mb = hypot(bcx, bcy)
        if (ma < 2f || mb < 2f) return null
        val dot = ((bax * bcx + bay * bcy) / (ma * mb)).coerceIn(-1f, 1f)
        return (acos(dot) * 180.0 / PI).toFloat()
    }

    fun metricDelta(type: MetricType, actual: Float, expected: Float): Float =
        if (type == MetricType.WEAPON_AXIS) {
            PoseFeatureFrame.shortestAngleDeltaDeg(actual, expected)
        } else {
            actual - expected
        }

    private fun midpointIfVisible(a: Keypoint, b: Keypoint, minConf: Float): Keypoint? {
        val aOk = a.confidence >= minConf
        val bOk = b.confidence >= minConf
        return when {
            aOk && bOk -> Keypoint((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, min(a.confidence, b.confidence))
            aOk -> a
            bOk -> b
            else -> null
        }
    }

    private fun normalizeKeypoints(
        keypoints: List<Keypoint>,
        origin: Keypoint?,
        torsoLength: Float
    ): List<NormalizedPoint> {
        val cx = origin?.x ?: keypoints.map { it.x }.average().toFloat()
        val cy = origin?.y ?: keypoints.map { it.y }.average().toFloat()
        val scale = max(16f, torsoLength)
        return keypoints.map { kp ->
            NormalizedPoint(
                x = (kp.x - cx) / scale,
                y = (kp.y - cy) / scale,
                confidence = kp.confidence
            )
        }
    }
}
