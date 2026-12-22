package com.wushupose.coach.inference

import com.wushupose.coach.model.CocoKeypoint
import com.wushupose.coach.model.Keypoint
import com.wushupose.coach.model.PersonDetection
import com.wushupose.coach.model.WeaponEstimate
import com.wushupose.coach.model.WeaponMode
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Lightweight grayscale buffer decoupled from Android Bitmap so the weapon estimator
 * runs zero-dependency without OpenCV and is fully unit-testable on the JVM.
 */
class LumaFrame(
    val width: Int,
    val height: Int,
    val srcWidth: Int,
    val srcHeight: Int,
    val luma: ByteArray
) {
    val scaleX: Float = width.toFloat() / max(1, srcWidth)
    val scaleY: Float = height.toFloat() / max(1, srcHeight)

    fun sample(x: Float, y: Float): Float {
        val ix = x.roundToInt().coerceIn(0, width - 1)
        val iy = y.roundToInt().coerceIn(0, height - 1)
        return (luma[iy * width + ix].toInt() and 0xFF).toFloat()
    }
}

/**
 * Lightweight hybrid weapon axis estimator (replaces heavyweight OpenCV SDK):
 * - Tier 1 (TWO_HAND: rifle+bayonet, staff, spear): Uses the stable wrist-to-wrist grip vector
 *   verified by perpendicular luma edge support along and past the leading hand.
 * - Tier 2 (ONE_HAND: short bayonet, dagger, sword): Casts oriented rays in a fan around the
 *   dominant forearm extension direction and scores perpendicular gradient / ridge contrast.
 * - Tier 3 (Graceful degradation): Returns null whenever keypoints or visual cues are occluded/blurry,
 *   allowing the pose evaluator to fall back smoothly to body-only checking.
 */
object WeaponAxisEstimator {

    fun estimate(
        luma: LumaFrame?,
        person: PersonDetection,
        weaponMode: WeaponMode,
        minKpConf: Float = 0.35f
    ): WeaponEstimate? {
        if (weaponMode == WeaponMode.NONE) return null
        if (person.keypoints.size < CocoKeypoint.COUNT) return null
        // Skip tiny distant figures where blades are sub-pixel
        if (person.box.height < 48f) return null

        return when (weaponMode) {
            WeaponMode.TWO_HAND -> estimateTwoHandWeapon(luma, person, minKpConf)
            WeaponMode.ONE_HAND -> estimateOneHandWeapon(luma, person, minKpConf)
            WeaponMode.NONE -> null
        }
    }

    private fun estimateTwoHandWeapon(
        luma: LumaFrame?,
        person: PersonDetection,
        minKpConf: Float
    ): WeaponEstimate? {
        val kps = person.keypoints
        val lWrist = kps[CocoKeypoint.LEFT_WRIST.index]
        val rWrist = kps[CocoKeypoint.RIGHT_WRIST.index]
        if (lWrist.confidence < minKpConf || rWrist.confidence < minKpConf) {
            // Fallback to one-hand visual probe if only one wrist is clearly visible
            return estimateOneHandWeapon(luma, person, minKpConf)
        }

        val torsoLen = estimateTorsoLength(kps, person.box.height)
        val dx = lWrist.x - rWrist.x
        val dy = lWrist.y - rWrist.y
        val gripDist = hypot(dx, dy)

        // Two hands must have a plausible grip separation
        if (gripDist < torsoLen * 0.08f || gripDist > torsoLen * 3.0f) {
            return estimateOneHandWeapon(luma, person, minKpConf)
        }

        // Canonicalize rear hand -> lead hand direction:
        // In standard right-handed bayonet/staff stance, right wrist is rear, left wrist is lead.
        val ux = dx / gripDist
        val uy = dy / gripDist
        val axisAngleDeg = (atan2(uy, ux) * 180.0 / PI).toFloat()

        // Extend rendered shaft beyond both wrists to reflect barrel/tip & stock/butt
        val rearExt = torsoLen * 0.25f
        val tipExt = max(gripDist * 0.85f, torsoLen * 0.55f)
        val startX = rWrist.x - ux * rearExt
        val startY = rWrist.y - uy * rearExt
        val endX = lWrist.x + ux * tipExt
        val endY = lWrist.y + uy * tipExt

        // Measure wrist-to-weapon angle against the higher-confidence forearm
        val lElbow = kps[CocoKeypoint.LEFT_ELBOW.index]
        val rElbow = kps[CocoKeypoint.RIGHT_ELBOW.index]
        val wristWeaponAngle = when {
            rElbow.confidence >= minKpConf -> angleBetween(rWrist.x - rElbow.x, rWrist.y - rElbow.y, ux, uy)
            lElbow.confidence >= minKpConf -> angleBetween(lWrist.x - lElbow.x, lWrist.y - lElbow.y, ux, uy)
            else -> 0f
        }

        // Optional visual line support along the extended shaft boosts confidence
        val visualSupport = if (luma != null) {
            scoreSegmentSupport(
                luma = luma,
                x0 = rWrist.x * luma.scaleX,
                y0 = rWrist.y * luma.scaleY,
                x1 = endX * luma.scaleX,
                y1 = endY * luma.scaleY
            )
        } else {
            0.5f
        }

        val kpConf = min(lWrist.confidence, rWrist.confidence)
        val combinedConf = (kpConf * 0.72f + visualSupport * 0.28f).coerceIn(0f, 1f)
        if (combinedConf < 0.35f) return null

        return WeaponEstimate(
            startX = startX,
            startY = startY,
            endX = endX,
            endY = endY,
            axisAngleDeg = axisAngleDeg,
            wristWeaponAngleDeg = wristWeaponAngle,
            confidence = combinedConf,
            methodTag = "TWO_HAND_SHAFT"
        )
    }

    private fun estimateOneHandWeapon(
        luma: LumaFrame?,
        person: PersonDetection,
        minKpConf: Float
    ): WeaponEstimate? {
        if (luma == null) return null
        val kps = person.keypoints

        val rWrist = kps[CocoKeypoint.RIGHT_WRIST.index]
        val rElbow = kps[CocoKeypoint.RIGHT_ELBOW.index]
        val lWrist = kps[CocoKeypoint.LEFT_WRIST.index]
        val lElbow = kps[CocoKeypoint.LEFT_ELBOW.index]

        val rValid = rWrist.confidence >= minKpConf && rElbow.confidence >= minKpConf
        val lValid = lWrist.confidence >= minKpConf && lElbow.confidence >= minKpConf
        if (!rValid && !lValid) return null

        // Prefer right hand unless left hand has notably stronger confidence
        val useRight = when {
            rValid && !lValid -> true
            !rValid && lValid -> false
            else -> rWrist.confidence + 0.08f >= lWrist.confidence
        }

        val wrist = if (useRight) rWrist else lWrist
        val elbow = if (useRight) rElbow else lElbow

        val fdx = wrist.x - elbow.x
        val fdy = wrist.y - elbow.y
        val forearmLen = hypot(fdx, fdy)
        if (forearmLen < 8f) return null

        val baseAngleRad = atan2(fdy, fdx)
        val rayLenSrc = (forearmLen * 0.95f).coerceIn(18f, 150f)
        val rayLenLuma = (rayLenSrc * min(luma.scaleX, luma.scaleY)).coerceIn(8f, 90f)

        val originX = wrist.x * luma.scaleX
        val originY = wrist.y * luma.scaleY

        // Fan search across forearmAngle +/- 75 degrees (31 candidate directions)
        val halfSpanSteps = 15
        val stepRad = Math.toRadians(5.0).toFloat()
        val scores = FloatArray(halfSpanSteps * 2 + 1)
        var bestIdx = -1
        var bestScore = -1f

        for (i in scores.indices) {
            val offsetSteps = i - halfSpanSteps
            val theta = baseAngleRad + offsetSteps * stepRad
            val s = scoreRayEdgeStrength(luma, originX, originY, theta, rayLenLuma)
            scores[i] = s
            if (s > bestScore) {
                bestScore = s
                bestIdx = i
            }
        }

        if (bestIdx < 0 || bestScore < 16f) return null

        // Compute SNR relative to median ray response to suppress noisy textured backgrounds
        val sortedScores = scores.sortedArray()
        val median = max(1f, sortedScores[sortedScores.size / 2])
        val snr = bestScore / median
        if (snr < 1.45f) return null

        val bestTheta = baseAngleRad + (bestIdx - halfSpanSteps) * stepRad
        val ux = cos(bestTheta)
        val uy = sin(bestTheta)
        val axisAngleDeg = (atan2(uy, ux) * 180.0 / PI).toFloat()
        val wristWeaponAngleDeg = abs((bestIdx - halfSpanSteps) * 5f)
        val visualConf = ((snr - 1.2f) / 1.8f).coerceIn(0f, 1f)
        val combinedConf = (wrist.confidence * 0.45f + visualConf * 0.55f).coerceIn(0f, 1f)
        if (combinedConf < 0.40f) return null

        return WeaponEstimate(
            startX = wrist.x,
            startY = wrist.y,
            endX = wrist.x + ux * rayLenSrc,
            endY = wrist.y + uy * rayLenSrc,
            axisAngleDeg = axisAngleDeg,
            wristWeaponAngleDeg = wristWeaponAngleDeg,
            confidence = combinedConf,
            methodTag = "ONE_HAND_RAY"
        )
    }

    /**
     * Scores ridge / straight-edge contrast along a ray from (ox, oy) at angle [theta].
     * A thin dark or bright blade/rod yields high perpendicular contrast against both flanks.
     */
    private fun scoreRayEdgeStrength(
        luma: LumaFrame,
        ox: Float,
        oy: Float,
        theta: Float,
        length: Float
    ): Float {
        val ux = cos(theta)
        val uy = sin(theta)
        // Normal vector perpendicular to ray
        val nx = -uy
        val ny = ux

        val samples = max(8, (length / 2.5f).toInt().coerceAtMost(28))
        val flankOffset = 2.5f
        var sumContrast = 0f
        var strongSteps = 0

        for (i in 2..samples) {
            val d = length * i / samples
            val px = ox + ux * d
            val py = oy + uy * d
            if (px < 3f || px >= luma.width - 3f || py < 3f || py >= luma.height - 3f) break

            val center = luma.sample(px, py)
            val left = luma.sample(px + nx * flankOffset, py + ny * flankOffset)
            val right = luma.sample(px - nx * flankOffset, py - ny * flankOffset)

            // Ridge response (rod darker or brighter than surroundings) + step-edge response
            val ridge = abs(center - (left + right) * 0.5f)
            val edge = abs(left - right) * 0.5f
            val local = max(ridge, edge)
            sumContrast += local
            if (local >= 16f) strongSteps++
        }

        val count = max(1, samples - 1)
        val meanContrast = sumContrast / count
        val continuity = strongSteps.toFloat() / count
        return meanContrast * (0.45f + 0.55f * continuity)
    }

    private fun scoreSegmentSupport(
        luma: LumaFrame,
        x0: Float,
        y0: Float,
        x1: Float,
        y1: Float
    ): Float {
        val len = hypot(x1 - x0, y1 - y0)
        if (len < 6f) return 0f
        val theta = atan2(y1 - y0, x1 - x0)
        val strength = scoreRayEdgeStrength(luma, x0, y0, theta, min(len, 90f))
        return (strength / 35f).coerceIn(0f, 1f)
    }

    private fun estimateTorsoLength(kps: List<Keypoint>, boxHeight: Float): Float {
        val ls = kps[CocoKeypoint.LEFT_SHOULDER.index]
        val rs = kps[CocoKeypoint.RIGHT_SHOULDER.index]
        val lh = kps[CocoKeypoint.LEFT_HIP.index]
        val rh = kps[CocoKeypoint.RIGHT_HIP.index]
        if (ls.confidence > 0.25f && rs.confidence > 0.25f && lh.confidence > 0.25f && rh.confidence > 0.25f) {
            val sx = (ls.x + rs.x) * 0.5f
            val sy = (ls.y + rs.y) * 0.5f
            val hx = (lh.x + rh.x) * 0.5f
            val hy = (lh.y + rh.y) * 0.5f
            val d = hypot(sx - hx, sy - hy)
            if (d > 10f) return d
        }
        return max(24f, boxHeight * 0.30f)
    }

    private fun angleBetween(ax: Float, ay: Float, bx: Float, by: Float): Float {
        val ma = hypot(ax, ay)
        val mb = hypot(bx, by)
        if (ma < 1e-4f || mb < 1e-4f) return 0f
        val dot = ((ax * bx + ay * by) / (ma * mb)).coerceIn(-1f, 1f)
        return (acos(dot) * 180.0 / PI).toFloat()
    }
}
