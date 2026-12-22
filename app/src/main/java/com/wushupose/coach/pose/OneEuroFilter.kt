package com.wushupose.coach.pose

import com.wushupose.coach.model.CocoKeypoint
import com.wushupose.coach.model.Keypoint
import kotlin.math.PI
import kotlin.math.abs

/**
 * Adaptive 1€ (One-Euro) low-pass filter (Casiez et al., CHI 2012).
 * Smooths out keypoint jitter when a practitioner holds a stance while keeping latency minimal
 * during explosive martial arts strikes, thrusts, and kicks.
 */
class OneEuroScalarFilter(
    private val minCutoff: Float = 1.4f,
    private val beta: Float = 0.015f,
    private val dCutoff: Float = 1.0f
) {
    private var initialized = false
    private var lastTimeSec = 0.0
    private var prevX = 0f
    private var prevDx = 0f

    fun filter(value: Float, timestampSec: Double): Float {
        if (!initialized) {
            initialized = true
            lastTimeSec = timestampSec
            prevX = value
            prevDx = 0f
            return value
        }

        val dt = (timestampSec - lastTimeSec).coerceIn(1e-3, 0.5).toFloat()
        lastTimeSec = timestampSec

        val dx = (value - prevX) / dt
        val alphaD = smoothingFactor(dt, dCutoff)
        val edX = lowPass(alphaD, dx, prevDx)
        prevDx = edX

        val cutoff = minCutoff + beta * abs(edX)
        val alpha = smoothingFactor(dt, cutoff)
        val filtered = lowPass(alpha, value, prevX)
        prevX = filtered
        return filtered
    }

    fun reset() {
        initialized = false
    }

    private fun smoothingFactor(dt: Float, cutoff: Float): Float {
        val r = (2.0 * PI * cutoff * dt).toFloat()
        return r / (r + 1f)
    }

    private fun lowPass(alpha: Float, x: Float, prev: Float): Float =
        alpha * x + (1f - alpha) * prev
}

/**
 * Per-person 17-keypoint One-Euro smoother that only updates visible keypoints and resets stale
 * joints smoothly after occlusion.
 */
class SkeletonOneEuroFilter(
    minCutoff: Float = 1.6f,
    beta: Float = 0.02f,
    private val minConfToSmooth: Float = 0.25f
) {
    private val xFilters = Array(CocoKeypoint.COUNT) { OneEuroScalarFilter(minCutoff, beta) }
    private val yFilters = Array(CocoKeypoint.COUNT) { OneEuroScalarFilter(minCutoff, beta) }
    private val confEma = FloatArray(CocoKeypoint.COUNT)
    private val seen = BooleanArray(CocoKeypoint.COUNT)

    fun smooth(keypoints: List<Keypoint>, timestampMs: Long): List<Keypoint> {
        if (keypoints.size < CocoKeypoint.COUNT) return keypoints
        val tSec = timestampMs / 1000.0
        val out = ArrayList<Keypoint>(CocoKeypoint.COUNT)

        for (i in 0 until CocoKeypoint.COUNT) {
            val kp = keypoints[i]
            if (kp.confidence >= minConfToSmooth) {
                val sx = xFilters[i].filter(kp.x, tSec)
                val sy = yFilters[i].filter(kp.y, tSec)
                val sc = if (!seen[i]) {
                    seen[i] = true
                    kp.confidence
                } else {
                    0.55f * kp.confidence + 0.45f * confEma[i]
                }
                confEma[i] = sc
                out.add(Keypoint(sx, sy, sc))
            } else {
                // Keep low confidence untouched; reset filter if occluded so reappearance snaps cleanly
                confEma[i] = kp.confidence * 0.5f
                if (kp.confidence < 0.1f) {
                    xFilters[i].reset()
                    yFilters[i].reset()
                    seen[i] = false
                }
                out.add(kp)
            }
        }
        return out
    }
}
