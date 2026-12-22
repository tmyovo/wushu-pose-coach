package com.wushupose.coach.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import com.wushupose.coach.model.BoneEdge
import com.wushupose.coach.model.DetectionConfig
import com.wushupose.coach.model.OverlayRenderState
import com.wushupose.coach.model.PersonEvaluation
import com.wushupose.coach.model.SkeletonTopology
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Transparent hardware-accelerated Canvas overlay rendering:
 * - Normal trainees: translucent green bounding box + green skeleton + compact score badge.
 * - Non-standard trainees: bold red outer frame + corner highlights + readable red warning pill
 *   ("P2: 左肘过弯" / "P4: 重心偏高") + bright RED offending limb segments & joint markers.
 * - Optional handheld weapon vector line (cyan when standard, red when deviated).
 */
class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val density = resources.displayMetrics.density

    private var state: OverlayRenderState = OverlayRenderState()
    private var config: DetectionConfig = DetectionConfig()

    // Normal state paints (semi-transparent green so training ground remains unobstructed)
    private val normalBoxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 34, 197, 94)
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * density
    }

    private val normalBonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 34, 197, 94)
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * density
        strokeCap = Paint.Cap.ROUND
    }

    private val mutedBonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(145, 148, 163, 184)
        style = Paint.Style.STROKE
        strokeWidth = 2.3f * density
        strokeCap = Paint.Cap.ROUND
    }

    private val normalJointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 74, 222, 128)
        style = Paint.Style.FILL
    }

    private val mutedJointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 203, 213, 225)
        style = Paint.Style.FILL
    }

    // Alert state paints (bold red box, red limb segments, red+white joint dots)
    private val alertBoxGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(85, 255, 46, 59)
        style = Paint.Style.STROKE
        strokeWidth = 8.0f * density
    }

    private val alertBoxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 46, 59)
        style = Paint.Style.STROKE
        strokeWidth = 3.8f * density
    }

    private val alertBonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 46, 59)
        style = Paint.Style.STROKE
        strokeWidth = 5.0f * density
        strokeCap = Paint.Cap.ROUND
    }

    private val alertJointOuterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 46, 59)
        style = Paint.Style.FILL
    }

    private val alertJointInnerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }

    // Weapon axis paints
    private val weaponNormalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 3.2f * density
        strokeCap = Paint.Cap.ROUND
        pathEffect = DashPathEffect(floatArrayOf(10f * density, 5f * density), 0f)
    }

    private val weaponNormalArrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 3.0f * density
        strokeCap = Paint.Cap.ROUND
    }

    private val weaponAlertPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 46, 59)
        style = Paint.Style.STROKE
        strokeWidth = 4.4f * density
        strokeCap = Paint.Cap.ROUND
    }

    // Badge pills & text
    private val normalBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(195, 21, 128, 61)
        style = Paint.Style.FILL
    }

    private val alertBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 220, 38, 38)
        style = Paint.Style.FILL
    }

    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 12.5f * density
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val rectScratch = RectF()
    private val pillScratch = RectF()

    fun update(newState: OverlayRenderState, newConfig: DetectionConfig) {
        state = newState
        config = newConfig
        postInvalidateOnAnimation()
    }

    fun clear() {
        state = OverlayRenderState()
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (state.sourceWidth <= 0 || state.sourceHeight <= 0 || state.evaluations.isEmpty()) return

        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        // FIT_CENTER projection matching PreviewView(FIT_CENTER) and PlayerView(RESIZE_MODE_FIT)
        val scale = min(viewW / state.sourceWidth, viewH / state.sourceHeight)
        val offsetX = (viewW - state.sourceWidth * scale) * 0.5f
        val offsetY = (viewH - state.sourceHeight * scale) * 0.5f
        val mirror = state.mirrorX
        val srcW = state.sourceWidth.toFloat()

        fun mapX(x: Float): Float =
            if (mirror) offsetX + (srcW - x) * scale else offsetX + x * scale

        fun mapY(y: Float): Float = offsetY + y * scale

        // Draw standard trainees first, then non-standard trainees on top so red alerts are never obscured
        val ordered = state.evaluations.sortedBy { if (it.isStandard) 0 else 1 }

        for (eval in ordered) {
            drawPersonEvaluation(canvas, eval, ::mapX, ::mapY, viewW, viewH)
        }
    }

    private fun drawPersonEvaluation(
        canvas: Canvas,
        eval: PersonEvaluation,
        mapX: (Float) -> Float,
        mapY: (Float) -> Float,
        viewW: Float,
        viewH: Float
    ) {
        val person = eval.person
        val box = person.box
        val xA = mapX(box.left)
        val xB = mapX(box.right)
        val left = min(xA, xB)
        val right = max(xA, xB)
        val top = mapY(box.top)
        val bottom = mapY(box.bottom)

        rectScratch.set(left, top, right, bottom)
        val cornerR = 6f * density

        if (eval.isStandard) {
            canvas.drawRoundRect(rectScratch, cornerR, cornerR, normalBoxPaint)
        } else {
            canvas.drawRoundRect(rectScratch, cornerR, cornerR, alertBoxGlowPaint)
            canvas.drawRoundRect(rectScratch, cornerR, cornerR, alertBoxPaint)
        }

        // Draw skeleton (bones + joints)
        if (config.showSkeleton && person.keypoints.size >= 17) {
            drawSkeleton(canvas, eval, mapX, mapY)
        }

        // Draw weapon vector line if detected
        val weapon = person.weapon
        if (config.showWeaponAxis && weapon != null && weapon.confidence >= 0.38f) {
            drawWeaponVector(
                canvas = canvas,
                sx = mapX(weapon.startX),
                sy = mapY(weapon.startY),
                ex = mapX(weapon.endX),
                ey = mapY(weapon.endY),
                isAlert = eval.weaponError
            )
        }

        // Draw top status/warning pill
        if (config.showLabels) {
            val labelText = if (eval.isStandard) {
                "${person.label} · ${eval.matchScore.roundToInt()}%"
            } else {
                val issue = eval.primaryIssue ?: "姿态偏差"
                "${person.label}: $issue"
            }
            drawHeaderBadge(
                canvas = canvas,
                text = labelText,
                anchorLeft = left,
                anchorTop = top,
                isAlert = !eval.isStandard,
                viewW = viewW,
                viewH = viewH
            )
        }
    }

    private fun drawSkeleton(
        canvas: Canvas,
        eval: PersonEvaluation,
        mapX: (Float) -> Float,
        mapY: (Float) -> Float
    ) {
        val kps = eval.person.keypoints
        val minConf = config.minKeypointConfidence

        // Pass 1: Non-error bones first
        for (edge in SkeletonTopology.BONES) {
            val a = kps[edge.start]
            val b = kps[edge.end]
            if (a.confidence < minConf || b.confidence < minConf) continue

            val normEdge = edge.normalized()
            if (normEdge in eval.errorBones) continue

            val paint = if (eval.isStandard) normalBonePaint else mutedBonePaint
            canvas.drawLine(mapX(a.x), mapY(a.y), mapX(b.x), mapY(b.y), paint)
        }

        // Pass 2: Offending RED limb segments on top so they stand out crisply
        for (edge in SkeletonTopology.BONES) {
            val normEdge = edge.normalized()
            if (normEdge !in eval.errorBones) continue
            val a = kps[edge.start]
            val b = kps[edge.end]
            if (a.confidence < minConf || b.confidence < minConf) continue
            canvas.drawLine(mapX(a.x), mapY(a.y), mapX(b.x), mapY(b.y), alertBonePaint)
        }

        // Pass 3: Joint circles
        val normalRadius = 3.2f * density
        val alertRadius = 5.4f * density
        val alertInnerRadius = 2.2f * density

        for (idx in 5 until kps.size) { // Focus joint dots on body joints (shoulders to ankles)
            val kp = kps[idx]
            if (kp.confidence < minConf) continue
            val cx = mapX(kp.x)
            val cy = mapY(kp.y)
            if (idx in eval.errorJoints) {
                canvas.drawCircle(cx, cy, alertRadius, alertJointOuterPaint)
                canvas.drawCircle(cx, cy, alertInnerRadius, alertJointInnerPaint)
            } else {
                val p = if (eval.isStandard) normalJointPaint else mutedJointPaint
                canvas.drawCircle(cx, cy, normalRadius, p)
            }
        }
    }

    private fun drawWeaponVector(
        canvas: Canvas,
        sx: Float,
        sy: Float,
        ex: Float,
        ey: Float,
        isAlert: Boolean
    ) {
        val paint = if (isAlert) weaponAlertPaint else weaponNormalPaint
        canvas.drawLine(sx, sy, ex, ey, paint)

        // Small directional arrowhead at weapon tip
        val angle = atan2(ey - sy, ex - sx)
        val headLen = 10f * density
        val spread = 0.45f
        val x1 = ex - headLen * cos(angle - spread)
        val y1 = ey - headLen * sin(angle - spread)
        val x2 = ex - headLen * cos(angle + spread)
        val y2 = ey - headLen * sin(angle + spread)
        val arrowPaint = if (isAlert) weaponAlertPaint else weaponNormalArrowPaint
        canvas.drawLine(ex, ey, x1, y1, arrowPaint)
        canvas.drawLine(ex, ey, x2, y2, arrowPaint)
        if (isAlert) {
            canvas.drawCircle(ex, ey, 3.5f * density, alertJointOuterPaint)
        }
    }

    private fun drawHeaderBadge(
        canvas: Canvas,
        text: String,
        anchorLeft: Float,
        anchorTop: Float,
        isAlert: Boolean,
        viewW: Float,
        viewH: Float
    ) {
        val padH = 7f * density
        val padV = 4f * density
        val textW = badgeTextPaint.measureText(text)
        val fm = badgeTextPaint.fontMetrics
        val textH = fm.descent - fm.ascent

        val pillW = textW + padH * 2f
        val pillH = textH + padV * 2f

        val clampedLeft = anchorLeft.coerceIn(4f * density, max(4f * density, viewW - pillW - 4f * density))
        val preferredTop = anchorTop - pillH - 4f * density
        val clampedTop = if (preferredTop < 4f * density) {
            (anchorTop + 4f * density).coerceAtMost(max(4f * density, viewH - pillH - 4f * density))
        } else {
            preferredTop
        }

        pillScratch.set(clampedLeft, clampedTop, clampedLeft + pillW, clampedTop + pillH)
        val bgPaint = if (isAlert) alertBadgeBgPaint else normalBadgeBgPaint
        canvas.drawRoundRect(pillScratch, 6f * density, 6f * density, bgPaint)
        canvas.drawText(
            text,
            clampedLeft + padH,
            clampedTop + padV - fm.ascent,
            badgeTextPaint
        )
    }
}
