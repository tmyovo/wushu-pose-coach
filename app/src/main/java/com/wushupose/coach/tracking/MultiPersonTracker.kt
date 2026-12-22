package com.wushupose.coach.tracking

import com.wushupose.coach.model.BoundingBox
import com.wushupose.coach.model.Keypoint
import com.wushupose.coach.model.PersonDetection
import com.wushupose.coach.model.TrackedPerson
import com.wushupose.coach.model.WeaponEstimate
import com.wushupose.coach.pose.SkeletonOneEuroFilter
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight ByteTrack-inspired multi-person tracker with constant-velocity box prediction,
 * two-stage (high/low confidence) association, combined IoU + normalized center distance cost,
 * short-term occlusion coasting, and per-track One-Euro keypoint smoothing.
 *
 * Keeps P1, P2, P3... stable across 4–20+ trainees in martial arts / military drill formations.
 */
class MultiPersonTracker(
    private val highConfThreshold: Float = 0.42f,
    private val lowConfThreshold: Float = 0.22f,
    private val maxMatchCostHigh: Float = 0.72f,
    private val maxMatchCostLow: Float = 0.62f,
    private val maxLostFrames: Int = 14
) {

    private class InternalTrack(
        val id: Int,
        var box: BoundingBox,
        var score: Float,
        var keypoints: List<Keypoint>,
        var weapon: WeaponEstimate?,
        var vx: Float = 0f,
        var vy: Float = 0f,
        var vw: Float = 0f,
        var vh: Float = 0f,
        var ageFrames: Int = 1,
        var lostFrames: Int = 0,
        val skeletonFilter: SkeletonOneEuroFilter = SkeletonOneEuroFilter()
    ) {
        fun predictBox(): BoundingBox {
            // Dampen velocity when coasting so boxes don't drift off screen
            val damp = if (lostFrames == 0) 0.7f else 0.35f
            val cx = box.centerX + vx * damp
            val cy = box.centerY + vy * damp
            val w = max(8f, box.width + vw * damp * 0.5f)
            val h = max(8f, box.height + vh * damp * 0.5f)
            return BoundingBox(cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f)
        }

        fun update(det: PersonDetection, timestampMs: Long) {
            val alpha = 0.45f
            val newVx = det.box.centerX - box.centerX
            val newVy = det.box.centerY - box.centerY
            val newVw = det.box.width - box.width
            val newVh = det.box.height - box.height

            vx = alpha * newVx + (1f - alpha) * vx
            vy = alpha * newVy + (1f - alpha) * vy
            vw = alpha * newVw + (1f - alpha) * vw
            vh = alpha * newVh + (1f - alpha) * vh

            box = det.box
            score = det.score
            keypoints = skeletonFilter.smooth(det.keypoints, timestampMs)
            weapon = det.weapon
            ageFrames++
            lostFrames = 0
        }

        fun toTrackedPerson(): TrackedPerson = TrackedPerson(
            trackId = id,
            box = box,
            score = score,
            keypoints = keypoints,
            weapon = weapon,
            ageFrames = ageFrames,
            coastingFrames = lostFrames
        )
    }

    private var nextTrackId = 1
    private val tracks = mutableListOf<InternalTrack>()

    fun reset() {
        tracks.clear()
        nextTrackId = 1
    }

    fun update(detections: List<PersonDetection>, timestampMs: Long): List<TrackedPerson> {
        val highDets = detections.filter { it.score >= highConfThreshold }
        val lowDets = detections.filter {
            it.score >= lowConfThreshold && it.score < highConfThreshold
        }

        val predictedBoxes = tracks.associate { it.id to it.predictBox() }
        val matchedTrackIds = HashSet<Int>()
        val matchedHighIndices = HashSet<Int>()

        // Stage 1: Match active tracks against high-confidence detections
        val stage1Matches = greedyAssign(
            tracks = tracks,
            predictedBoxes = predictedBoxes,
            detections = highDets,
            maxCost = maxMatchCostHigh
        )
        for ((track, detIdx) in stage1Matches) {
            track.update(highDets[detIdx], timestampMs)
            matchedTrackIds.add(track.id)
            matchedHighIndices.add(detIdx)
        }

        // Stage 2 (ByteTrack recovery): Match remaining unmatched tracks with low-confidence detections
        val remainingTracks = tracks.filter { it.id !in matchedTrackIds }
        if (remainingTracks.isNotEmpty() && lowDets.isNotEmpty()) {
            val stage2Matches = greedyAssign(
                tracks = remainingTracks,
                predictedBoxes = predictedBoxes,
                detections = lowDets,
                maxCost = maxMatchCostLow
            )
            for ((track, detIdx) in stage2Matches) {
                track.update(lowDets[detIdx], timestampMs)
                matchedTrackIds.add(track.id)
            }
        }

        // Increment lost counter on unmatched tracks & prune expired tracks
        val iterator = tracks.iterator()
        while (iterator.hasNext()) {
            val track = iterator.next()
            if (track.id !in matchedTrackIds) {
                track.lostFrames++
                if (track.lostFrames > maxLostFrames) {
                    iterator.remove()
                }
            }
        }

        // Spawn new tracks for unmatched high-confidence detections (sorted left-to-right for intuitive P1..Pn)
        val unmatchedNewDets = highDets.indices
            .filter { it !in matchedHighIndices }
            .map { highDets[it] }
            .sortedBy { it.box.centerX }

        for (det in unmatchedNewDets) {
            // Avoid spawning duplicate track right on top of an already matched track
            val overlapsExisting = tracks.any { it.lostFrames == 0 && it.box.iou(det.box) > 0.65f }
            if (overlapsExisting) continue

            val filter = SkeletonOneEuroFilter()
            val smoothed = filter.smooth(det.keypoints, timestampMs)
            val newTrack = InternalTrack(
                id = nextTrackId++,
                box = det.box,
                score = det.score,
                keypoints = smoothed,
                weapon = det.weapon,
                skeletonFilter = filter
            )
            tracks.add(newTrack)
        }

        // Return currently visible tracks (plus up to 2 frames of smooth coasting to avoid blink-out)
        return tracks
            .filter { it.lostFrames <= 2 }
            .sortedBy { it.id }
            .map { it.toTrackedPerson() }
    }

    private fun greedyAssign(
        tracks: List<InternalTrack>,
        predictedBoxes: Map<Int, BoundingBox>,
        detections: List<PersonDetection>,
        maxCost: Float
    ): List<Pair<InternalTrack, Int>> {
        if (tracks.isEmpty() || detections.isEmpty()) return emptyList()

        data class PairCost(val track: InternalTrack, val detIdx: Int, val cost: Float)

        val candidates = ArrayList<PairCost>(tracks.size * detections.size)
        for (track in tracks) {
            val predBox = predictedBoxes[track.id] ?: track.box
            val diag = max(20f, hypot(predBox.width, predBox.height))
            for (j in detections.indices) {
                val detBox = detections[j].box
                val iou = predBox.iou(detBox)
                val centerDist = hypot(
                    predBox.centerX - detBox.centerX,
                    predBox.centerY - detBox.centerY
                )
                val normDist = min(1.5f, centerDist / diag)
                val sizeRatio = min(
                    max(predBox.height, detBox.height) / max(1f, min(predBox.height, detBox.height)),
                    3f
                )
                val sizePenalty = ((sizeRatio - 1f) * 0.25f).coerceAtMost(0.35f)

                val cost = 0.60f * (1f - iou) + 0.30f * min(1f, normDist) + 0.10f * sizePenalty
                if (cost <= maxCost) {
                    candidates.add(PairCost(track, j, cost))
                }
            }
        }

        candidates.sortBy { it.cost }
        val usedTracks = HashSet<Int>()
        val usedDets = HashSet<Int>()
        val result = ArrayList<Pair<InternalTrack, Int>>()

        for (c in candidates) {
            if (c.track.id in usedTracks || c.detIdx in usedDets) continue
            usedTracks.add(c.track.id)
            usedDets.add(c.detIdx)
            result.add(c.track to c.detIdx)
        }
        return result
    }
}
