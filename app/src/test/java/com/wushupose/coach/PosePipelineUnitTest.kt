package com.wushupose.coach

import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.BoundingBox
import com.wushupose.coach.model.CocoKeypoint
import com.wushupose.coach.model.DetectionConfig
import com.wushupose.coach.model.Keypoint
import com.wushupose.coach.model.MetricType
import com.wushupose.coach.model.PersonDetection
import com.wushupose.coach.model.TemplateFrame
import com.wushupose.coach.model.TrackedPerson
import com.wushupose.coach.model.WeaponMode
import com.wushupose.coach.pose.ActionEvaluator
import com.wushupose.coach.pose.OneEuroScalarFilter
import com.wushupose.coach.pose.PoseFeatureExtractor
import com.wushupose.coach.pose.PoseFeatureFrame
import com.wushupose.coach.pose.SubsequenceDtwMatcher
import com.wushupose.coach.template.ActionTemplateJsonCodec
import com.wushupose.coach.tracking.MultiPersonTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class PosePipelineUnitTest {

    private fun buildSyntheticSkeleton(
        offsetX: Float = 200f,
        leftElbowBent90: Boolean = false,
        occludeLeftAnkle: Boolean = false
    ): List<Keypoint> {
        val kps = MutableList(17) { Keypoint(offsetX, 100f, 0.95f) }
        kps[CocoKeypoint.NOSE.index] = Keypoint(offsetX, 60f, 0.95f)
        kps[CocoKeypoint.LEFT_SHOULDER.index] = Keypoint(offsetX - 25f, 100f, 0.95f)
        kps[CocoKeypoint.RIGHT_SHOULDER.index] = Keypoint(offsetX + 25f, 100f, 0.95f)

        // Left arm: straight down (~180 deg) OR bent 90 deg forward
        kps[CocoKeypoint.LEFT_ELBOW.index] = Keypoint(offsetX - 25f, 150f, 0.95f)
        kps[CocoKeypoint.LEFT_WRIST.index] = if (leftElbowBent90) {
            Keypoint(offsetX - 75f, 150f, 0.95f)
        } else {
            Keypoint(offsetX - 25f, 200f, 0.95f)
        }

        // Right arm: straight down (~180 deg)
        kps[CocoKeypoint.RIGHT_ELBOW.index] = Keypoint(offsetX + 25f, 150f, 0.95f)
        kps[CocoKeypoint.RIGHT_WRIST.index] = Keypoint(offsetX + 25f, 200f, 0.95f)

        // Torso & legs (upright standing)
        kps[CocoKeypoint.LEFT_HIP.index] = Keypoint(offsetX - 18f, 200f, 0.95f)
        kps[CocoKeypoint.RIGHT_HIP.index] = Keypoint(offsetX + 18f, 200f, 0.95f)
        kps[CocoKeypoint.LEFT_KNEE.index] = Keypoint(offsetX - 18f, 270f, 0.95f)
        kps[CocoKeypoint.RIGHT_KNEE.index] = Keypoint(offsetX + 18f, 270f, 0.95f)
        kps[CocoKeypoint.LEFT_ANKLE.index] = Keypoint(
            offsetX - 18f,
            340f,
            if (occludeLeftAnkle) 0.12f else 0.95f
        )
        kps[CocoKeypoint.RIGHT_ANKLE.index] = Keypoint(offsetX + 18f, 340f, 0.95f)
        return kps
    }

    @Test
    fun featureExtractorComputesAccurateAnglesAndSkipsOccludedJoints() {
        val kps = buildSyntheticSkeleton(leftElbowBent90 = true, occludeLeftAnkle = true)
        val feat = PoseFeatureExtractor.extract(kps, minKeypointConf = 0.35f)

        assertEquals(90f, feat.metrics[MetricType.LEFT_ELBOW]!!, 1.0f)
        assertEquals(180f, feat.metrics[MetricType.RIGHT_ELBOW]!!, 1.0f)
        assertEquals(180f, feat.metrics[MetricType.RIGHT_KNEE]!!, 1.0f)
        assertEquals(0f, feat.metrics[MetricType.TRUNK_LEAN]!!, 1.0f)

        // Occluded left ankle must cause LEFT_KNEE and STANCE_WIDTH to be skipped cleanly
        assertNull(feat.metrics[MetricType.LEFT_KNEE])
        assertNull(feat.metrics[MetricType.STANCE_WIDTH])
    }

    @Test
    fun oneEuroFilterSuppressesJitter() {
        val filter = OneEuroScalarFilter(minCutoff = 1.0f, beta = 0.01f)
        val raw = listOf(100f, 108f, 92f, 107f, 93f, 106f, 94f)
        val filtered = raw.mapIndexed { idx, v -> filter.filter(v, idx * 0.05) }
        val rawRange = raw.drop(2).max() - raw.drop(2).min()
        val filtRange = filtered.drop(2).max() - filtered.drop(2).min()
        assertTrue("Expected jitter attenuation ($filtRange < $rawRange)", filtRange < rawRange * 0.65f)
    }

    @Test
    fun multiPersonTrackerKeepsIdsStableAcrossMotionAndBriefOcclusion() {
        val tracker = MultiPersonTracker()
        val xs = listOf(100f, 260f, 420f, 580f)

        var initialIds: List<Int> = emptyList()
        for (frame in 0..10) {
            val dets = xs.mapIndexedNotNull { idx, baseX ->
                // Simulate person #2 briefly occluded on frames 4 and 5
                if (idx == 1 && (frame == 4 || frame == 5)) return@mapIndexedNotNull null
                val x = baseX + frame * 4f
                PersonDetection(
                    box = BoundingBox(x - 35f, 80f, x + 35f, 300f),
                    score = 0.85f,
                    keypoints = buildSyntheticSkeleton(offsetX = x)
                )
            }
            val tracked = tracker.update(dets, timestampMs = frame * 66L)
            if (frame == 0) {
                initialIds = tracked.map { it.trackId }
                assertEquals(listOf(1, 2, 3, 4), initialIds)
            }
            if (frame == 10) {
                assertEquals(initialIds, tracked.map { it.trackId })
            }
        }
    }

    @Test
    fun subsequenceDtwAlignsVariableSpeedMotion() {
        // Template: left elbow smoothly opens from 90 deg -> 170 deg across 9 frames
        val templateFrames = (0..8).map { i ->
            val elbow = 90f + i * 10f
            PoseFeatureFrame(
                timestampMs = i * 150L,
                metrics = mapOf(
                    MetricType.LEFT_ELBOW to elbow,
                    MetricType.RIGHT_KNEE to 150f,
                    MetricType.TRUNK_LEAN to 10f
                ),
                confidences = mapOf(
                    MetricType.LEFT_ELBOW to 0.95f,
                    MetricType.RIGHT_KNEE to 0.95f,
                    MetricType.TRUNK_LEAN to 0.95f
                ),
                normalizedKeypoints = emptyList()
            )
        }

        // Observed trainee moves faster (reaches 170 deg in 5 frames instead of 9)
        val fasterObs = listOf(90f, 112f, 134f, 152f, 170f).mapIndexed { i, elbow ->
            PoseFeatureFrame(
                timestampMs = i * 100L,
                metrics = mapOf(
                    MetricType.LEFT_ELBOW to elbow,
                    MetricType.RIGHT_KNEE to 150f,
                    MetricType.TRUNK_LEAN to 10f
                ),
                confidences = mapOf(
                    MetricType.LEFT_ELBOW to 0.95f,
                    MetricType.RIGHT_KNEE to 0.95f,
                    MetricType.TRUNK_LEAN to 0.95f
                ),
                normalizedKeypoints = emptyList()
            )
        }

        val result = SubsequenceDtwMatcher.match(fasterObs, templateFrames)
        assertTrue("Expected high score for faster identical motion, got ${result.score}", result.score > 85f)
        assertEquals(8, result.matchedTemplateIndex)
    }

    @Test
    fun actionEvaluatorAppliesDebounceAndHighlightsExactFailingLimb() {
        val standardKps = buildSyntheticSkeleton(leftElbowBent90 = false)
        val standardFeat = PoseFeatureExtractor.extract(standardKps)
        val template = ActionTemplate(
            id = "test_tpl",
            name = "直臂测试",
            weaponMode = WeaponMode.NONE,
            frames = listOf(standardFeat.toTemplateFrame())
        )

        val evaluator = ActionEvaluator(triggerStreakFrames = 3, clearStreakFrames = 3)
        evaluator.setTemplate(template)
        val config = DetectionConfig(toleranceScale = 1.0f)

        // Frame 1: standard pose -> green
        val pOk = TrackedPerson(1, BoundingBox(150f, 50f, 250f, 350f), 0.9f, standardKps)
        val resOk = evaluator.evaluateFrame(listOf(pOk), config, 100L).first()
        assertTrue(resOk.isStandard)
        assertTrue(resOk.errorBones.isEmpty())

        // Frames 2..4: left elbow suddenly bends to 90 deg (error = 90 deg vs 180 deg)
        val badKps = buildSyntheticSkeleton(leftElbowBent90 = true)
        val pBad = TrackedPerson(1, BoundingBox(150f, 50f, 250f, 350f), 0.9f, badKps)
        val f2 = evaluator.evaluateFrame(listOf(pBad), config, 200L).first()
        // First single frame must NOT immediately flicker red!
        assertTrue("Single-frame spike should be debounced", f2.isStandard)

        evaluator.evaluateFrame(listOf(pBad), config, 300L)
        val f4 = evaluator.evaluateFrame(listOf(pBad), config, 400L).first()
        assertFalse("Sustained elbow error must turn red", f4.isStandard)
        assertNotNull(f4.primaryIssue)
        assertTrue(f4.primaryIssue!!.contains("左肘"))
        assertTrue(CocoKeypoint.LEFT_ELBOW.index in f4.errorJoints)
        assertTrue(f4.errorBones.isNotEmpty())

        // Recover for 3 frames -> returns cleanly to green
        evaluator.evaluateFrame(listOf(pOk), config, 500L)
        evaluator.evaluateFrame(listOf(pOk), config, 600L)
        val recovered = evaluator.evaluateFrame(listOf(pOk), config, 700L).first()
        assertTrue("Should recover back to green after sustained correction", recovered.isStandard)
    }

    @Test
    fun templateJsonCodecRoundTripsCleanly() {
        val original = ActionTemplate(
            id = "tpl_roundtrip",
            name = "刺刀突刺",
            description = "单元测试模板",
            weaponMode = WeaponMode.TWO_HAND,
            sampleFps = 8f,
            durationMs = 1200L,
            frames = listOf(
                TemplateFrame(
                    timestampMs = 0L,
                    metrics = mapOf(MetricType.LEFT_ELBOW.name to 125.5f, MetricType.WEAPON_AXIS.name to -12.0f),
                    metricConfidences = mapOf(MetricType.LEFT_ELBOW.name to 0.9f, MetricType.WEAPON_AXIS.name to 0.85f)
                )
            )
        )
        val json = ActionTemplateJsonCodec.encode(original)
        val decoded = ActionTemplateJsonCodec.decode(json)

        assertEquals(original.id, decoded.id)
        assertEquals(original.name, decoded.name)
        assertEquals(WeaponMode.TWO_HAND, decoded.weaponMode)
        assertEquals(1, decoded.frames.size)
        assertTrue(abs(decoded.frames[0].metrics[MetricType.LEFT_ELBOW.name]!! - 125.5f) < 1e-3f)
    }

    @Test
    fun decodesPresetJsonMissingOptionalFieldsWithoutNullPointerCrash() {
        // Simulates bundled preset JSONs omitting normalizedKeypoints/description/metricConfidences
        val minimalJson = """
            {
              "id": "preset_minimal",
              "name": "刺刀突刺示例",
              "frames": [
                {
                  "timestampMs": 0,
                  "metrics": {
                    "LEFT_ELBOW": 160.0,
                    "RIGHT_KNEE": 170.0
                  }
                }
              ]
            }
        """.trimIndent()

        val decoded = ActionTemplateJsonCodec.decode(minimalJson)
        assertEquals("", decoded.description)
        assertEquals(WeaponMode.NONE, decoded.weaponMode)
        assertNotNull(decoded.frames[0].normalizedKeypoints)
        assertTrue(decoded.frames[0].normalizedKeypoints.isEmpty())

        // Must pass through ActionEvaluator.setTemplate & evaluateFrame with zero NPE
        val evaluator = ActionEvaluator()
        evaluator.setTemplate(decoded)
        val p = TrackedPerson(1, BoundingBox(100f, 50f, 220f, 350f), 0.9f, buildSyntheticSkeleton())
        val evals = evaluator.evaluateFrame(listOf(p), DetectionConfig(), 100L)
        assertEquals(1, evals.size)
    }
}
