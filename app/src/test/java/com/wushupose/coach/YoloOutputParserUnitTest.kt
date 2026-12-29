package com.wushupose.coach

import com.wushupose.coach.inference.ImageUtils
import com.wushupose.coach.inference.LetterboxInfo
import com.wushupose.coach.inference.LumaFrame
import com.wushupose.coach.inference.WeaponAxisEstimator
import com.wushupose.coach.inference.YoloPoseOutputParser
import com.wushupose.coach.model.BoundingBox
import com.wushupose.coach.model.CocoKeypoint
import com.wushupose.coach.model.Keypoint
import com.wushupose.coach.model.PersonDetection
import com.wushupose.coach.model.WeaponMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

class YoloOutputParserUnitTest {

    @Test
    fun parsesChannelsFirst56xNWithLetterboxAndNms() {
        // 1280x720 image letterboxed into 480x480 -> scale = 480/1280 = 0.375, padY = (480 - 270)/2 = 105
        val lb = LetterboxInfo(
            inputWidth = 480,
            inputHeight = 480,
            scale = 0.375f,
            padX = 0f,
            padY = 105f,
            srcWidth = 1280,
            srcHeight = 720
        )

        val numAnchors = 3
        val raw = FloatArray(56 * numAnchors)

        fun setVal(ch: Int, anchor: Int, v: Float) {
            raw[ch * numAnchors + anchor] = v
        }

        // Anchor 0: Person 1 (left side), high score 0.90
        setVal(0, 0, 120f) // cx
        setVal(1, 0, 240f) // cy -> (240 - 105)/0.375 = 360
        setVal(2, 0, 80f)  // w
        setVal(3, 0, 180f) // h
        setVal(4, 0, 0.90f)
        for (k in 0 until 17) {
            setVal(5 + k * 3, 0, 120f)
            setVal(5 + k * 3 + 1, 0, 200f + k * 2f)
            setVal(5 + k * 3 + 2, 0, 0.92f)
        }

        // Anchor 1: Duplicate overlapping Person 1 with lower score 0.70 (should be suppressed by NMS)
        setVal(0, 1, 122f)
        setVal(1, 1, 242f)
        setVal(2, 1, 82f)
        setVal(3, 1, 180f)
        setVal(4, 1, 0.70f)

        // Anchor 2: Person 2 (right side), distinct box, score 0.85
        setVal(0, 2, 360f)
        setVal(1, 2, 240f)
        setVal(2, 2, 80f)
        setVal(3, 2, 180f)
        setVal(4, 2, 0.85f)

        val dets = YoloPoseOutputParser.parse(
            rawOutput = raw,
            shape = longArrayOf(1L, 56L, numAnchors.toLong()),
            letterbox = lb,
            confThreshold = 0.35f,
            nmsIouThreshold = 0.45f
        )

        assertEquals(2, dets.size)
        assertEquals(0.90f, dets[0].score, 1e-4f)
        assertEquals(320f, dets[0].box.centerX, 1.5f)
        assertEquals(360f, dets[0].box.centerY, 1.5f)
        assertEquals(17, dets[0].keypoints.size)
    }

    @Test
    fun parsesTransposedNormalizedNx56Layout() {
        val lb = LetterboxInfo(480, 480, 1f, 0f, 0f, 480, 480)
        val raw = FloatArray(56)
        raw[0] = 0.5f  // cx -> 240
        raw[1] = 0.5f  // cy -> 240
        raw[2] = 0.25f // w -> 120
        raw[3] = 0.50f // h -> 240
        raw[4] = 0.88f
        raw[5] = 0.5f  // nose x
        raw[6] = 0.3f  // nose y
        raw[7] = 0.95f // nose conf

        val dets = YoloPoseOutputParser.parse(
            rawOutput = raw,
            shape = longArrayOf(1L, 1L, 56L),
            letterbox = lb,
            confThreshold = 0.35f
        )

        assertEquals(1, dets.size)
        assertEquals(240f, dets[0].box.centerX, 1f)
        assertEquals(120f, dets[0].box.width, 1f)
        assertEquals(144f, dets[0].keypoints[0].y, 1f)
    }

    @Test
    fun twoHandWeaponEstimatorComputesShaftAxis() {
        val kps = MutableList(17) { Keypoint(200f, 200f, 0.95f) }
        kps[CocoKeypoint.LEFT_SHOULDER.index] = Keypoint(180f, 140f, 0.95f)
        kps[CocoKeypoint.RIGHT_SHOULDER.index] = Keypoint(220f, 140f, 0.95f)
        kps[CocoKeypoint.LEFT_HIP.index] = Keypoint(185f, 240f, 0.95f)
        kps[CocoKeypoint.RIGHT_HIP.index] = Keypoint(215f, 240f, 0.95f)
        kps[CocoKeypoint.RIGHT_ELBOW.index] = Keypoint(210f, 190f, 0.95f)
        kps[CocoKeypoint.RIGHT_WRIST.index] = Keypoint(240f, 190f, 0.95f)
        kps[CocoKeypoint.LEFT_WRIST.index] = Keypoint(310f, 190f, 0.95f) // Horizontal thrust pointing +X (0 deg)

        val person = PersonDetection(
            box = BoundingBox(140f, 100f, 340f, 380f),
            score = 0.92f,
            keypoints = kps
        )

        val weapon = WeaponAxisEstimator.estimate(
            luma = null,
            person = person,
            weaponMode = WeaponMode.TWO_HAND,
            minKpConf = 0.35f
        )

        assertNotNull(weapon)
        assertEquals(0f, weapon!!.axisAngleDeg, 2f)
        assertTrue(weapon.confidence >= 0.5f)
    }

    @Test
    fun oneHandWeaponEstimatorDetectsSyntheticBladeAndDegradesOnNoise() {
        val w = 240
        val h = 240
        val brightBg = ByteArray(w * h) { 220.toByte() }

        // Draw a sharp dark bayonet blade extending from wrist (120, 120) at +20 degrees for 55px
        val angleRad = Math.toRadians(20.0)
        for (d in 0..55) {
            val px = (120.0 + d * cos(angleRad)).roundToInt()
            val py = (120.0 + d * sin(angleRad)).roundToInt()
            for (dy in -1..1) {
                for (dx in -1..1) {
                    val x = (px + dx).coerceIn(0, w - 1)
                    val y = (py + dy).coerceIn(0, h - 1)
                    brightBg[y * w + x] = 20.toByte()
                }
            }
        }

        val kps = MutableList(17) { Keypoint(100f, 120f, 0.9f) }
        kps[CocoKeypoint.RIGHT_ELBOW.index] = Keypoint(70f, 120f, 0.95f)
        kps[CocoKeypoint.RIGHT_WRIST.index] = Keypoint(120f, 120f, 0.95f) // forearm points 0 deg (+X)
        kps[CocoKeypoint.LEFT_WRIST.index] = Keypoint(90f, 140f, 0.10f)  // occluded left wrist

        val person = PersonDetection(
            box = BoundingBox(50f, 40f, 200f, 220f),
            score = 0.9f,
            keypoints = kps
        )

        val lumaWithBlade = LumaFrame(w, h, w, h, brightBg)
        val detected = WeaponAxisEstimator.estimate(lumaWithBlade, person, WeaponMode.ONE_HAND)
        assertNotNull(detected)
        assertTrue("Expected blade angle near 20°, got ${detected!!.axisAngleDeg}", abs(detected.axisAngleDeg - 20f) <= 10f)

        // Flat empty frame -> graceful degradation to null (no crash, no false alarm)
        val flatFrame = LumaFrame(w, h, w, h, ByteArray(w * h) { 128.toByte() })
        val degraded = WeaponAxisEstimator.estimate(flatFrame, person, WeaponMode.ONE_HAND)
        assertNull(degraded)
    }

    @Test
    fun yuv420ToArgbHandlesPlanarAndSemiPlanarStridesSafely() {
        // 8x6 neutral gray frame (Y=128, U=128, V=128) with padded OEM rowStride=12 and semi-planar pixelStride=2
        val srcW = 8
        val srcH = 6
        val yRowStride = 12
        val uvRowStride = 12
        val yBytes = ByteArray(yRowStride * srcH) { 128.toByte() }
        val uBytes = ByteArray(uvRowStride * (srcH / 2)) { 128.toByte() }
        val vBytes = ByteArray(uvRowStride * (srcH / 2)) { 128.toByte() }

        val argb = ImageUtils.yuv420ToArgbPixels(
            yBytes = yBytes,
            uBytes = uBytes,
            vBytes = vBytes,
            srcWidth = srcW,
            srcHeight = srcH,
            yRowStride = yRowStride,
            yPixelStride = 1,
            uRowStride = uvRowStride,
            uPixelStride = 2,
            vRowStride = uvRowStride,
            vPixelStride = 2,
            outWidth = 4,
            outHeight = 3
        )

        assertEquals(12, argb.size)
        for (px in argb) {
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            assertTrue("Expected neutral gray near 130, got ($r,$g,$b)", abs(r - g) <= 2 && abs(g - b) <= 2 && r in 120..140)
        }
    }
}
