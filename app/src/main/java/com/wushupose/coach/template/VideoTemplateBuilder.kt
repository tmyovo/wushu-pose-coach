package com.wushupose.coach.template

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import com.wushupose.coach.inference.YoloPoseDetector
import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.BoundingBox
import com.wushupose.coach.model.PersonDetection
import com.wushupose.coach.model.TemplateFrame
import com.wushupose.coach.model.WeaponMode
import com.wushupose.coach.pose.PoseFeatureExtractor
import com.wushupose.coach.pose.SkeletonOneEuroFilter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.util.UUID
import kotlin.coroutines.coroutineContext
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class VideoMetadata(
    val durationMs: Long,
    val width: Int,
    val height: Int,
    val thumbnail: Bitmap?
)

data class ExtractionProgress(
    val currentFrame: Int,
    val totalFrames: Int,
    val validPoseFrames: Int
)

/**
 * Offline video-to-JSON-template builder.
 * Samples frames within user-trimmed [startMs, endMs], tracks the primary foreground demonstrator,
 * smooths the 17-keypoint sequence, extracts scale-invariant joint angles & weapon orientation,
 * and outputs a reusable local [ActionTemplate].
 */
class VideoTemplateBuilder(
    private val context: Context,
    private val detector: YoloPoseDetector
) {

    suspend fun inspectVideo(uri: Uri): Result<VideoMetadata> = withContext(Dispatchers.IO) {
        runCatching {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(context, uri)
                val durationMs = retriever
                    .extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 0L
                val width = retriever
                    .extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                    ?.toIntOrNull() ?: 0
                val height = retriever
                    .extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                    ?.toIntOrNull() ?: 0
                val thumb = extractScaledFrame(retriever, min(durationMs / 4L, 1000L) * 1000L, 480)
                VideoMetadata(durationMs, width, height, thumb)
            } finally {
                runCatching { retriever.release() }
            }
        }
    }

    suspend fun extractThumbnailAt(uri: Uri, timeMs: Long): Bitmap? = withContext(Dispatchers.IO) {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            extractScaledFrame(retriever, max(0L, timeMs) * 1000L, 480)
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { retriever.release() }
        }
    }

    suspend fun buildTemplateFromVideo(
        uri: Uri,
        name: String,
        description: String,
        weaponMode: WeaponMode,
        sourceType: String,
        startMs: Long,
        endMs: Long,
        desiredFps: Float = 8f,
        maxFrames: Int = 96,
        onProgress: (ExtractionProgress) -> Unit = {}
    ): Result<ActionTemplate> = withContext(Dispatchers.Default) {
        runCatching {
            if (!detector.status.isReady) {
                throw IllegalStateException("离线姿态模型尚未就绪，请先在「实时检测」页确认或导入 .onnx 模型。")
            }
            val cleanName = name.trim()
            require(cleanName.isNotEmpty()) { "请输入动作模板名称" }

            val clipStart = max(0L, startMs)
            val clipEnd = max(clipStart + 300L, endMs)
            val clipDurationMs = clipEnd - clipStart

            val rawFrameCount = ((clipDurationMs / 1000f) * desiredFps).toInt().coerceAtLeast(3)
            val totalFrames = rawFrameCount.coerceAtMost(maxFrames)
            val stepMs = if (totalFrames <= 1) 0f else clipDurationMs.toFloat() / (totalFrames - 1)
            val actualFps = if (clipDurationMs > 0L) (totalFrames * 1000f / clipDurationMs) else desiredFps

            val retriever = MediaMetadataRetriever()
            val extractedFrames = ArrayList<TemplateFrame>(totalFrames)
            val smoother = SkeletonOneEuroFilter(minCutoff = 1.5f, beta = 0.015f)
            var previousDemoBox: BoundingBox? = null

            try {
                retriever.setDataSource(context, uri)

                for (i in 0 until totalFrames) {
                    if (!coroutineContext.isActive) {
                        throw IllegalStateException("模板提取已取消")
                    }

                    val tMs = (clipStart + (i * stepMs).toLong()).coerceAtMost(clipEnd)
                    val bitmap = extractScaledFrame(retriever, tMs * 1000L, 640)
                    if (bitmap != null) {
                        try {
                            val detections = detector.detect(
                                bitmap = bitmap,
                                confThreshold = 0.30f,
                                nmsIouThreshold = 0.45f,
                                weaponMode = weaponMode,
                                enableWeapon = weaponMode != WeaponMode.NONE,
                                minKeypointConfidence = 0.30f
                            )
                            val demo = selectPrimaryDemonstrator(
                                detections = detections,
                                imgWidth = bitmap.width,
                                imgHeight = bitmap.height,
                                prevBox = previousDemoBox
                            )
                            if (demo != null) {
                                previousDemoBox = demo.box
                                val relTimeMs = tMs - clipStart
                                val smoothedKps = smoother.smooth(demo.keypoints, relTimeMs)
                                val featureFrame = PoseFeatureExtractor.extract(
                                    keypoints = smoothedKps,
                                    weapon = demo.weapon,
                                    timestampMs = relTimeMs,
                                    minKeypointConf = 0.30f,
                                    includeWeapon = weaponMode != WeaponMode.NONE
                                )
                                if (featureFrame.metrics.size >= 4) {
                                    extractedFrames.add(featureFrame.toTemplateFrame())
                                }
                            }
                        } finally {
                            bitmap.recycle()
                        }
                    }

                    onProgress(
                        ExtractionProgress(
                            currentFrame = i + 1,
                            totalFrames = totalFrames,
                            validPoseFrames = extractedFrames.size
                        )
                    )
                }
            } finally {
                runCatching { retriever.release() }
            }

            if (extractedFrames.size < 3) {
                throw IllegalStateException(
                    "裁剪区间内有效人体关键点帧数不足（仅识别到 ${extractedFrames.size} 帧），请确保示范者全身清晰入镜并重试。"
                )
            }

            ActionTemplate(
                id = "tpl_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(6)}",
                name = cleanName,
                description = description.trim(),
                weaponMode = weaponMode,
                sampleFps = actualFps,
                durationMs = clipDurationMs,
                createdAtMs = System.currentTimeMillis(),
                isPreset = false,
                sourceType = sourceType,
                schemaVersion = 1,
                frames = extractedFrames
            )
        }
    }

    /**
     * Picks the primary demonstrator even if background trainees appear in the instruction video:
     * prefers the foreground largest + centrally positioned person, and maintains spatial continuity
     * with the previous demonstrator bounding box.
     */
    private fun selectPrimaryDemonstrator(
        detections: List<PersonDetection>,
        imgWidth: Int,
        imgHeight: Int,
        prevBox: BoundingBox?
    ): PersonDetection? {
        if (detections.isEmpty()) return null
        if (detections.size == 1) return detections[0]

        val imgArea = max(1f, (imgWidth * imgHeight).toFloat())
        val imgDiag = max(1f, hypot(imgWidth.toFloat(), imgHeight.toFloat()))
        val cx = imgWidth * 0.5f
        val cy = imgHeight * 0.5f

        return detections.maxByOrNull { det ->
            val areaScore = (det.box.area / imgArea).coerceAtMost(0.65f) * 3.0f
            val centerDist = hypot(det.box.centerX - cx, det.box.centerY - cy) / imgDiag
            val centerScore = (1f - centerDist).coerceIn(0f, 1f) * 0.8f
            val continuityScore = if (prevBox != null) {
                val iou = det.box.iou(prevBox)
                val dist = hypot(det.box.centerX - prevBox.centerX, det.box.centerY - prevBox.centerY) / imgDiag
                iou * 1.4f + (1f - min(1f, dist * 2f)) * 0.8f
            } else {
                0f
            }
            (areaScore + centerScore + continuityScore) * det.score
        }
    }

    private fun extractScaledFrame(
        retriever: MediaMetadataRetriever,
        timeUs: Long,
        maxEdge: Int
    ): Bitmap? {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                retriever.getScaledFrameAtTime(
                    timeUs,
                    MediaMetadataRetriever.OPTION_CLOSEST,
                    maxEdge,
                    maxEdge
                )
            } else {
                val raw = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                    ?: return null
                val scale = min(1f, maxEdge.toFloat() / max(raw.width, raw.height))
                if (scale < 0.99f) {
                    val scaled = Bitmap.createScaledBitmap(
                        raw,
                        max(1, (raw.width * scale).toInt()),
                        max(1, (raw.height * scale).toInt()),
                        true
                    )
                    raw.recycle()
                    scaled
                } else {
                    raw
                }
            }
        } catch (_: Throwable) {
            null
        }
    }
}
