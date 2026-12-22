package com.wushupose.coach.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.LayoutInflater
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import android.widget.SeekBar
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.slider.Slider
import com.wushupose.coach.R
import com.wushupose.coach.databinding.FragmentLiveDetectBinding
import com.wushupose.coach.inference.ImageUtils
import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.OverlayRenderState
import com.wushupose.coach.model.WeaponMode
import com.wushupose.coach.pose.ActionEvaluator
import com.wushupose.coach.tracking.MultiPersonTracker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Mode 1: Real-time Multi-Person Pose Detection & Correction.
 * Supports both live CameraX stream and imported practice video playback with synchronized Canvas Overlay.
 */
@OptIn(UnstableApi::class)
class LiveDetectFragment : Fragment() {

    companion object {
        private const val TAG = "LiveDetectFragment"
    }

    private var _binding: FragmentLiveDetectBinding? = null
    private val binding get() = _binding!!
    private val sharedState: SharedAppState by activityViewModels()

    private val tracker = MultiPersonTracker()
    private val evaluator = ActionEvaluator()
    private lateinit var analysisExecutor: ExecutorService
    private val isProcessingFrame = AtomicBoolean(false)

    private var cameraProvider: ProcessCameraProvider? = null
    private var lensFacing: Int = CameraSelector.LENS_FACING_BACK
    private var isVideoMode: Boolean = false
    private var isHudExpanded: Boolean = true

    // Video playback state
    private var exoPlayer: ExoPlayer? = null
    private var videoInferenceJob: Job? = null
    private var isUserSeeking: Boolean = false
    private var playbackSpeed: Float = 1.0f
    private var forceAnalyzePausedFrame: Boolean = false

    // FPS tracking
    private var lastFrameFinishedMs: Long = 0L
    private var smoothedFps: Float = 0f

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            val b = _binding ?: return@registerForActivityResult
            if (granted) {
                b.permissionContainer.visibility = View.GONE
                if (!isVideoMode) startCamera()
            } else {
                b.permissionContainer.visibility = View.VISIBLE
            }
        }

    private val pickPracticeVideoLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) {
                enterVideoPlaybackMode(uri)
            }
        }

    private val pickOnnxModelLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) {
                Toast.makeText(requireContext(), "正在导入离线模型...", Toast.LENGTH_SHORT).show()
                sharedState.importOnnxModel(uri) { status ->
                    Toast.makeText(requireContext(), status.message, Toast.LENGTH_LONG).show()
                }
            }
        }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentLiveDetectBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        analysisExecutor = Executors.newSingleThreadExecutor()

        setupControls()
        observeSharedState()
        ensureCameraOrRequest()
    }

    private fun setupControls() {
        binding.btnGrantCamera.setOnClickListener {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
        binding.btnImportVideoNoCam.setOnClickListener {
            pickPracticeVideoLauncher.launch(arrayOf("video/*"))
        }

        binding.btnToggleHud.setOnClickListener {
            isHudExpanded = !isHudExpanded
            binding.hudControlPanel.visibility = if (isHudExpanded) View.VISIBLE else View.GONE
        }

        binding.btnSelectTemplate.setOnClickListener {
            showTemplatePickerDialog()
        }

        binding.btnFlipCamera.setOnClickListener {
            if (isVideoMode) {
                exitVideoPlaybackMode()
            } else {
                lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                    CameraSelector.LENS_FACING_FRONT
                } else {
                    CameraSelector.LENS_FACING_BACK
                }
                tracker.reset()
                evaluator.reset()
                startCamera()
            }
        }

        binding.btnImportVideo.setOnClickListener {
            pickPracticeVideoLauncher.launch(arrayOf("video/*"))
        }

        binding.btnImportModel.setOnClickListener {
            pickOnnxModelLauncher.launch(arrayOf("*/*"))
        }

        binding.tvModelStatus.setOnClickListener {
            if (!sharedState.modelStatus.value.isReady) {
                pickOnnxModelLauncher.launch(arrayOf("*/*"))
            }
        }

        binding.sliderTolerance.addOnChangeListener(object : Slider.OnChangeListener {
            override fun onValueChange(slider: Slider, value: Float, fromUser: Boolean) {
                sharedState.updateConfig { it.copy(toleranceScale = value) }
                updateToleranceLabel(value)
            }
        })

        binding.chipSkeleton.setOnCheckedChangeListener { _, checked ->
            sharedState.updateConfig { it.copy(showSkeleton = checked) }
        }
        binding.chipLabels.setOnCheckedChangeListener { _, checked ->
            sharedState.updateConfig { it.copy(showLabels = checked) }
        }
        binding.chipWeapon.setOnCheckedChangeListener { _, checked ->
            sharedState.updateConfig { it.copy(showWeaponAxis = checked, enableWeaponAnalysis = checked) }
        }
        binding.chipMirror.setOnCheckedChangeListener { _, checked ->
            sharedState.updateConfig { it.copy(mirrorInvariant = checked) }
        }

        // Video playback controls
        binding.btnReturnCamera.setOnClickListener {
            exitVideoPlaybackMode()
        }
        binding.btnVideoPlayPause.setOnClickListener {
            val player = exoPlayer ?: return@setOnClickListener
            if (player.isPlaying) {
                player.pause()
                forceAnalyzePausedFrame = true
            } else {
                player.play()
            }
            updatePlayPauseIcon(player.isPlaying)
        }
        binding.btnVideoSpeed.setOnClickListener {
            val player = exoPlayer ?: return@setOnClickListener
            playbackSpeed = when {
                playbackSpeed >= 0.95f -> 0.5f
                else -> 1.0f
            }
            player.playbackParameters = PlaybackParameters(playbackSpeed)
            binding.btnVideoSpeed.text = String.format(Locale.US, "%.1fx", playbackSpeed)
        }
        binding.videoSeekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) {
                    binding.tvVideoTime.text = formatTimeMs(progress.toLong())
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {
                isUserSeeking = true
            }

            override fun onStopTrackingTouch(seekBar: SeekBar?) {
                isUserSeeking = false
                val targetMs = seekBar?.progress?.toLong() ?: 0L
                exoPlayer?.seekTo(targetMs)
                tracker.reset()
                evaluator.reset()
                forceAnalyzePausedFrame = true
            }
        })
    }

    private fun observeSharedState() {
        viewLifecycleOwner.lifecycleScope.launch {
            viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch {
                    sharedState.modelStatus.collect { status ->
                        binding.tvModelStatus.text = status.message
                        val colorRes = if (status.isReady) R.color.accent_cyan else R.color.accent_amber
                        binding.tvModelStatus.setTextColor(ContextCompat.getColor(requireContext(), colorRes))
                    }
                }
                launch {
                    sharedState.activeTemplate.collect { template ->
                        evaluator.setTemplate(template)
                        updateTemplateButtonLabel(template)
                    }
                }
                launch {
                    sharedState.config.collect { cfg ->
                        if (binding.sliderTolerance.value != cfg.toleranceScale) {
                            binding.sliderTolerance.value = cfg.toleranceScale.coerceIn(0.5f, 1.8f)
                        }
                        updateToleranceLabel(cfg.toleranceScale)
                        if (binding.chipSkeleton.isChecked != cfg.showSkeleton) binding.chipSkeleton.isChecked = cfg.showSkeleton
                        if (binding.chipLabels.isChecked != cfg.showLabels) binding.chipLabels.isChecked = cfg.showLabels
                        if (binding.chipWeapon.isChecked != cfg.showWeaponAxis) binding.chipWeapon.isChecked = cfg.showWeaponAxis
                        if (binding.chipMirror.isChecked != cfg.mirrorInvariant) binding.chipMirror.isChecked = cfg.mirrorInvariant
                    }
                }
            }
        }
    }

    private fun updateTemplateButtonLabel(template: ActionTemplate?) {
        binding.btnSelectTemplate.text = if (template == null) {
            "模板：仅姿态识别（未选模板）"
        } else {
            val tag = when (template.weaponMode) {
                WeaponMode.NONE -> "徒手"
                WeaponMode.ONE_HAND -> "单械"
                WeaponMode.TWO_HAND -> "长械"
            }
            "模板：${template.name} [$tag]"
        }
    }

    private fun updateToleranceLabel(scale: Float) {
        val desc = when {
            scale <= 0.75f -> "严格"
            scale <= 1.25f -> "标准"
            else -> "宽松"
        }
        binding.tvToleranceValue.text = String.format(Locale.US, "%.2fx %s", scale, desc)
    }

    private fun showTemplatePickerDialog() {
        val templates = sharedState.templates.value
        if (templates.isEmpty()) {
            Toast.makeText(requireContext(), "暂无模板，请先录制或导入动作模板", Toast.LENGTH_SHORT).show()
            return
        }
        val names = templates.map { "${it.name} (${it.weaponMode.zhLabel.substringBefore('(')})" }.toTypedArray()
        val activeId = sharedState.activeTemplate.value?.id
        val checkedIdx = templates.indexOfFirst { it.id == activeId }.coerceAtLeast(0)

        MaterialAlertDialogBuilder(requireContext())
            .setTitle(R.string.select_template)
            .setSingleChoiceItems(names, checkedIdx) { dialog, which ->
                sharedState.selectActiveTemplate(templates[which])
                tracker.reset()
                evaluator.reset()
                dialog.dismiss()
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun ensureCameraOrRequest() {
        if (isVideoMode) return
        val granted = ContextCompat.checkSelfPermission(
            requireContext(),
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) {
            binding.permissionContainer.visibility = View.GONE
            startCamera()
        } else {
            binding.permissionContainer.visibility = View.VISIBLE
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val ctx = context ?: return
        val future = ProcessCameraProvider.getInstance(ctx)
        future.addListener({
            if (!isAdded || _binding == null || isVideoMode) return@addListener
            try {
                val provider = future.get()
                cameraProvider = provider
                provider.unbindAll()

                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = binding.previewView.surfaceProvider
                }

                val resolutionSelector = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(960, 540),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                        )
                    )
                    .build()

                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(resolutionSelector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                    if (isVideoMode || !isProcessingFrame.compareAndSet(false, true)) {
                        imageProxy.close()
                        return@setAnalyzer
                    }
                    var rawBitmap: Bitmap? = null
                    var uprightBitmap: Bitmap? = null
                    try {
                        val rotation = imageProxy.imageInfo.rotationDegrees
                        rawBitmap = imageProxy.toBitmap()
                        imageProxy.close()

                        uprightBitmap = ImageUtils.rotateBitmapIfNeeded(rawBitmap, rotation)
                        if (uprightBitmap !== rawBitmap) {
                            rawBitmap.recycle()
                            rawBitmap = null
                        }
                        runInferenceAndRender(
                            bitmap = uprightBitmap,
                            mirrorX = (lensFacing == CameraSelector.LENS_FACING_FRONT)
                        )
                    } catch (t: Throwable) {
                        Log.e(TAG, "Camera frame analysis error", t)
                        runCatching { imageProxy.close() }
                    } finally {
                        uprightBitmap?.recycle()
                        rawBitmap?.recycle()
                        isProcessingFrame.set(false)
                    }
                }

                val selector = CameraSelector.Builder()
                    .requireLensFacing(lensFacing)
                    .build()

                provider.bindToLifecycle(viewLifecycleOwner, selector, preview, analysis)
            } catch (t: Throwable) {
                Log.e(TAG, "Failed to bind CameraX use cases", t)
                Toast.makeText(ctx, "相机启动失败：${t.message}", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(ctx))
    }

    private fun enterVideoPlaybackMode(uri: Uri) {
        isVideoMode = true
        cameraProvider?.unbindAll()
        binding.permissionContainer.visibility = View.GONE
        binding.previewView.visibility = View.GONE
        binding.playerView.visibility = View.VISIBLE
        binding.videoControlBar.visibility = View.VISIBLE
        binding.overlayView.clear()

        tracker.reset()
        evaluator.reset()

        releaseVideoPlayer()
        val player = ExoPlayer.Builder(requireContext()).build().apply {
            setMediaItem(MediaItem.fromUri(uri))
            repeatMode = Player.REPEAT_MODE_ONE
            playbackParameters = PlaybackParameters(playbackSpeed)
            addListener(object : Player.Listener {
                override fun onIsPlayingChanged(isPlaying: Boolean) {
                    if (_binding != null) updatePlayPauseIcon(isPlaying)
                }
            })
            prepare()
            play()
        }
        exoPlayer = player
        binding.playerView.player = player
        updatePlayPauseIcon(true)

        startVideoInferenceLoop()
    }

    private fun exitVideoPlaybackMode() {
        isVideoMode = false
        videoInferenceJob?.cancel()
        videoInferenceJob = null
        releaseVideoPlayer()

        binding.playerView.visibility = View.GONE
        binding.videoControlBar.visibility = View.GONE
        binding.previewView.visibility = View.VISIBLE
        binding.overlayView.clear()

        tracker.reset()
        evaluator.reset()
        ensureCameraOrRequest()
    }

    private fun startVideoInferenceLoop() {
        videoInferenceJob?.cancel()
        videoInferenceJob = viewLifecycleOwner.lifecycleScope.launch(Dispatchers.Main) {
            while (isActive && isVideoMode) {
                val player = exoPlayer
                val b = _binding
                if (player == null || b == null) break

                val durationMs = player.duration.coerceAtLeast(0L)
                val positionMs = player.currentPosition.coerceAtLeast(0L)
                if (durationMs > 0L && !isUserSeeking) {
                    b.videoSeekBar.max = durationMs.toInt()
                    b.videoSeekBar.progress = positionMs.toInt()
                    b.tvVideoTime.text = "${formatTimeMs(positionMs)} / ${formatTimeMs(durationMs)}"
                }

                val shouldGrab = player.isPlaying || forceAnalyzePausedFrame
                if (shouldGrab) {
                    val tv = b.playerView.videoSurfaceView as? TextureView
                    val videoSize = player.videoSize
                    if (tv != null && tv.isAvailable && tv.width > 0 && tv.height > 0) {
                        val srcW = if (videoSize.width > 0) videoSize.width else tv.width
                        val srcH = if (videoSize.height > 0) videoSize.height else tv.height
                        val scale = min(1f, 640f / max(srcW, srcH))
                        val grabW = max(16, (srcW * scale).toInt())
                        val grabH = max(16, (srcH * scale).toInt())

                        val frameBitmap = tv.getBitmap(grabW, grabH)
                        if (frameBitmap != null) {
                            forceAnalyzePausedFrame = false
                            try {
                                withContext(Dispatchers.Default) {
                                    runInferenceAndRender(frameBitmap, mirrorX = false)
                                }
                            } finally {
                                frameBitmap.recycle()
                            }
                        }
                    }
                }
                delay(45L)
            }
        }
    }

    private fun runInferenceAndRender(bitmap: Bitmap, mirrorX: Boolean) {
        val detector = sharedState.detector
        val cfg = sharedState.config.value
        val template = sharedState.activeTemplate.value
        val nowMs = SystemClock.elapsedRealtime()

        if (!detector.status.isReady) {
            activity?.runOnUiThread {
                _binding?.tvStatsBadge?.text = "未加载离线模型 · 请点击「导入模型」"
            }
            return
        }

        val t0 = SystemClock.elapsedRealtime()
        val detections = detector.detect(
            bitmap = bitmap,
            confThreshold = cfg.minPersonConfidence,
            nmsIouThreshold = 0.45f,
            weaponMode = template?.weaponMode ?: WeaponMode.NONE,
            enableWeapon = cfg.enableWeaponAnalysis,
            minKeypointConfidence = cfg.minKeypointConfidence
        )
        val tracked = tracker.update(detections, nowMs)
        val evaluations = evaluator.evaluateFrame(tracked, cfg, nowMs)
        val inferMs = SystemClock.elapsedRealtime() - t0

        val dt = if (lastFrameFinishedMs > 0L) max(1L, nowMs - lastFrameFinishedMs) else max(1L, inferMs)
        lastFrameFinishedMs = nowMs
        val instFps = (1000f / dt).coerceIn(0.5f, 60f)
        smoothedFps = if (smoothedFps <= 0.1f) instFps else 0.25f * instFps + 0.75f * smoothedFps

        val renderState = OverlayRenderState(
            sourceWidth = bitmap.width,
            sourceHeight = bitmap.height,
            mirrorX = mirrorX,
            evaluations = evaluations,
            inferenceTimeMs = inferMs,
            fps = smoothedFps,
            activeTemplateName = template?.name
        )

        val alertCount = evaluations.count { !it.isStandard }
        activity?.runOnUiThread {
            val b = _binding ?: return@runOnUiThread
            b.overlayView.update(renderState, cfg)
            val modeTag = if (isVideoMode) "视频" else "实时"
            b.tvStatsBadge.text = String.format(
                Locale.US,
                "%s · %.1f FPS · %dms · %d人 (%d预警)",
                modeTag,
                smoothedFps,
                inferMs,
                evaluations.size,
                alertCount
            )
        }
    }

    private fun updatePlayPauseIcon(isPlaying: Boolean) {
        binding.btnVideoPlayPause.setImageResource(
            if (isPlaying) R.drawable.ic_pause else R.drawable.ic_play
        )
    }

    private fun formatTimeMs(ms: Long): String {
        val totalSec = (ms / 1000L).coerceAtLeast(0L)
        val mins = totalSec / 60L
        val secs = totalSec % 60L
        return String.format(Locale.US, "%02d:%02d", mins, secs)
    }

    private fun releaseVideoPlayer() {
        exoPlayer?.release()
        exoPlayer = null
        _binding?.playerView?.player = null
    }

    override fun onDestroyView() {
        super.onDestroyView()
        videoInferenceJob?.cancel()
        releaseVideoPlayer()
        cameraProvider?.unbindAll()
        if (::analysisExecutor.isInitialized) {
            analysisExecutor.shutdownNow()
        }
        _binding = null
    }
}
