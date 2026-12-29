package com.wushupose.coach.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.lifecycleScope
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.slider.RangeSlider
import com.wushupose.coach.MainActivity
import com.wushupose.coach.R
import com.wushupose.coach.databinding.FragmentRecordTemplateBinding
import com.wushupose.coach.model.WeaponMode
import com.wushupose.coach.template.VideoTemplateBuilder
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.File
import java.util.Locale
import kotlin.math.max

/**
 * Mode 2: Standard Action Template Creation.
 * Allows recording a standard demonstration video via CameraX VideoCapture or importing an
 * existing video from storage, interactively trimming start/end time, choosing weapon mode,
 * and extracting a reusable local JSON action template offline.
 */
class RecordTemplateFragment : Fragment() {

    companion object {
        private const val TAG = "RecordTemplateFragment"
    }

    private var _binding: FragmentRecordTemplateBinding? = null
    private val binding get() = _binding!!
    private val sharedState: SharedAppState by activityViewModels()

    private var cameraProvider: ProcessCameraProvider? = null
    private var videoCapture: VideoCapture<Recorder>? = null
    private var activeRecording: Recording? = null
    private var lensFacing: Int = CameraSelector.LENS_FACING_BACK

    private var selectedVideoUri: Uri? = null
    private var selectedSourceType: String = "CAMERA"
    private var videoDurationMs: Long = 0L
    private var trimStartMs: Long = 0L
    private var trimEndMs: Long = 0L
    private var thumbJob: Job? = null
    private var extractionJob: Job? = null

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            val b = _binding ?: return@registerForActivityResult
            if (granted) {
                b.recordPermissionContainer.visibility = View.GONE
                startRecordCamera()
            } else {
                b.recordPermissionContainer.visibility = View.VISIBLE
            }
        }

    private val pickDemoVideoLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) {
                openEditorForVideo(uri, sourceType = "VIDEO")
            }
        }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentRecordTemplateBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        setupUi()
        ensureCameraPermission()
    }

    private fun setupUi() {
        binding.btnGrantRecordCamera.setOnClickListener {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        binding.btnRecordFlipCamera.setOnClickListener {
            if (activeRecording != null) return@setOnClickListener
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                CameraSelector.LENS_FACING_FRONT
            } else {
                CameraSelector.LENS_FACING_BACK
            }
            startRecordCamera()
        }

        binding.btnRecordToggle.setOnClickListener {
            if (activeRecording != null) {
                activeRecording?.stop()
                activeRecording = null
            } else {
                startVideoRecording()
            }
        }

        binding.btnPickDemoVideo.setOnClickListener {
            if (activeRecording != null) {
                Toast.makeText(requireContext(), "请先停止当前录制", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            pickDemoVideoLauncher.launch(arrayOf("video/*"))
        }

        binding.rangeSliderTrim.addOnChangeListener(object : RangeSlider.OnChangeListener {
            override fun onValueChange(slider: RangeSlider, value: Float, fromUser: Boolean) {
                val values = slider.values
                if (values.size >= 2) {
                    trimStartMs = (values[0] * 1000f).toLong().coerceIn(0L, videoDurationMs)
                    trimEndMs = (values[1] * 1000f).toLong().coerceIn(trimStartMs + 300L, max(300L, videoDurationMs))
                    updateTrimLabel()
                    if (fromUser) {
                        val activeThumb = slider.activeThumbIndex
                        val previewMs = if (activeThumb == 1) trimEndMs else trimStartMs
                        refreshPreviewThumb(previewMs)
                    }
                }
            }
        })

        binding.btnRerecord.setOnClickListener {
            extractionJob?.cancel()
            showCapturePhase()
        }

        binding.btnExtractSave.setOnClickListener {
            startOfflineExtraction()
        }
    }

    private fun ensureCameraPermission() {
        val granted = ContextCompat.checkSelfPermission(
            requireContext(),
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) {
            binding.recordPermissionContainer.visibility = View.GONE
            startRecordCamera()
        } else {
            binding.recordPermissionContainer.visibility = View.VISIBLE
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startRecordCamera() {
        val ctx = context ?: return
        val previewView = _binding?.recordPreviewView ?: return
        previewView.post {
            if (!isAdded || view == null || _binding == null) return@post
            val future = ProcessCameraProvider.getInstance(ctx)
            future.addListener({
                if (!isAdded || view == null || _binding == null) return@addListener
                try {
                    val provider = future.get()
                    cameraProvider = provider
                    provider.unbindAll()

                    val preferredSelector = CameraSelector.Builder()
                        .requireLensFacing(lensFacing)
                        .build()
                    val fallbackSelector = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                        CameraSelector.DEFAULT_FRONT_CAMERA
                    } else {
                        CameraSelector.DEFAULT_BACK_CAMERA
                    }
                    val selector = when {
                        runCatching { provider.hasCamera(preferredSelector) }.getOrDefault(false) -> preferredSelector
                        runCatching { provider.hasCamera(fallbackSelector) }.getOrDefault(false) -> fallbackSelector
                        else -> {
                            Toast.makeText(ctx, "未检测到可用摄像头，请点击下方从相册导入示范视频", Toast.LENGTH_LONG).show()
                            return@addListener
                        }
                    }

                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = binding.recordPreviewView.surfaceProvider
                    }
                    val qualitySelector = QualitySelector.fromOrderedList(
                        listOf(Quality.HD, Quality.SD, Quality.LOWEST),
                        FallbackStrategy.lowerQualityOrHigherThan(Quality.SD)
                    )
                    val recorder = Recorder.Builder()
                        .setQualitySelector(qualitySelector)
                        .build()
                    val capture = VideoCapture.withOutput(recorder)
                    videoCapture = capture

                    provider.bindToLifecycle(viewLifecycleOwner, selector, preview, capture)
                } catch (t: Throwable) {
                    Log.e(TAG, "Failed starting CameraX VideoCapture", t)
                    context?.let {
                        Toast.makeText(it, "录像相机初始化失败：${t.message}", Toast.LENGTH_SHORT).show()
                    }
                }
            }, ContextCompat.getMainExecutor(ctx))
        }
    }

    private fun startVideoRecording() {
        val capture = videoCapture ?: run {
            Toast.makeText(requireContext(), "相机尚未就绪", Toast.LENGTH_SHORT).show()
            return
        }
        val recDir = File(requireContext().filesDir, "recordings").apply { mkdirs() }
        val outFile = File(recDir, "demo_${System.currentTimeMillis()}.mp4")
        val outputOptions = FileOutputOptions.Builder(outFile).build()

        binding.btnRecordToggle.text = getString(R.string.record_stop)
        binding.tvRecordTimer.visibility = View.VISIBLE
        binding.tvRecordTimer.text = "REC 00:00"

        activeRecording = capture.output
            .prepareRecording(requireContext(), outputOptions)
            .start(ContextCompat.getMainExecutor(requireContext())) { event ->
                when (event) {
                    is VideoRecordEvent.Status -> {
                        val sec = event.recordingStats.recordedDurationNanos / 1_000_000_000L
                        if (_binding != null) {
                            binding.tvRecordTimer.text = String.format(
                                Locale.US,
                                "REC %02d:%02d",
                                sec / 60L,
                                sec % 60L
                            )
                        }
                    }

                    is VideoRecordEvent.Finalize -> {
                        activeRecording = null
                        if (!isAdded || _binding == null) return@start
                        binding.btnRecordToggle.text = getString(R.string.record_start)
                        binding.tvRecordTimer.visibility = View.GONE
                        if (event.hasError()) {
                            context?.let {
                                Toast.makeText(
                                    it,
                                    "录制失败 (错误码 ${event.error})",
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        } else {
                            openEditorForVideo(Uri.fromFile(outFile), sourceType = "CAMERA")
                        }
                    }
                }
            }
    }

    private fun openEditorForVideo(uri: Uri, sourceType: String) {
        selectedVideoUri = uri
        selectedSourceType = sourceType
        cameraProvider?.unbindAll()

        binding.captureContainer.visibility = View.GONE
        binding.editorContainer.visibility = View.VISIBLE
        binding.progressContainer.visibility = View.GONE
        binding.btnExtractSave.isEnabled = false
        binding.tvVideoInfo.text = "正在读取视频信息..."

        val builder = VideoTemplateBuilder(requireContext(), sharedState.detector)
        viewLifecycleOwner.lifecycleScope.launch {
            val metaResult = builder.inspectVideo(uri)
            if (!isAdded || _binding == null) return@launch

            metaResult.onSuccess { meta ->
                videoDurationMs = max(1000L, meta.durationMs)
                trimStartMs = 0L
                trimEndMs = videoDurationMs
                val maxSec = max(1.0f, videoDurationMs / 1000f)

                binding.tvVideoInfo.text = String.format(
                    Locale.US,
                    "视频信息：%dx%d · 总时长 %.1fs",
                    meta.width,
                    meta.height,
                    videoDurationMs / 1000f
                )
                if (meta.thumbnail != null) {
                    binding.ivTrimPreview.setImageBitmap(meta.thumbnail)
                }

                // stepSize = 0f guarantees RangeSlider never throws divisibility exception on arbitrary durations
                binding.rangeSliderTrim.stepSize = 0f
                binding.rangeSliderTrim.valueFrom = 0f
                binding.rangeSliderTrim.valueTo = maxSec
                binding.rangeSliderTrim.setValues(0f, maxSec)
                updateTrimLabel()

                if (binding.etTemplateName.text.isNullOrBlank()) {
                    binding.etTemplateName.setText("自定义武术动作")
                }
                binding.btnExtractSave.isEnabled = true
            }.onFailure { err ->
                Toast.makeText(
                    requireContext(),
                    "视频读取失败：${err.message}",
                    Toast.LENGTH_LONG
                ).show()
                showCapturePhase()
            }
        }
    }

    private fun refreshPreviewThumb(timeMs: Long) {
        val uri = selectedVideoUri ?: return
        thumbJob?.cancel()
        thumbJob = viewLifecycleOwner.lifecycleScope.launch {
            val builder = VideoTemplateBuilder(requireContext(), sharedState.detector)
            val bmp = builder.extractThumbnailAt(uri, timeMs)
            if (bmp != null && _binding != null) {
                binding.ivTrimPreview.setImageBitmap(bmp)
            }
        }
    }

    private fun updateTrimLabel() {
        val startSec = trimStartMs / 1000f
        val endSec = trimEndMs / 1000f
        val clipSec = max(0.3f, endSec - startSec)
        binding.tvTrimRange.text = String.format(
            Locale.US,
            "裁剪起止区间：%.1fs — %.1fs（共 %.1fs）",
            startSec,
            endSec,
            clipSec
        )
    }

    private fun startOfflineExtraction() {
        val uri = selectedVideoUri ?: return
        val name = binding.etTemplateName.text?.toString()?.trim().orEmpty()
        if (name.isEmpty()) {
            binding.etTemplateName.error = "请填写动作模板名称"
            return
        }
        val desc = binding.etTemplateDesc.text?.toString()?.trim().orEmpty()

        val weaponMode = when (binding.radioGroupWeapon.checkedRadioButtonId) {
            R.id.rbWeaponOneHand -> WeaponMode.ONE_HAND
            R.id.rbWeaponTwoHand -> WeaponMode.TWO_HAND
            else -> WeaponMode.NONE
        }
        val fps = when (binding.radioGroupFps.checkedRadioButtonId) {
            R.id.rbFps6 -> 6f
            R.id.rbFps12 -> 12f
            else -> 8f
        }

        binding.progressContainer.visibility = View.VISIBLE
        binding.progressExtraction.progress = 0
        binding.tvExtractionStatus.text = "正在离线逐帧解析人体 17 关键点..."
        binding.btnExtractSave.isEnabled = false
        binding.btnRerecord.isEnabled = false

        val builder = VideoTemplateBuilder(requireContext(), sharedState.detector)
        extractionJob?.cancel()
        extractionJob = viewLifecycleOwner.lifecycleScope.launch {
            val result = builder.buildTemplateFromVideo(
                uri = uri,
                name = name,
                description = desc,
                weaponMode = weaponMode,
                sourceType = selectedSourceType,
                startMs = trimStartMs,
                endMs = trimEndMs,
                desiredFps = fps
            ) { progress ->
                activity?.runOnUiThread {
                    val b = _binding ?: return@runOnUiThread
                    val pct = if (progress.totalFrames > 0) {
                        (progress.currentFrame * 100 / progress.totalFrames).coerceIn(0, 100)
                    } else 0
                    b.progressExtraction.progress = pct
                    b.tvExtractionStatus.text =
                        "已解析 ${progress.currentFrame}/${progress.totalFrames} 帧 · 有效关键点 ${progress.validPoseFrames} 帧"
                }
            }

            if (!isAdded || _binding == null) return@launch
            binding.btnExtractSave.isEnabled = true
            binding.btnRerecord.isEnabled = true

            result.onSuccess { template ->
                sharedState.templateRepository.saveTemplate(template)
                sharedState.refreshTemplates(selectTemplateId = template.id)
                binding.tvExtractionStatus.text =
                    "模板已保存：${template.name}（${template.frames.size} 帧 JSON）"

                MaterialAlertDialogBuilder(requireContext())
                    .setTitle("标准动作模板已保存")
                    .setMessage(
                        "模板「${template.name}」已离线保存为本地 JSON（共提取 ${template.frames.size} 帧关键点与关节角度），并已设为当前检测模板。"
                    )
                    .setPositiveButton("立即去实时检测") { _, _ ->
                        (activity as? MainActivity)?.navigateToLiveDetect()
                    }
                    .setNegativeButton("继续录制其他动作") { _, _ ->
                        showCapturePhase()
                    }
                    .show()
            }.onFailure { err ->
                binding.tvExtractionStatus.text = "提取失败：${err.message}"
                Toast.makeText(requireContext(), err.message ?: "提取失败", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun showCapturePhase() {
        selectedVideoUri = null
        binding.editorContainer.visibility = View.GONE
        binding.captureContainer.visibility = View.VISIBLE
        binding.progressContainer.visibility = View.GONE
        ensureCameraPermission()
    }

    override fun onDestroyView() {
        super.onDestroyView()
        extractionJob?.cancel()
        thumbJob?.cancel()
        activeRecording?.stop()
        activeRecording = null
        cameraProvider?.unbindAll()
        _binding = null
    }
}
