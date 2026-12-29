package com.wushupose.coach.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.wushupose.coach.crash.CrashHandler
import com.wushupose.coach.model.ModelStatus
import com.wushupose.coach.model.PersonDetection
import com.wushupose.coach.model.WeaponMode
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * Offline multi-person pose detector backed by ONNX Runtime Android (YOLO11n-pose / YOLOv8n-pose).
 * - Automatically reads input resolution [1, 3, H, W] from the ONNX graph.
 * - Uses direct ByteBuffer & reusable input/output scratch buffers to prevent OOM on low-RAM phones.
 * - Integrates NativeCrashSentinel: if a device suffers a native JNI crash, automatically drops into
 *   Safe Mode (1-thread, NO_OPT) on next launch instead of crash-looping.
 */
class YoloPoseDetector(private val context: Context) {

    companion object {
        private const val TAG = "YoloPoseDetector"
        private const val ASSETS_MODEL_DIR = "models"
        private const val CUSTOM_MODEL_FILENAME = "custom_imported_pose.onnx"
        private val PREFERRED_ASSET_NAMES = listOf(
            "yolo11n-pose.onnx",
            "yolov8n-pose.onnx",
            "pose.onnx"
        )
    }

    private val lock = Any()
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var inputName: String = "images"
    private var inputWidth: Int = 480
    private var inputHeight: Int = 480
    private var firstRunVerified: Boolean = false

    // Pre-allocated preprocessing & output buffers to eliminate per-frame GC / OOM spikes
    private var letterboxBitmap: Bitmap? = null
    private var pixelScratch: IntArray = IntArray(0)
    private var floatScratch: FloatArray = FloatArray(0)
    private var directInputBuffer: FloatBuffer? = null
    private var outputScratch: FloatArray = FloatArray(0)

    @Volatile
    var status: ModelStatus = ModelStatus(
        isReady = false,
        modelName = "未加载",
        inputSize = 480,
        providerName = "-",
        message = "正在初始化推理引擎..."
    )
        private set

    fun initialize(useNnapi: Boolean = false): ModelStatus {
        synchronized(lock) {
            releaseSessionLocked()
            firstRunVerified = false

            val recoveredFromNative = CrashHandler.checkAndRecoverFromPreviousNativeCrash(context)
            val safeMode = CrashHandler.isSafeModeEnabled(context)

            val modelFile = resolveModelFile()
            if (modelFile == null || !modelFile.exists() || modelFile.length() < 1024L) {
                status = ModelStatus(
                    isReady = false,
                    modelName = "未找到模型",
                    inputSize = 480,
                    providerName = "无",
                    message = "未检测到离线模型文件(.onnx)，请点击「导入模型」或在 GitHub Actions 开启模型打包。"
                )
                return status
            }

            return try {
                CrashHandler.markNativeOperationStart(context, "ORT_SESSION_INIT(safeMode=$safeMode)")

                val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
                val threads = if (safeMode) {
                    1
                } else {
                    max(2, min(4, Runtime.getRuntime().availableProcessors() / 2))
                }

                val sessionOptions = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threads)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(
                        if (safeMode) OrtSession.SessionOptions.OptLevel.NO_OPT
                        else OrtSession.SessionOptions.OptLevel.BASIC_OPT
                    )
                }

                var providerLabel = if (safeMode) "安全模式(1T)" else "CPU (${threads}T)"
                if (useNnapi && !safeMode) {
                    try {
                        sessionOptions.addNnapi()
                        providerLabel = "NNAPI + CPU"
                    } catch (t: Throwable) {
                        Log.w(TAG, "NNAPI unavailable, falling back to CPU", t)
                    }
                }

                val session = env.createSession(modelFile.absolutePath, sessionOptions)
                sessionOptions.close()
                CrashHandler.markNativeOperationEnd(context)

                val firstInputName = session.inputNames.firstOrNull() ?: "images"
                val tensorInfo = session.inputInfo[firstInputName]?.info as? TensorInfo
                val shape = tensorInfo?.shape
                val h = if (shape != null && shape.size >= 4 && shape[2] > 0L) shape[2].toInt() else 480
                val w = if (shape != null && shape.size >= 4 && shape[3] > 0L) shape[3].toInt() else 480

                ortSession = session
                inputName = firstInputName
                inputHeight = h
                inputWidth = w
                allocateBuffersLocked(w, h)

                val prefix = if (recoveredFromNative) "已启用安全模式 · " else ""
                status = ModelStatus(
                    isReady = true,
                    modelName = modelFile.name,
                    inputSize = w,
                    providerName = providerLabel,
                    message = "${prefix}离线模型就绪：${modelFile.name} (${w}x${h} · $providerLabel)"
                )
                status
            } catch (t: Throwable) {
                CrashHandler.markNativeOperationEnd(context)
                Log.e(TAG, "Failed to load ONNX pose model", t)
                releaseSessionLocked()
                status = ModelStatus(
                    isReady = false,
                    modelName = modelFile.name,
                    inputSize = 480,
                    providerName = "错误",
                    message = "模型加载失败（点击查看诊断）：${t.message ?: "请检查设备 ABI 或重新导入模型"}"
                )
                status
            }
        }
    }

    /**
     * Imports a user-selected `.onnx` model from Android storage and reloads the session immediately.
     */
    fun importModelFromUri(uri: Uri, useNnapi: Boolean = false): ModelStatus {
        synchronized(lock) {
            return try {
                val modelsDir = File(context.filesDir, ASSETS_MODEL_DIR).apply { mkdirs() }
                val targetFile = File(modelsDir, CUSTOM_MODEL_FILENAME)
                context.contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(targetFile).use { output ->
                        input.copyTo(output)
                    }
                } ?: return ModelStatus(
                    isReady = false,
                    modelName = "导入失败",
                    inputSize = 480,
                    providerName = "-",
                    message = "无法读取所选模型文件"
                )
                initialize(useNnapi)
            } catch (t: Throwable) {
                Log.e(TAG, "Failed to import ONNX model", t)
                ModelStatus(
                    isReady = false,
                    modelName = "导入失败",
                    inputSize = 480,
                    providerName = "-",
                    message = "导入模型失败：${t.message}"
                )
            }
        }
    }

    fun detect(
        bitmap: Bitmap,
        confThreshold: Float = 0.35f,
        nmsIouThreshold: Float = 0.45f,
        weaponMode: WeaponMode = WeaponMode.NONE,
        enableWeapon: Boolean = true,
        minKeypointConfidence: Float = 0.35f
    ): List<PersonDetection> {
        synchronized(lock) {
            val env = ortEnv ?: return emptyList()
            val session = ortSession ?: return emptyList()
            val lbBitmap = letterboxBitmap ?: return emptyList()
            val inputBuf = directInputBuffer ?: return emptyList()
            if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return emptyList()

            val letterboxInfo = ImageUtils.bitmapToLetterboxNchw(
                src = bitmap,
                inputWidth = inputWidth,
                inputHeight = inputHeight,
                letterboxBitmap = lbBitmap,
                pixelScratch = pixelScratch,
                outFloatArray = floatScratch
            )

            inputBuf.clear()
            inputBuf.put(floatScratch)
            inputBuf.rewind()

            val inputShape = longArrayOf(1L, 3L, inputHeight.toLong(), inputWidth.toLong())
            if (!firstRunVerified) {
                CrashHandler.markNativeOperationStart(context, "ORT_FIRST_RUN(${inputWidth}x${inputHeight})")
            }

            val inputTensor = OnnxTensor.createTensor(env, inputBuf, inputShape)
            val detections = try {
                val result = session.run(mapOf(inputName to inputTensor))
                try {
                    if (!firstRunVerified) {
                        firstRunVerified = true
                        CrashHandler.markNativeOperationEnd(context)
                    }
                    val outTensor = result.get(0) as? OnnxTensor ?: return emptyList()
                    val outShape = outTensor.info.shape
                    val outBuf = outTensor.floatBuffer ?: return emptyList()
                    val needed = outBuf.remaining()
                    if (outputScratch.size != needed) {
                        outputScratch = FloatArray(needed)
                    }
                    outBuf.get(outputScratch, 0, needed)
                    YoloPoseOutputParser.parse(
                        rawOutput = outputScratch,
                        shape = outShape,
                        letterbox = letterboxInfo,
                        confThreshold = confThreshold,
                        nmsIouThreshold = nmsIouThreshold
                    )
                } finally {
                    result.close()
                }
            } finally {
                inputTensor.close()
            }

            if (!enableWeapon || weaponMode == WeaponMode.NONE || detections.isEmpty()) {
                return detections
            }

            val luma = ImageUtils.bitmapToLumaFrame(bitmap, maxDim = 360)
            return detections.map { det ->
                val weapon = WeaponAxisEstimator.estimate(
                    luma = luma,
                    person = det,
                    weaponMode = weaponMode,
                    minKpConf = minKeypointConfidence
                )
                if (weapon != null) det.copy(weapon = weapon) else det
            }
        }
    }

    fun close() {
        synchronized(lock) {
            releaseSessionLocked()
            letterboxBitmap?.recycle()
            letterboxBitmap = null
            directInputBuffer = null
            ortEnv?.close()
            ortEnv = null
        }
    }

    private fun releaseSessionLocked() {
        try {
            ortSession?.close()
        } catch (_: Throwable) {
        }
        ortSession = null
    }

    private fun allocateBuffersLocked(width: Int, height: Int) {
        if (letterboxBitmap == null || letterboxBitmap?.width != width || letterboxBitmap?.height != height) {
            letterboxBitmap?.recycle()
            letterboxBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        }
        val pixels = width * height
        if (pixelScratch.size != pixels) {
            pixelScratch = IntArray(pixels)
        }
        val floats = 3 * pixels
        if (floatScratch.size != floats) {
            floatScratch = FloatArray(floats)
        }
        if (directInputBuffer == null || directInputBuffer?.capacity() != floats) {
            directInputBuffer = ByteBuffer.allocateDirect(floats * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
        }
    }

    private fun resolveModelFile(): File? {
        val modelsDir = File(context.filesDir, ASSETS_MODEL_DIR).apply { mkdirs() }

        // 1. User-imported custom ONNX takes highest priority
        val customFile = File(modelsDir, CUSTOM_MODEL_FILENAME)
        if (customFile.exists() && customFile.length() > 1024L) {
            return customFile
        }

        // 2. Check bundled assets/models/*.onnx
        val assetFiles = try {
            context.assets.list(ASSETS_MODEL_DIR)?.filter { it.endsWith(".onnx", ignoreCase = true) }.orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
        val chosenAsset = PREFERRED_ASSET_NAMES.firstOrNull { it in assetFiles }
            ?: assetFiles.firstOrNull()
            ?: return null

        val cachedFile = File(modelsDir, chosenAsset)
        val expectedAssetSize = try {
            context.assets.openFd("$ASSETS_MODEL_DIR/$chosenAsset").use { it.length }
        } catch (_: Throwable) {
            -1L
        }

        if (!cachedFile.exists() || (expectedAssetSize > 0L && cachedFile.length() != expectedAssetSize)) {
            context.assets.open("$ASSETS_MODEL_DIR/$chosenAsset").use { input ->
                FileOutputStream(cachedFile).use { output ->
                    input.copyTo(output)
                }
            }
        }
        return cachedFile
    }
}
