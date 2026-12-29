package com.wushupose.coach.crash

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Process
import android.util.Log
import com.wushupose.coach.BuildConfig
import com.wushupose.coach.ui.CrashReportActivity
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.system.exitProcess

/**
 * Global uncaught exception interceptor + Native C++ (SIGSEGV/SIGILL) breadcrumb sentinel.
 * - Captures full Java/Kotlin crash logs + device specs and opens CrashReportActivity so users
 *   on any Android phone can copy the exact error stack trace without needing ADB.
 * - Detects native crashes inside ONNX Runtime via a sentinel file and automatically switches
 *   the inference engine into Safe Mode on next launch to prevent crash loops.
 */
object CrashHandler {

    private const val TAG = "CrashHandler"
    private const val DIR_CRASH = "crash_logs"
    private const val FILE_LAST_CRASH = "last_crash.txt"
    private const val FILE_NATIVE_SENTINEL = ".native_infer_sentinel"
    private const val FILE_SAFE_MODE_FLAG = ".safe_mode_enabled"

    @Volatile
    private var installed = false

    fun install(appContext: Context) {
        if (installed) return
        // Do not overwrite handler inside the isolated :crash reporting process
        val processName = getCurrentProcessName(appContext)
        if (processName.endsWith(":crash")) return

        installed = true
        val ctx = appContext.applicationContext
        val previous = Thread.getDefaultUncaughtExceptionHandler()

        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            try {
                val report = buildCrashReport(ctx, thread, throwable)
                saveCrashReport(ctx, report)
                launchCrashReportScreen(ctx, report)
                Thread.sleep(350L)
            } catch (t: Throwable) {
                Log.e(TAG, "Error inside CrashHandler", t)
                previous?.uncaughtException(thread, throwable)
            } finally {
                Process.killProcess(Process.myPid())
                exitProcess(10)
            }
        }
    }

    fun buildDeviceSummary(context: Context): String {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val totalRamMb = memInfo.totalMem / (1024L * 1024L)
        val availRamMb = memInfo.availMem / (1024L * 1024L)
        return buildString {
            appendLine("App: ${BuildConfig.APPLICATION_ID} v${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})")
            appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})")
            appendLine("Android: ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})")
            appendLine("ABIs: ${Build.SUPPORTED_ABIS.joinToString(", ")}")
            appendLine("Hardware: ${Build.HARDWARE} / ${Build.BOARD}")
            appendLine("RAM: ${availRamMb}MB avail / ${totalRamMb}MB total")
            appendLine("SafeMode: ${isSafeModeEnabled(context)}")
        }
    }

    fun buildCrashReport(context: Context, thread: Thread, throwable: Throwable): String {
        val sw = StringWriter()
        throwable.printStackTrace(PrintWriter(sw))
        val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
        return buildString {
            appendLine("=== Wushu Pose Coach Crash Report ===")
            appendLine("Time: $time")
            appendLine("Thread: ${thread.name}")
            append(buildDeviceSummary(context))
            appendLine("--- StackTrace ---")
            append(sw.toString())
        }
    }

    fun saveCrashReport(context: Context, report: String) {
        runCatching {
            val dir = File(context.filesDir, DIR_CRASH).apply { mkdirs() }
            File(dir, FILE_LAST_CRASH).writeText(report)
        }
    }

    fun readLastCrashReport(context: Context): String? {
        return runCatching {
            val f = File(File(context.filesDir, DIR_CRASH), FILE_LAST_CRASH)
            if (f.exists()) f.readText() else null
        }.getOrNull()
    }

    fun clearLastCrashReport(context: Context) {
        runCatching {
            File(File(context.filesDir, DIR_CRASH), FILE_LAST_CRASH).delete()
        }
    }

    // --- Native C++ Crash Sentinel (detects SIGSEGV/SIGILL inside JNI/ONNX Runtime) ---

    /**
     * Checks whether the previous process died natively inside an ONNX Runtime JNI call.
     * If so, enables Safe Mode automatically and records a diagnostic report.
     */
    fun checkAndRecoverFromPreviousNativeCrash(context: Context): Boolean {
        val sentinel = File(context.filesDir, FILE_NATIVE_SENTINEL)
        if (!sentinel.exists()) return false

        val stage = runCatching { sentinel.readText() }.getOrDefault("UNKNOWN_NATIVE_STAGE")
        runCatching { sentinel.delete() }
        setSafeModeEnabled(context, true)

        val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
        val report = buildString {
            appendLine("=== Native Crash Auto-Recovery Notice ===")
            appendLine("Time: $time")
            appendLine("Detected unexpected native termination during: $stage")
            appendLine("Action: Automatically enabled Safe Inference Mode (1-thread, NO_OPT).")
            append(buildDeviceSummary(context))
        }
        saveCrashReport(context, report)
        return true
    }

    fun markNativeOperationStart(context: Context, stage: String) {
        runCatching {
            File(context.filesDir, FILE_NATIVE_SENTINEL).writeText(stage)
        }
    }

    fun markNativeOperationEnd(context: Context) {
        runCatching {
            val f = File(context.filesDir, FILE_NATIVE_SENTINEL)
            if (f.exists()) f.delete()
        }
    }

    fun isSafeModeEnabled(context: Context): Boolean =
        File(context.filesDir, FILE_SAFE_MODE_FLAG).exists()

    fun setSafeModeEnabled(context: Context, enabled: Boolean) {
        runCatching {
            val f = File(context.filesDir, FILE_SAFE_MODE_FLAG)
            if (enabled) f.writeText("1") else f.delete()
        }
    }

    private fun launchCrashReportScreen(context: Context, report: String) {
        val intent = Intent(context, CrashReportActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK)
            putExtra(CrashReportActivity.EXTRA_REPORT, report)
        }
        context.startActivity(intent)
    }

    private fun getCurrentProcessName(context: Context): String {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                android.app.Application.getProcessName() ?: ""
            } else {
                val pid = Process.myPid()
                val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                am?.runningAppProcesses?.firstOrNull { it.pid == pid }?.processName ?: ""
            }
        } catch (_: Throwable) {
            ""
        }
    }
}
