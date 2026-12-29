package com.wushupose.coach.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.wushupose.coach.MainActivity
import com.wushupose.coach.crash.CrashHandler
import com.wushupose.coach.databinding.ActivityCrashReportBinding

/**
 * Isolated crash diagnostics screen (runs in :crash process) so any device crash can be inspected,
 * copied with one tap, and recovered in Safe Mode without requiring a PC or ADB.
 */
class CrashReportActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_REPORT = "extra_crash_report"
    }

    private lateinit var binding: ActivityCrashReportBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityCrashReportBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val report = intent.getStringExtra(EXTRA_REPORT)
            ?: CrashHandler.readLastCrashReport(this)
            ?: "未捕获到详细堆栈信息。\n\n${CrashHandler.buildDeviceSummary(this)}"

        binding.tvCrashLog.text = report

        binding.btnCopyCrashLog.setOnClickListener {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            cm?.setPrimaryClip(ClipData.newPlainText("wushu_crash_log", report))
            Toast.makeText(this, "已复制错误日志，可直接粘贴发送给开发者定位", Toast.LENGTH_LONG).show()
        }

        binding.btnRestartSafe.setOnClickListener {
            CrashHandler.setSafeModeEnabled(this, true)
            restartMainApp()
        }

        binding.btnRestartNormal.setOnClickListener {
            CrashHandler.setSafeModeEnabled(this, false)
            restartMainApp()
        }
    }

    private fun restartMainApp() {
        val intent = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK)
        }
        startActivity(intent)
        finish()
    }
}
