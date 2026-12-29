package com.wushupose.coach.ui

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.recyclerview.widget.LinearLayoutManager
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.wushupose.coach.MainActivity
import com.wushupose.coach.databinding.FragmentTemplateManagerBinding
import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.MetricType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

/**
 * Mode 3: Local JSON Action Template Manager.
 * Browse, activate, inspect biomechanical JSON, rename, export/share, import, and delete templates.
 */
class TemplateManagerFragment : Fragment() {

    private var _binding: FragmentTemplateManagerBinding? = null
    private val binding get() = _binding!!
    private val sharedState: SharedAppState by activityViewModels()
    private lateinit var adapter: TemplateAdapter

    private val importJsonLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) {
                viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
                    val res = sharedState.templateRepository.importTemplateFromUri(uri)
                    withContext(Dispatchers.Main) {
                        res.onSuccess { tpl ->
                            sharedState.refreshTemplates(selectTemplateId = tpl.id)
                            Toast.makeText(requireContext(), "已导入模板：${tpl.name}", Toast.LENGTH_SHORT).show()
                        }.onFailure { err ->
                            Toast.makeText(requireContext(), "导入失败：${err.message}", Toast.LENGTH_LONG).show()
                        }
                    }
                }
            }
        }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentTemplateManagerBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        adapter = TemplateAdapter(
            onUse = { template ->
                sharedState.selectActiveTemplate(template)
                (activity as? MainActivity)?.navigateToLiveDetect()
            },
            onInspectJson = { template ->
                showJsonInspectDialog(template)
            },
            onRename = { template ->
                showRenameDialog(template)
            },
            onExport = { template ->
                shareTemplateJson(template)
            },
            onDelete = { template ->
                confirmDelete(template)
            }
        )

        binding.rvTemplates.layoutManager = LinearLayoutManager(requireContext())
        binding.rvTemplates.adapter = adapter

        binding.btnImportJson.setOnClickListener {
            importJsonLauncher.launch(arrayOf("application/json", "text/*", "*/*"))
        }

        viewLifecycleOwner.lifecycleScope.launch {
            viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED) {
                combine(sharedState.templates, sharedState.activeTemplate) { list, active ->
                    list to active?.id
                }.collect { (list, activeId) ->
                    binding.tvTemplateCount.text = "共 ${list.size} 个离线动作模板"
                    binding.tvEmptyTemplates.visibility = if (list.isEmpty()) View.VISIBLE else View.GONE
                    adapter.submit(list, activeId)
                }
            }
        }
    }

    private fun showJsonInspectDialog(template: ActionTemplate) {
        val summary = buildString {
            appendLine("模板名称：${template.name}")
            appendLine("器械模式：${template.weaponMode.zhLabel}")
            appendLine("帧数 / 采样：${template.frames.size} 帧 (${String.format(Locale.US, "%.1f", template.sampleFps)} fps)")
            appendLine("时长：${String.format(Locale.US, "%.2fs", template.durationMs / 1000f)}")
            appendLine()
            appendLine("关键关节角度范围摘要：")
            for (metric in MetricType.entries) {
                val vals = template.frames.mapNotNull { it.metrics[metric.name] }
                if (vals.isNotEmpty()) {
                    val unit = if (metric == MetricType.STANCE_HEIGHT || metric == MetricType.STANCE_WIDTH) "" else "°"
                    appendLine(
                        String.format(
                            Locale.US,
                            " • %s：%.1f%s ~ %.1f%s",
                            metric.zhName,
                            vals.min(),
                            unit,
                            vals.max(),
                            unit
                        )
                    )
                }
            }
            appendLine()
            appendLine("--- JSON 原文预览 ---")
            val raw = sharedState.templateRepository.toPrettyJson(template)
            append(if (raw.length > 4500) raw.take(4500) + "\n... (已截断，完整内容请点击导出)" else raw)
        }

        val tv = TextView(requireContext()).apply {
            text = summary
            textSize = 12f
            setPadding(44, 28, 44, 28)
            setTextIsSelectable(true)
        }
        val scroll = ScrollView(requireContext()).apply { addView(tv) }

        MaterialAlertDialogBuilder(requireContext())
            .setTitle("模板详情与 JSON 数据")
            .setView(scroll)
            .setPositiveButton("关闭", null)
            .show()
    }

    private fun showRenameDialog(template: ActionTemplate) {
        val input = EditText(requireContext()).apply {
            setText(template.name)
            setSelection(template.name.length)
        }
        MaterialAlertDialogBuilder(requireContext())
            .setTitle("重命名模板")
            .setView(input)
            .setPositiveButton("保存") { _, _ ->
                val newName = input.text.toString().trim()
                if (newName.isNotEmpty()) {
                    viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
                        sharedState.templateRepository.renameTemplate(template.id, newName)
                        sharedState.refreshTemplates(selectTemplateId = sharedState.activeTemplate.value?.id)
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun shareTemplateJson(template: ActionTemplate) {
        val file = sharedState.templateRepository.getTemplateFileForExport(template.id) ?: run {
            Toast.makeText(requireContext(), "未找到模板 JSON 文件", Toast.LENGTH_SHORT).show()
            return
        }
        val uri = FileProvider.getUriForFile(
            requireContext(),
            "${requireContext().packageName}.fileprovider",
            file
        )
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "${template.name}.json")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        runCatching {
            startActivity(Intent.createChooser(intent, "导出动作模板 JSON"))
        }.onFailure {
            context?.let { ctx ->
                Toast.makeText(ctx, "当前设备未找到可接收 JSON 文件的应用", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun confirmDelete(template: ActionTemplate) {
        MaterialAlertDialogBuilder(requireContext())
            .setTitle("删除模板")
            .setMessage("确定要删除本地动作模板「${template.name}」吗？")
            .setPositiveButton("删除") { _, _ ->
                viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
                    sharedState.templateRepository.deleteTemplate(template.id)
                    sharedState.refreshTemplates()
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
