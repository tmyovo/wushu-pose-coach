package com.wushupose.coach.ui

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import com.wushupose.coach.R
import com.wushupose.coach.databinding.ItemTemplateCardBinding
import com.wushupose.coach.model.ActionTemplate
import java.util.Locale

class TemplateAdapter(
    private val onUse: (ActionTemplate) -> Unit,
    private val onInspectJson: (ActionTemplate) -> Unit,
    private val onRename: (ActionTemplate) -> Unit,
    private val onExport: (ActionTemplate) -> Unit,
    private val onDelete: (ActionTemplate) -> Unit
) : RecyclerView.Adapter<TemplateAdapter.ViewHolder>() {

    private var items: List<ActionTemplate> = emptyList()
    private var activeId: String? = null

    fun submit(newItems: List<ActionTemplate>, activeTemplateId: String?) {
        items = newItems
        activeId = activeTemplateId
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val binding = ItemTemplateCardBinding.inflate(
            LayoutInflater.from(parent.context),
            parent,
            false
        )
        return ViewHolder(binding)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        holder.bind(items[position], items[position].id == activeId)
    }

    override fun getItemCount(): Int = items.size

    inner class ViewHolder(
        private val binding: ItemTemplateCardBinding
    ) : RecyclerView.ViewHolder(binding.root) {

        fun bind(template: ActionTemplate, isActive: Boolean) {
            val ctx = binding.root.context
            binding.tvName.text = template.name
            binding.tvActiveTag.visibility = if (isActive) View.VISIBLE else View.GONE

            val strokeColor = ContextCompat.getColor(
                ctx,
                if (isActive) R.color.accent_emerald else R.color.stroke_subtle
            )
            binding.cardTemplate.strokeColor = strokeColor

            binding.tvWeaponBadge.text = template.weaponMode.zhLabel.substringBefore('(')
            val sourceLabel = when (template.sourceType) {
                "PRESET" -> "内置示例"
                "CAMERA" -> "相机实拍"
                "IMPORTED_JSON" -> "JSON导入"
                else -> "视频提取"
            }
            binding.tvMeta.text = String.format(
                Locale.US,
                "%d 帧 · %.1fs · %s",
                template.frames.size,
                template.durationMs / 1000f,
                sourceLabel
            )

            if (template.description.isBlank()) {
                binding.tvDescription.visibility = View.GONE
            } else {
                binding.tvDescription.visibility = View.VISIBLE
                binding.tvDescription.text = template.description
            }

            binding.btnUseTemplate.text = if (isActive) "去检测" else "用于检测"
            binding.btnUseTemplate.setOnClickListener { onUse(template) }
            binding.btnInspectJson.setOnClickListener { onInspectJson(template) }
            binding.btnRename.setOnClickListener { onRename(template) }
            binding.btnExport.setOnClickListener { onExport(template) }
            binding.btnDelete.setOnClickListener { onDelete(template) }
        }
    }
}
