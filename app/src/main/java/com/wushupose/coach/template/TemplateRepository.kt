package com.wushupose.coach.template

import android.content.Context
import android.net.Uri
import android.util.Log
import com.google.gson.Gson
import com.google.gson.GsonBuilder
import com.wushupose.coach.model.ActionTemplate
import java.io.File
import java.util.UUID

/**
 * Pure JSON codec usable in both Android runtime and JVM unit tests.
 */
object ActionTemplateJsonCodec {
    private val gson: Gson = GsonBuilder()
        .setPrettyPrinting()
        .disableHtmlEscaping()
        .create()

    fun encode(template: ActionTemplate): String = gson.toJson(template)

    fun decode(json: String): ActionTemplate {
        val parsed = gson.fromJson(json, ActionTemplate::class.java)
            ?: throw IllegalArgumentException("JSON 内容为空或格式错误")
        require(parsed.name.isNotBlank()) { "模板缺少名称字段" }
        require(parsed.frames.isNotEmpty()) { "模板不包含任何关键帧动作数据" }
        return parsed
    }
}

/**
 * Local offline storage for martial arts JSON action templates (`filesDir/templates/`).
 */
class TemplateRepository(private val context: Context) {

    companion object {
        private const val TAG = "TemplateRepository"
        private const val DIR_TEMPLATES = "templates"
        private const val ASSETS_TEMPLATES = "templates"
        private const val SEED_MARKER = ".presets_seeded_v1"
    }

    private val templatesDir: File
        get() = File(context.filesDir, DIR_TEMPLATES).apply { mkdirs() }

    fun ensurePresetsSeeded() {
        val dir = templatesDir
        val marker = File(dir, SEED_MARKER)
        if (marker.exists()) return

        try {
            val assetNames = context.assets.list(ASSETS_TEMPLATES)
                ?.filter { it.endsWith(".json", ignoreCase = true) }
                .orEmpty()
            for (name in assetNames) {
                val json = context.assets.open("$ASSETS_TEMPLATES/$name").bufferedReader().use { it.readText() }
                val template = ActionTemplateJsonCodec.decode(json)
                saveTemplate(template)
            }
            marker.writeText("ok")
        } catch (t: Throwable) {
            Log.e(TAG, "Failed seeding bundled preset templates", t)
        }
    }

    fun listTemplates(): List<ActionTemplate> {
        ensurePresetsSeeded()
        val files = templatesDir.listFiles { f -> f.isFile && f.name.endsWith(".json") }.orEmpty()
        val list = ArrayList<ActionTemplate>(files.size)
        for (file in files) {
            try {
                val t = ActionTemplateJsonCodec.decode(file.readText())
                list.add(t)
            } catch (t: Throwable) {
                Log.w(TAG, "Skipping corrupt template file: ${file.name}", t)
            }
        }
        return list.sortedWith(compareBy<ActionTemplate> { it.isPreset }.thenByDescending { it.createdAtMs })
    }

    fun getTemplate(id: String): ActionTemplate? {
        val file = templateFile(id)
        if (!file.exists()) return null
        return runCatching { ActionTemplateJsonCodec.decode(file.readText()) }.getOrNull()
    }

    fun saveTemplate(template: ActionTemplate): ActionTemplate {
        val safeId = template.id.ifBlank { UUID.randomUUID().toString() }
        val normalized = template.copy(id = safeId)
        templateFile(safeId).writeText(ActionTemplateJsonCodec.encode(normalized))
        return normalized
    }

    fun renameTemplate(id: String, newName: String): ActionTemplate? {
        val trimmed = newName.trim()
        if (trimmed.isEmpty()) return null
        val existing = getTemplate(id) ?: return null
        return saveTemplate(existing.copy(name = trimmed))
    }

    fun deleteTemplate(id: String): Boolean {
        val file = templateFile(id)
        return file.exists() && file.delete()
    }

    fun getTemplateFileForExport(id: String): File? {
        val file = templateFile(id)
        return if (file.exists()) file else null
    }

    fun importTemplateFromUri(uri: Uri): Result<ActionTemplate> = runCatching {
        val json = context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
            ?: throw IllegalStateException("无法读取所选 JSON 文件")
        val decoded = ActionTemplateJsonCodec.decode(json)
        val imported = decoded.copy(
            id = "tpl_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(6)}",
            isPreset = false,
            createdAtMs = System.currentTimeMillis(),
            sourceType = "IMPORTED_JSON"
        )
        saveTemplate(imported)
    }

    fun toPrettyJson(template: ActionTemplate): String = ActionTemplateJsonCodec.encode(template)

    private fun templateFile(id: String): File {
        val clean = id.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
        return File(templatesDir, "$clean.json")
    }
}
