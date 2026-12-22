package com.wushupose.coach.template

import android.content.Context
import android.net.Uri
import android.util.Log
import com.google.gson.Gson
import com.google.gson.GsonBuilder
import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.NormalizedPoint
import com.wushupose.coach.model.TemplateFrame
import com.wushupose.coach.model.WeaponMode
import java.io.File
import java.util.UUID

/**
 * Pure JSON codec usable in both Android runtime and JVM unit tests.
 * Uses nullable intermediate DTOs because Gson sets omitted JSON fields to null via Unsafe
 * reflection, bypassing Kotlin default parameter values.
 */
object ActionTemplateJsonCodec {
    private val gson: Gson = GsonBuilder()
        .setPrettyPrinting()
        .disableHtmlEscaping()
        .create()

    private data class RawTemplateFrameDto(
        val timestampMs: Long? = null,
        val normalizedKeypoints: List<NormalizedPoint?>? = null,
        val metrics: Map<String?, Float?>? = null,
        val metricConfidences: Map<String?, Float?>? = null
    )

    private data class RawActionTemplateDto(
        val id: String? = null,
        val name: String? = null,
        val description: String? = null,
        val weaponMode: String? = null,
        val sampleFps: Float? = null,
        val durationMs: Long? = null,
        val createdAtMs: Long? = null,
        val isPreset: Boolean? = null,
        val sourceType: String? = null,
        val schemaVersion: Int? = null,
        val frames: List<RawTemplateFrameDto?>? = null
    )

    fun encode(template: ActionTemplate): String = gson.toJson(template)

    fun decode(json: String): ActionTemplate {
        val raw = gson.fromJson(json, RawActionTemplateDto::class.java)
            ?: throw IllegalArgumentException("JSON 内容为空或格式错误")

        val safeName = raw.name?.trim().orEmpty()
        require(safeName.isNotEmpty()) { "模板缺少名称字段" }

        val safeFrames = raw.frames
            .orEmpty()
            .filterNotNull()
            .map { rf ->
                val cleanMetrics = LinkedHashMap<String, Float>()
                rf.metrics?.forEach { (k, v) ->
                    if (!k.isNullOrBlank() && v != null && v.isFinite()) {
                        cleanMetrics[k] = v
                    }
                }
                val cleanConfs = LinkedHashMap<String, Float>()
                rf.metricConfidences?.forEach { (k, v) ->
                    if (!k.isNullOrBlank() && v != null && v.isFinite()) {
                        cleanConfs[k] = v
                    }
                }
                val cleanNormKps = rf.normalizedKeypoints.orEmpty().filterNotNull()
                TemplateFrame(
                    timestampMs = rf.timestampMs ?: 0L,
                    normalizedKeypoints = cleanNormKps,
                    metrics = cleanMetrics,
                    metricConfidences = cleanConfs
                )
            }
        require(safeFrames.isNotEmpty()) { "模板不包含任何关键帧动作数据" }

        val safeWeaponMode = raw.weaponMode
            ?.let { runCatching { WeaponMode.valueOf(it) }.getOrNull() }
            ?: WeaponMode.NONE

        return ActionTemplate(
            id = raw.id?.takeIf { it.isNotBlank() } ?: UUID.randomUUID().toString(),
            name = safeName,
            description = raw.description.orEmpty(),
            weaponMode = safeWeaponMode,
            sampleFps = (raw.sampleFps ?: 10f).coerceIn(1f, 60f),
            durationMs = (raw.durationMs ?: 0L).coerceAtLeast(0L),
            createdAtMs = raw.createdAtMs ?: System.currentTimeMillis(),
            isPreset = raw.isPreset ?: false,
            sourceType = raw.sourceType?.takeIf { it.isNotBlank() } ?: "VIDEO",
            schemaVersion = raw.schemaVersion ?: 1,
            frames = safeFrames
        )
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
