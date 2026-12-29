package com.wushupose.coach.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.wushupose.coach.inference.YoloPoseDetector
import com.wushupose.coach.model.ActionTemplate
import com.wushupose.coach.model.DetectionConfig
import com.wushupose.coach.model.ModelStatus
import com.wushupose.coach.template.TemplateRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Shared application-scoped state across LiveDetect, RecordTemplate, and TemplateManager screens.
 * Owns the single offline ONNX Runtime pose detector instance and local JSON template repository.
 */
class SharedAppState(application: Application) : AndroidViewModel(application) {

    val detector = YoloPoseDetector(application.applicationContext)
    val templateRepository = TemplateRepository(application.applicationContext)

    private val _modelStatus = MutableStateFlow(detector.status)
    val modelStatus: StateFlow<ModelStatus> = _modelStatus.asStateFlow()

    private val _templates = MutableStateFlow<List<ActionTemplate>>(emptyList())
    val templates: StateFlow<List<ActionTemplate>> = _templates.asStateFlow()

    private val _activeTemplate = MutableStateFlow<ActionTemplate?>(null)
    val activeTemplate: StateFlow<ActionTemplate?> = _activeTemplate.asStateFlow()

    private val _config = MutableStateFlow(DetectionConfig())
    val config: StateFlow<DetectionConfig> = _config.asStateFlow()

    init {
        viewModelScope.launch(Dispatchers.IO) {
            val loadedTemplates = templateRepository.listTemplates()
            _templates.value = loadedTemplates
            _activeTemplate.value = loadedTemplates.firstOrNull()

            val status = detector.initialize(useNnapi = _config.value.useNnapi)
            _modelStatus.value = status
        }
    }

    fun refreshTemplates(selectTemplateId: String? = null) {
        viewModelScope.launch(Dispatchers.IO) {
            val list = templateRepository.listTemplates()
            _templates.value = list
            val target = when {
                selectTemplateId != null -> list.firstOrNull { it.id == selectTemplateId }
                _activeTemplate.value != null -> list.firstOrNull { it.id == _activeTemplate.value?.id }
                else -> null
            }
            _activeTemplate.value = target ?: list.firstOrNull()
        }
    }

    fun selectActiveTemplate(template: ActionTemplate) {
        _activeTemplate.value = template
    }

    fun updateConfig(transform: (DetectionConfig) -> DetectionConfig) {
        _config.update(transform)
    }

    fun importOnnxModel(uri: Uri, onComplete: (ModelStatus) -> Unit = {}) {
        viewModelScope.launch(Dispatchers.IO) {
            val newStatus = detector.importModelFromUri(uri, useNnapi = _config.value.useNnapi)
            _modelStatus.value = newStatus
            withContext(Dispatchers.Main) {
                onComplete(newStatus)
            }
        }
    }

    fun reloadDetector(onComplete: (ModelStatus) -> Unit = {}) {
        viewModelScope.launch(Dispatchers.IO) {
            val newStatus = detector.initialize(useNnapi = _config.value.useNnapi)
            _modelStatus.value = newStatus
            withContext(Dispatchers.Main) {
                onComplete(newStatus)
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        detector.close()
    }
}
