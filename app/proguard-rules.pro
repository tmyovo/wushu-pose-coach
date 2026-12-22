# Preserve Gson data model fields
-keep class com.wushupose.coach.model.** { *; }

# Preserve ONNX Runtime Java bindings
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
