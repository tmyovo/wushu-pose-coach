# Pose Model Placement Guide (100% Offline Runtime)

Place a YOLOv8n-pose or YOLO11n-pose ONNX model file in this directory named:
  yolo11n-pose.onnx   (or yolov8n-pose.onnx)

### Option 1 (Recommended - Automatic in GitHub Actions)
When you push this repository to GitHub, `.github/workflows/build-apk.yml` automatically
runs `scripts/export_yolo_pose_onnx.py` to export `yolo11n-pose.onnx` (480x480) and bundle
it straight into the compiled APK. No manual download is required!

### Option 2 (Manual Local Export)
  pip install ultralytics onnx onnxruntime
  python scripts/export_yolo_pose_onnx.py --model yolo11n-pose --imgsz 480 \
      --output app/src/main/assets/models/yolo11n-pose.onnx

### Option 3 (Import Model Directly Inside the App)
Even if the APK was built without a bundled model, the app will NOT crash.
Tap "导入模型(.onnx)" in the Live Detection screen to pick any YOLO11n-pose / YOLOv8n-pose
`.onnx` file from your phone storage. The app automatically reads the tensor input size
(320/416/480/640) from the ONNX graph.
