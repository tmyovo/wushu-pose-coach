#!/usr/bin/env python3
"""
Export Ultralytics YOLO11n-pose / YOLOv8n-pose to a mobile-friendly static ONNX file
and validate tensor shapes with onnxruntime.

Usage:
    python scripts/export_yolo_pose_onnx.py --model yolo11n-pose --imgsz 480 \
        --output app/src/main/assets/models/yolo11n-pose.onnx
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def export_model(model_name: str, imgsz: int, output_path: Path, opset: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weights = model_name if model_name.endswith(".pt") else f"{model_name}.pt"

    print(f"[export] Loading {weights} ...")
    model = YOLO(weights)

    exported_file = None
    try:
        exported_file = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            dynamic=False,
            simplify=True,
            nms=False,
        )
    except Exception as exc:
        print(f"[export] simplify=True failed ({exc}); retrying with simplify=False ...")
        exported_file = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            dynamic=False,
            simplify=False,
            nms=False,
        )

    exported_path = Path(str(exported_file))
    if not exported_path.exists():
        raise FileNotFoundError(f"Expected exported ONNX at {exported_path}")

    shutil.copy2(exported_path, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[export] Saved ONNX model to {output_path} ({size_mb:.2f} MB)")

    # Validate inference with ONNX Runtime
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print(f"[verify] Input : name={inp.name}, shape={inp.shape}, type={inp.type}")
    print(f"[verify] Output: name={out.name}, shape={out.shape}, type={out.type}")

    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    result = session.run(None, {inp.name: dummy})[0]
    print(f"[verify] Runtime output tensor shape={result.shape}, dtype={result.dtype}")

    if len(result.shape) != 3 or (result.shape[1] != 56 and result.shape[2] != 56):
        raise RuntimeError(
            f"Unexpected YOLO-Pose output shape {result.shape}; expected [1, 56, N] or [1, N, 56]."
        )
    print("[verify] OK - compatible with Wushu Pose Coach Android runtime.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO Pose model to ONNX for Android")
    parser.add_argument("--model", default="yolo11n-pose", help="Model name (yolo11n-pose or yolov8n-pose)")
    parser.add_argument("--imgsz", type=int, default=480, help="Square input size (320/416/480/640)")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    parser.add_argument(
        "--output",
        default="app/src/main/assets/models/yolo11n-pose.onnx",
        help="Destination ONNX path",
    )
    args = parser.parse_args()
    export_model(args.model, args.imgsz, Path(args.output), args.opset)


if __name__ == "__main__":
    main()
