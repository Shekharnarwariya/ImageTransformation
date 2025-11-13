from ultralytics import YOLO
import os
import shutil

if __name__ == "__main__":
    # Load PyTorch weights and export to ONNX
    model = YOLO("yolo11n.pt")
    onnx_path = model.export(
        format="onnx",
        opset=12,
        dynamic=True,
        simplify=True,
        imgsz=640,
        half=False,
    )
    # Move/copy to a deterministic path at repo root for easy discovery
    target = os.path.join(os.getcwd(), "yolo11n.onnx")
    if isinstance(onnx_path, str) and os.path.exists(onnx_path):
        if os.path.abspath(onnx_path) != os.path.abspath(target):
            shutil.copy2(onnx_path, target)
            print(f"Copied ONNX to: {target}")
        else:
            print(f"Exported ONNX model to: {target}")
    else:
        print(f"Export returned: {onnx_path}. If no file, check Ultralytics logs above.")

