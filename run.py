from ultralytics import YOLO
import os
import cv2

model = YOLO("yolo11n.pt")  # replace with your .pt path

# Ensure output directory exists
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# Run inference
results = model("image-2.png")

# Ultralytics returns a list of Results; iterate to save each
for idx, res in enumerate(results, start=1):
    plotted = res.plot()  # numpy array (BGR)
    out_path = os.path.join(output_dir, f"prediction_{idx}.jpg")
    cv2.imwrite(out_path, plotted)
    print(f"Saved: {out_path}")