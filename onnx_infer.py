import os
import cv2
import numpy as np
import onnxruntime as ort

# Paths
ONNX_PATH = "yolo11n.onnx"
IMAGE_PATH = "image-2.png"  # change to image.png if required
OUTPUT_DIR = "output"
OUTPUT_IMG = os.path.join(OUTPUT_DIR, "prediction_onnx.jpg")

# Model-specific constants for YOLO11n default export
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
NUM_CLASSES = 80

# Prepare output dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Preprocess image
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

h0, w0 = img.shape[:2]
img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
# Normalize to 0-1 and CHW batch
inp = img_rgb.astype(np.float32) / 255.0
inp = np.transpose(inp, (2, 0, 1))[None, ...]

# Run ONNX
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
sess = ort.InferenceSession(ONNX_PATH, providers=providers)
input_name = sess.get_inputs()[0].name
outputs = sess.run(None, {input_name: inp})
out = outputs[0]  # shape (1, 84, 8400) -> (batch, 5+80, anchors)

# Postprocess
out = out[0]  # (84, 8400)
out = out.T  # (8400, 84)
boxes_xywh = out[:, :4]
obj_conf = out[:, 4:5]
cls_conf = out[:, 5:]

scores = obj_conf * cls_conf  # (8400, 80)
cls_ids = np.argmax(scores, axis=1)
cls_scores = scores[np.arange(scores.shape[0]), cls_ids]

mask = cls_scores >= CONF_THRESHOLD
boxes_xywh = boxes_xywh[mask]
cls_ids = cls_ids[mask]
cls_scores = cls_scores[mask]

# Convert boxes from xywh (center) to xyxy in original image scale
if boxes_xywh.size:
    x, y, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = (x - w / 2) * (w0 / IMG_SIZE)
    y1 = (y - h / 2) * (h0 / IMG_SIZE)
    x2 = (x + w / 2) * (w0 / IMG_SIZE)
    y2 = (y + h / 2) * (h0 / IMG_SIZE)
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
else:
    boxes_xyxy = np.empty((0, 4), dtype=np.float32)

# NMS
def nms(boxes, scores, iou_thr):
    if len(boxes) == 0:
        return []
    boxes = boxes.astype(np.float32)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thr)[0]
        order = order[inds + 1]
    return keep

keep = nms(boxes_xyxy, cls_scores, IOU_THRESHOLD)
boxes_xyxy = boxes_xyxy[keep]
cls_ids = cls_ids[keep]
cls_scores = cls_scores[keep]

# Draw boxes
for (x1, y1, x2, y2), cid, score in zip(boxes_xyxy, cls_ids, cls_scores):
    p1 = (int(x1), int(y1))
    p2 = (int(x2), int(y2))
    cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
    label = f"{int(cid)} {score:.2f}"
    cv2.putText(img, label, (p1[0], max(0, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

cv2.imwrite(OUTPUT_IMG, img)
print(f"Saved ONNX inference result to: {OUTPUT_IMG}")


