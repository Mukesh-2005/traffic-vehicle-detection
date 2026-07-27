# Inference Guide

## Quick Start

### 1. Basic Image Inference

```python
from src.inference import VehicleDetector

# Initialize detector
detector = VehicleDetector("models/best.pt", conf=0.5)

# Detect on single image
detector.detect_image("image.jpg", "result.jpg")
```

### 2. Video Inference

```python
detector = VehicleDetector("models/best.pt", conf=0.5)

# Detect on video
detector.detect_video("video.mp4", "output.mp4")
```

### 3. Batch Processing

```python
# Detect all images in folder
detector.detect_folder("images/", "detections/")
```

## Advanced Usage

### Custom Confidence Threshold

```python
# Lower confidence = more detections (higher false positives)
detector = VehicleDetector("models/best.pt", conf=0.3)

# Higher confidence = fewer detections (fewer false positives)
detector = VehicleDetector("models/best.pt", conf=0.7)
```

### Using Raw YOLO API

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")

# Image
results = model.predict(source="image.jpg", conf=0.5)

# Video
results = model.predict(source="video.mp4", conf=0.5, save=True)

# Webcam
results = model.predict(source=0, conf=0.5)  # 0 = default webcam
```

## Classes

Model detects 5 vehicle types:

| ID | Class | Description |
|----|-------|-------------|
| 0 | Car | Sedan, hatchback, SUV |
| 1 | Bus | Public transport buses |
| 2 | Truck | Heavy goods vehicles |
| 3 | Motorcycle | Two-wheelers (bikes) |
| 4 | Auto-rickshaw | Three-wheeler taxis |

## Performance
Speed: 4.2ms per image
Memory: ~2GB GPU (inference only)
Device: GPU recommended (Tesla T4 or better)
CPU works but slower (~100ms per image)
## Examples

### Example 1: Detect on Webcam

```python
from src.inference import VehicleDetector
import cv2

detector = VehicleDetector("models/best.pt", conf=0.5)

# Real-time webcam detection
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect
    results = detector.model.predict(source=frame, conf=0.5, verbose=False)
    
    # Plot results
    for result in results:
        im_array = result.plot()
        cv2.imshow("Detection", im_array)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Example 2: Extract Detections

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
results = model.predict(source="image.jpg", conf=0.5)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0]
        
        print(f"Class: {class_id}, Confidence: {confidence:.2f}")
        print(f"Box: ({x1}, {y1}, {x2}, {y2})")
```

### Example 3: Save Detections as JSON

```python
from ultralytics import YOLO
import json

model = YOLO("models/best.pt")
results = model.predict(source="image.jpg", conf=0.5)

detections = []
for result in results:
    for box in result.boxes:
        detection = {
            "class_id": int(box.cls[0]),
            "class_name": result.names[int(box.cls[0])],
            "confidence": float(box.conf[0]),
            "bbox": [float(x) for x in box.xyxy[0].tolist()]
        }
        detections.append(detection)

# Save
with open("detections.json", "w") as f:
    json.dump(detections, f, indent=2)
```

## Tips & Tricks

### 1. Adjust Confidence for Your Use Case

Security camera (detect everything): conf=0.3
General detection (balanced): conf=0.5 ← Default
Strict detection (high confidence only): conf=0.7

### 2. Handle No GPU

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")

# Use CPU (slower but works)
results = model.predict(source="image.jpg", device="cpu")
```

### 3. Batch Processing for Speed

```python
# Process multiple images at once (faster)
results = model.predict(
    source=["image1.jpg", "image2.jpg", "image3.jpg"],
    conf=0.5,
    batch=32  # Process 32 at once
)
```

## Troubleshooting

### Issue: Low FPS on Video

**Solution:** Reduce image size
```python
results = model.predict(source="video.mp4", imgsz=416)  # Instead of 640
```

### Issue: Out of Memory (CUDA)

**Solution:** Reduce batch size or use CPU
```python
results = model.predict(source="images/", device="cpu")
```

### Issue: No Detections

**Solution:** Lower confidence threshold
```python
results = model.predict(source="image.jpg", conf=0.3)  # Instead of 0.5
```

## Output Format

Predictions return:
- **xyxy:** Bounding box (x1, y1, x2, y2)
- **xywh:** Bounding box (center_x, center_y, width, height)
- **cls:** Class ID
- **conf:** Confidence score (0-1)
- **names:** Class names dict

## Further Reading

- [YOLOv8 Docs](https://docs.ultralytics.com/)
- [Inference Guide](https://docs.ultralytics.com/modes/predict/)
- [Settings Reference](https://docs.ultralytics.com/reference/settings/)