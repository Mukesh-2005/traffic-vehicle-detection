# Traffic Vehicle Detection using YOLOv8

Vehicle detection for Indian traffic scenes, trained with YOLO11l and YOLOv8s.

## 🎯 Results

**Two models were trained:**

| Model | Training data | Validation images | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO11l | 6,928 images | 1,481 | 0.459 | 0.310 |
| YOLOv8s | a cleaned set of about 1,300 images | 497 | 0.749 | 0.482 |

The two models used different validation images, so the scores are not a direct comparison. YOLO11l was strong on cars (0.812) and weak on trucks (0.340) and auto-rickshaws (0.335).

**YOLOv8s validation performance:**
- **mAP50:** 0.749 ✓
- **mAP50-95:** 0.482
- **Inference Speed:** 4.2ms per image

### Per-Class Performance (YOLOv8s)

| Class | Validation images with this class | Precision | Recall | mAP50 | mAP50-95 |
|-------|--------|-----------|--------|-------|----------|
| Car | 265 | 0.883 | 0.607 | 0.762 | 0.526 |
| Bus | 99 | 0.688 | 0.872 | 0.880 ⭐ | 0.643 |
| Truck | 100 | 0.551 | 0.632 | 0.634 | 0.441 |
| Motorcycle | 122 | 0.767 | 0.596 | 0.677 | 0.302 |
| Auto-rickshaw | 41 | 0.725 | 0.741 | 0.795 | 0.497 |

## 📊 Project Journey

**Week 2 Achievement:** Data-driven approach to improve model performance

### Problem Identified
- Initial mAP50: **0.108** (broken merge with 31.9:1 class imbalance)
- Car class dominated (60.8%)
- Other classes severely underfitted

### Solution Implemented
1. **Data Consolidation:** Merged Roboflow + IDD datasets
2. **Class Balancing:** Reduced the number of car images, which dominated the data
3. **Smart Splitting:** Per-class 70/15/15 split
4. **Quality Focus:** Removed low-quality/duplicate classes

### Final Result
- **mAP50: 0.749** on the validation set
- Best class: bus (0.880). Weakest: truck (0.634)
- 4.2ms per image on a Tesla T4 GPU
- The first model (0.108) used different data, so the two scores are not directly comparable

## 🗂️ Dataset

**Size:** about 1,300 images
**Classes:** car, bus, truck, motorcycle, auto-rickshaw

Cars are still the largest class in the validation set: 648 labelled cars against 58 auto-rickshaws (from the confusion matrix in `results/`).

See [Dataset Details](data/dataset_info.md)

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Mukesh-2005/traffic-vehicle-detection.git
cd traffic-vehicle-detection

# Install dependencies
pip install -r requirements.txt
```

### Inference on Image

```python
from src.inference import VehicleDetector

# Initialize
detector = VehicleDetector("models/best.pt", conf=0.5)

# Detect on image
detector.detect_image("image.jpg", "result.jpg")
```

### Inference on Video

```python
detector = VehicleDetector("models/best.pt")
detector.detect_video("video.mp4")
```

### Training

```bash
python src/train.py --data data.yaml --epochs 100 --batch 16 --model s
```

## 📁 Project Structure
```
├── src/ - Source code (inference, training, utils)
├── notebooks/ - Jupyter notebooks (methodology)
├── results/ - Training results (plots, metrics)
├── data/ - Dataset information
├── models/ - Model info & download links
└── docs/ - Detailed documentation
```
## 💡 Key Learnings

1. **Data Quality > Model Size**
   - A smaller, cleaner dataset gave a more useful model than the first messy merge

2. **Class Balance Matters**
   - Reducing the car-heavy imbalance came before trying a bigger model
   - Trucks and motorcycles are still the weakest classes

3. **Smart Data Splitting**
   - Per-class split > random split
   - Ensures consistent patterns across train/valid/test

4. **Iterative Problem Solving**
   - Identified root cause (imbalance, not model)
   - Focused on data, not model upgrades

## 📥 Downloads

- **Trained Model:** [Download best.pt](https://github.com/Mukesh-2005/traffic-vehicle-detection/releases/tag/v1.0)
- **Dataset:** See [dataset_info.md](data/dataset_info.md)

## 📊 Training Details

YOLOv8s run (the released model):

- **Epochs:** 100
- **Batch Size:** 16
- **Image Size:** 640x640
- **Device:** Tesla T4 GPU
- **Training Time:** ~50 minutes

## 🎓 Educational Value

This project demonstrates:
- ✓ Data science methodology
- ✓ Problem identification & root cause analysis
- ✓ Data consolidation from multiple sources
- ✓ Imbalance detection and correction
- ✓ ML pipeline optimization
- ✓ Real-world constraints handling


## 🎬 Demo Video

([Download Demo Video](https://github.com/Mukesh-2005/traffic-vehicle-detection/releases/tag/v1.0-demo)

**Quick Demo:** Real-time vehicle detection on Indian traffic videos

## 📖 Documentation

- [Dataset Consolidation](docs/dataset_consolidation.md)
- [Inference Guide](docs/inference_guide.md)
- [Detailed Metrics](results/metrics_summary.md)

## 👤 Author

**Star Mukesh**
- Email: starmukesh2005@gmail.com
- LinkedIn: [Profile](https://www.linkedin.com/in/mksh2005)
- GitHub: [@Mukesh-2005](https://github.com/Mukesh-2005)

## 📄 License

MIT License - Feel free to use for educational purposes

---

**Next Steps:**
- Week 3: NLP & RAG Integration
- Deployment: Streamlit Web App
- Enhancement: Real-time webcam inference
