# Fine-Tuning YOLO11n on Google Colab (Free T4 GPU)

Place your exported custom model at:

`ml_training/weights/best.pt`

The backend automatically detects `best.pt` on startup. If missing, it falls back cleanly to `yolo11n.pt` (when `ultralytics` is installed).

## Recommended Target Classes

1. `pothole`
2. `garbage`
3. `water_leakage`
4. `damaged_road`
5. `drainage_issue`

## Quick Colab Training Snippet

```python
!pip install ultralytics
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="/content/dataset/data.yaml",
    epochs=60,
    imgsz=640,
    batch=16,
    patience=15,
    project="civiceye_runs",
    name="yolo11n_civic",
)
```

Save `results.png`, `confusion_matrix.png`, and `F1_curve.png` from `civiceye_runs/yolo11n_civic/` for your college project report and viva presentation!
