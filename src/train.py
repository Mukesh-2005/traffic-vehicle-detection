"""
Training script for vehicle detection model
"""

from ultralytics import YOLO
import argparse


def train_model(data_yaml, epochs=100, batch_size=16, model_size="s"):
    """
    Train YOLOv8 model
    
    Args:
        data_yaml: Path to data.yaml
        epochs: Number of epochs
        batch_size: Batch size
        model_size: Model size (n, s, m, l, x)
    """
    
    print(f"Loading YOLOv8{model_size} model...")
    model = YOLO(f"yolov8{model_size}.pt")
    
    print(f"\nStarting training...")
    print(f"  Data: {data_yaml}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch: {batch_size}")
    print(f"  Model: YOLOv8{model_size}\n")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        patience=15,
        device=0,
        save=True,
        project="runs/train",
        name="vehicle_detection"
    )
    
    print("\n✓ Training complete!")
    print(f"Results saved to runs/train/")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", default="s", help="Model size (n/s/m/l/x)")
    
    args = parser.parse_args()
    
    train_model(args.data, args.epochs, args.batch, args.model)