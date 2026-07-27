"""
Traffic Vehicle Detection Inference
Runs trained YOLOv8s model on images/videos
"""

import cv2
import os
from pathlib import Path
from ultralytics import YOLO


class VehicleDetector:
    """Traffic vehicle detector using YOLOv8s"""
    
    def __init__(self, model_path="models/best.pt", conf=0.5):
        """
        Initialize detector
        
        Args:
            model_path: Path to trained model
            conf: Confidence threshold (0-1)
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.class_names = {
            0: 'car',
            1: 'bus',
            2: 'truck',
            3: 'motorcycle',
            4: 'auto_rickshaw'
        }
    
    def detect_image(self, image_path, save_path=None):
        """
        Detect vehicles in image
        
        Args:
            image_path: Path to input image
            save_path: Path to save result (optional)
            
        Returns:
            Detections
        """
        results = self.model.predict(
            source=image_path,
            conf=self.conf,
            save=False
        )
        
        if save_path:
            for result in results:
                im_array = result.plot()
                cv2.imwrite(save_path, im_array)
                print(f"✓ Saved to {save_path}")
        
        return results
    
    def detect_video(self, video_path, output_path="output.mp4"):
        """
        Detect vehicles in video
        
        Args:
            video_path: Path to input video
            output_path: Path to save result
            
        Returns:
            Results
        """
        print(f"Processing video: {video_path}")
        
        results = self.model.predict(
            source=video_path,
            conf=self.conf,
            save=True,
            project="runs/detect",
            name="inference"
        )
        
        print(f"✓ Video processed and saved")
        return results
    
    def detect_folder(self, folder_path, output_folder="detections"):
        """
        Detect vehicles in all images in folder
        
        Args:
            folder_path: Path to folder with images
            output_folder: Where to save results
        """
        os.makedirs(output_folder, exist_ok=True)
        
        image_files = list(Path(folder_path).glob("*.jpg")) + \
                     list(Path(folder_path).glob("*.png"))
        
        print(f"Found {len(image_files)} images")
        
        for img_path in image_files:
            print(f"Processing {img_path.name}...")
            output_path = os.path.join(output_folder, f"detected_{img_path.name}")
            self.detect_image(str(img_path), output_path)
        
        print(f"✓ All images processed. Results in {output_folder}")


if __name__ == "__main__":
    # Example usage
    detector = VehicleDetector("models/best.pt", conf=0.5)
    
    # Detect on single image
    # detector.detect_image("test_image.jpg", "result.jpg")
    
    # Detect on video
    # detector.detect_video("test_video.mp4")
    
    # Detect on folder
    # detector.detect_folder("test_images/")
    
    print("Inference module ready!")