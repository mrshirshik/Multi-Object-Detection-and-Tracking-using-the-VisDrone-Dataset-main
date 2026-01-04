import argparse
import os
from ultralytics import YOLO
import cv2

def detect_single_image(image_path, model_path='yolov8l.pt', conf=0.25):
    """
    Runs YOLOv8 detection on a single image and saves the result.
    """
    # Load model
    print(f"[INFO] Loading model: {model_path}")
    model = YOLO(model_path)

    # Check image
    if not os.path.exists(image_path):
        print(f"[ERR] Image not found: {image_path}")
        return

    # Run inference
    print(f"[INFO] Processing image: {image_path}")
    results = model.predict(image_path, conf=conf, save=True, save_txt=False)

    # Results are saved in runs/detect/predictX/
    save_dir = results[0].save_dir
    print(f"[INFO] Detection complete. Result saved in: {save_dir}")
    
    # Optional: Show path to the saved image
    saved_image_path = os.path.join(save_dir, os.path.basename(image_path))
    print(f"[INFO] Output image: {saved_image_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to the input image')
    parser.add_argument('--model', type=str, default='yolov8l.pt', help='Path to YOLO model')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    
    args = parser.parse_args()
    
    detect_single_image(args.image, args.model, args.conf)
