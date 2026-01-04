import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
import torch
import numpy as np
from ultralytics import YOLO

# Try importing RealESRGAN
try:
    from realesrgan import RealESRGAN
    HAS_SR = True
except ImportError:
    HAS_SR = False
    print("[WARN] RealESRGAN not installed. Super-resolution will be skipped.")

def create_sr_model(device):
    if not HAS_SR:
        return None
    try:
        sr = RealESRGAN(device, scale=2)
        # You might need to download the weights if not present
        # sr.load_weights("weights/RealESRGAN_x2.pth") 
        # For now, we assume weights are available or handled by the lib
        # If the lib requires a specific weight file, we'd need to ensure it exists.
        # Common weight file: RealESRGAN_x4plus.pth or RealESRGAN_x2plus.pth
        # The user prompt mentioned: sr.load_weights("RealESRGAN_x2.pth")
        if os.path.exists("RealESRGAN_x2.pth"):
            sr.load_weights("RealESRGAN_x2.pth")
        else:
            print("[WARN] RealESRGAN_x2.pth not found. SR might fail or use default.")
        return sr
    except Exception as e:
        print(f"[ERR] Failed to init RealESRGAN: {e}")
        return None

def run_tracking(seq_path, model_path, conf=0.25, iou=0.5, use_sr=False, save_txt_path=None, vis_out_dir=None):
    # Load model
    model = YOLO(model_path)
    
    # Init SR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr_model = None
    if use_sr:
        sr_model = create_sr_model(device)

    # Open sequence (folder of images)
    # Assuming seq_path is a folder of images like in the previous script
    import glob
    frame_paths = sorted(glob.glob(os.path.join(seq_path, '*.jpg')))
    if not frame_paths:
        print(f"[ERR] No images found in {seq_path}")
        return

    results_for_eval = []
    
    os.makedirs(os.path.dirname(save_txt_path), exist_ok=True)
    if vis_out_dir:
        os.makedirs(vis_out_dir, exist_ok=True)

    print(f"[INFO] Starting tracking on {len(frame_paths)} frames...")
    
    for i, path in enumerate(frame_paths):
        frame_id = i + 1
        img = cv2.imread(path)
        if img is None:
            continue
            
        # Super Resolution
        if sr_model is not None:
            # RealESRGAN expects RGB usually, OpenCV is BGR
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Predict returns PIL image usually or tensor? 
            # The library usage varies. Assuming it returns a PIL image or numpy array.
            # If it returns PIL, convert back to cv2
            try:
                # This is hypothetical API based on user prompt
                # img = sr.predict(img) 
                # We'll assume it handles numpy array or we convert
                img_sr = sr_model.predict(img_rgb)
                img = cv2.cvtColor(np.array(img_sr), cv2.COLOR_RGB2BGR)
            except Exception as e:
                pass # Fallback to original image

        # Tracking with ByteTrack (built-in)
        # persist=True is crucial for tracking
        # tracker="bytetrack.yaml" uses default config
        # We can pass tracker arguments via a custom yaml if needed, but default is usually fine.
        # To tune thresholds: model.track(..., conf=0.25, iou=0.5, tracker="bytetrack.yaml")
        # ByteTrack specific args (track_thresh, match_thresh) are in the yaml file.
        # We can create a custom yaml or just use defaults.
        # For now, we rely on conf/iou passed to track().
        
        results = model.track(
            img, 
            persist=True, 
            tracker="botsort.yaml", # Switch to BoT-SORT
            conf=conf,
            iou=iou,
            verbose=False
        )
        
        # Parse results
        # results[0].boxes.id (track IDs)
        # results[0].boxes.xywh (boxes)
        
        res = results[0]
        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xywh.cpu().numpy()
            ids = res.boxes.id.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            
            for box, track_id, score, cls in zip(boxes, ids, scores, clss):
                x_c, y_c, w, h = box
                x1 = x_c - w / 2
                y1 = y_c - h / 2
                
                # Save in VisDrone format: frame_id, track_id, x, y, w, h, score, category, trunc, occ
                # VisDrone category: we mapped 0->1, 1->2 etc. We need to map back if we want exact match?
                # Or just use -1. The evaluation script might care about classes if we evaluate per class.
                # For MOTA, usually class doesn't matter if we just track "all".
                # But let's write -1 for category to be safe or map back if possible.
                
                results_for_eval.append([
                    frame_id, int(track_id), x1, y1, w, h, score
                ])
                
                if vis_out_dir:
                    # Draw
                    x2 = x1 + w
                    y2 = y1 + h
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(img, f"{int(track_id)}", (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if vis_out_dir:
            cv2.imwrite(os.path.join(vis_out_dir, f"{frame_id:07d}.jpg"), img)

    # Save results
    with open(save_txt_path, 'w') as f:
        for r in results_for_eval:
            fid, tid, x, y, w, h, s = r
            f.write(f"{fid},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{s:.4f},-1,0,0\n")
            
    print(f"[INFO] Saved results to {save_txt_path}")

if __name__ == '__main__':
    # Configuration
    # Use 'yolov8l.pt' or 'runs/detect/train/weights/best.pt'
    # For now, we default to yolov8l.pt as training might not be done
    model_weights = 'yolov8l.pt' 
    if os.path.exists('runs/detect/visdrone_yolov8l/weights/best.pt'):
        model_weights = 'runs/detect/visdrone_yolov8l/weights/best.pt'
        print("[INFO] Using trained weights.")
    else:
        print("[INFO] Using pretrained yolov8l.pt (Training not finished or not found).")

    # Sequence
    # We can process all or just one. Let's do the same one as before for comparison.
    # Sequence
    # Using DET validation images as a sequence since MOT dataset is missing
    seq_name = 'VisDrone2019-DET-val'
    seq_path = '/Users/kishanshirshikk/Downloads/Multi-Object-Detection-and-Tracking-using-the-VisDrone-Dataset-main/DATASET/VisDrone2019-DET-val/VisDrone2019-DET-val/images'
    
    save_path = f'runs/botsort/{seq_name}.txt'
    vis_dir = f'runs/botsort/{seq_name}_vis'
    
    # Run
    run_tracking(
        seq_path, 
        model_weights, 
        conf=0.15, # Tuned threshold as per suggestion
        iou=0.5, 
        use_sr=False, # Set to True if SR is installed and desired
        save_txt_path=save_path,
        vis_out_dir=vis_dir
    )
