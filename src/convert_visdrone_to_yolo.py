import os
import shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def convert_box(size, box):
    # Convert VisDrone box to YOLO xywh
    # VisDrone: x_min, y_min, w, h
    # YOLO: x_center, y_center, w, h (normalized)
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = box[0] + box[2] / 2.0
    y = box[1] + box[3] / 2.0
    w = box[2]
    h = box[3]
    return (x * dw, y * dh, w * dw, h * dh)

def convert_visdrone_to_yolo(src_root, dst_root):
    # VisDrone classes to YOLO classes mapping (if needed, or just 1-1)
    # VisDrone classes:
    # 0: ignored
    # 1: pedestrian
    # 2: people
    # 3: bicycle
    # 4: car
    # 5: van
    # 6: truck
    # 7: tricycle
    # 8: awning-tricycle
    # 9: bus
    # 10: motor
    # 11: others
    
    # User requested mapping:
    # 0: pedestrian (VisDrone 1)
    # 1: person (VisDrone 2)
    # 2: bicycle (VisDrone 3)
    # 3: car (VisDrone 4)
    # 4: van (VisDrone 5)
    # 5: truck (VisDrone 6)
    # 6: bus (VisDrone 9)  <-- Note order change in user prompt vs standard?
    # User prompt: 6: bus, 7: motor, 8: tricycle, 9: awning-tricycle, 10: others
    
    # VisDrone ID -> User ID
    class_map = {
        1: 0,  # pedestrian
        2: 1,  # people -> person
        3: 2,  # bicycle
        4: 3,  # car
        5: 4,  # van
        6: 5,  # truck
        9: 6,  # bus
        10: 7, # motor
        7: 8,  # tricycle
        8: 9,  # awning-tricycle
        11: 10 # others
    }
    
    splits = {
        'VisDrone2019-DET-train': 'train',
        'VisDrone2019-DET-val': 'val'
    }
    
    for src_split, dst_split in splits.items():
        # Handle nested structure: DATASET/VisDrone2019-DET-train/VisDrone2019-DET-train/images
        # Check if nested folder exists
        nested_path = os.path.join(src_root, src_split, src_split)
        if os.path.exists(nested_path):
            base_path = nested_path
        else:
            base_path = os.path.join(src_root, src_split)

        src_img_dir = os.path.join(base_path, 'images')
        src_ann_dir = os.path.join(base_path, 'annotations')
        
        dst_img_dir = os.path.join(dst_root, dst_split, 'images')
        dst_ann_dir = os.path.join(dst_root, dst_split, 'labels') # YOLO usually uses 'labels' not 'annotations'
        
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_ann_dir, exist_ok=True)
        
        print(f"Converting {src_split} from {base_path}...")
        
        if not os.path.exists(src_img_dir):
            print(f"Warning: Image directory not found at {src_img_dir}")
            continue

        img_files = os.listdir(src_img_dir)
        for img_file in tqdm(img_files):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            name = os.path.splitext(img_file)[0]
            ann_file = name + '.txt'
            src_ann_path = os.path.join(src_ann_dir, ann_file)
            
            if not os.path.exists(src_ann_path):
                continue
                
            # Copy image
            src_img_path = os.path.join(src_img_dir, img_file)
            dst_img_path = os.path.join(dst_img_dir, img_file)
            shutil.copy2(src_img_path, dst_img_path)
            
            # Process annotation
            # Get image size
            with Image.open(src_img_path) as img:
                w, h = img.size
                
            with open(src_ann_path, 'r') as f:
                lines = f.readlines()
                
            yolo_lines = []
            for line in lines:
                parts = line.strip().split(',')
                if len(parts) < 8:
                    continue
                    
                # bbox, score, category, truncation, occlusion
                # x, y, w, h = parts[0:4]
                bbox = [float(x) for x in parts[0:4]]
                category = int(parts[5])
                
                # Filter ignored regions (category 0) and unmapped classes
                if category == 0 or category not in class_map:
                    continue
                    
                new_cls = class_map[category]
                yolo_box = convert_box((w, h), bbox)
                
                yolo_lines.append(f"{new_cls} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}")
                
            with open(os.path.join(dst_ann_dir, ann_file), 'w') as f:
                f.write('\n'.join(yolo_lines))

if __name__ == '__main__':
    src_root = '/Users/kishanshirshikk/Downloads/Multi-Object-Detection-and-Tracking-using-the-VisDrone-Dataset-main/DATASET'
    dst_root = '/Users/kishanshirshikk/Downloads/Multi-Object-Detection-and-Tracking-using-the-VisDrone-Dataset-main/datasets/VisDrone2019-DET-YOLO'
    
    convert_visdrone_to_yolo(src_root, dst_root)
