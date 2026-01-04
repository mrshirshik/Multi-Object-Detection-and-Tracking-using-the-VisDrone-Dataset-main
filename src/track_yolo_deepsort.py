import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

from dataset_visdrone_mot import VisDroneMOTDataset


def create_detector(model_path='yolov8n.pt', conf=0.3):
    """
    Loads a YOLOv8 model (Ultralytics).
    """
    model = YOLO(model_path)
    model.fuse()  # speed up inference
    return model, conf


def create_tracker():
    """
    Creates a DeepSORT tracker.
    """
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        max_cosine_distance=0.3,
        nn_budget=None,
        embedder="mobilenet",
        half=True,   # if GPU supports half precision
        bgr=True,    # because OpenCV images are BGR
    )
    return tracker


def run_tracking_on_sequence(seq, seq_name, model, conf,
                             save_txt_path,
                             vis=False,
                             vis_out_dir=None):
    tracker = create_tracker()
    results = []

    os.makedirs(os.path.dirname(save_txt_path), exist_ok=True)

    for i in range(len(seq)):
        img, _ = seq.get_frame(i)
        if img is None:
            continue

        # ---- YOLOv8 Detection ----
        yolo_res = model.predict(img, conf=conf, verbose=False)[0]

        detections = []
        if yolo_res.boxes is not None:
            for box in yolo_res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                score = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())

                # DeepSORT input format:
                # ([x1, y1, x2, y2], confidence, class, feature)
                detections.append(([x1, y1, x2, y2], score, cls, None))

        # ---- DeepSORT Tracking ----
        tracks = tracker.update_tracks(detections, frame=img)

        frame_id = i + 1

        for t in tracks:
            if not t.is_confirmed():
                continue

            track_id = t.track_id
            ltrb = t.to_ltrb()  # left, top, right, bottom
            x1, y1, x2, y2 = ltrb
            w = x2 - x1
            h = y2 - y1
            score = t.det_conf if t.det_conf is not None else 1.0

            results.append([
                frame_id, track_id,
                x1, y1, w, h,
                score
            ])

            if vis:
                x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
                cv2.rectangle(img, (x1i, y1i), (x2i, y2i), (0, 255, 0), 2)
                cv2.putText(img, str(track_id), (x1i, y1i - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if vis and vis_out_dir:
            os.makedirs(vis_out_dir, exist_ok=True)
            out_path = os.path.join(vis_out_dir, f'{frame_id:07d}.jpg')
            cv2.imwrite(out_path, img)

    # ---- Save to VisDrone-like format ----
    with open(save_txt_path, 'w') as f:
        for r in results:
            frame_id, track_id, x, y, w, h, score = r
            # category=-1, truncation=0, occlusion=0
            f.write(f'{frame_id},{track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.4f},-1,0,0\n')

    print(f"[INFO] Saved tracking results for {seq_name} to: {save_txt_path}")
    return results


if __name__ == '__main__':
    # Change this if your path is different
    root = r'D:\nptel_project\data\VisDrone2019-MOT'

    dataset = VisDroneMOTDataset(root, split='val')
    print("[INFO] Number of sequences in val:", len(dataset))

    # Take first sequence
    seq_index = 0
    seq = dataset[seq_index]
    seq_name = dataset.seq_names[seq_index]
    print("[INFO] Tracking sequence:", seq_name)

    # YOLOv8n (downloaded automatically first time)
    model, conf = create_detector('yolov8n.pt', conf=0.3)

    save_path = fr'D:\nptel_project\runs\deepsort\{seq_name}.txt'
    vis_out_dir = fr'D:\nptel_project\runs\deepsort\{seq_name}_vis'

    run_tracking_on_sequence(
        seq,
        seq_name,
        model,
        conf,
        save_txt_path=save_path,
        vis=True,
        vis_out_dir=vis_out_dir
    )
