import os
import numpy as np
import motmetrics as mm

def load_visdrone_mot_annotations(path):
    data = np.loadtxt(path, delimiter=',')
    if data.ndim == 1:
        data = data[None, :]

    frames = {}
    for row in data:
        frame_id = int(row[0])
        tid = int(row[1])
        x, y, w, h = row[2:6]

        if frame_id not in frames:
            frames[frame_id] = {'ids': [], 'boxes': []}

        frames[frame_id]['ids'].append(tid)
        frames[frame_id]['boxes'].append([x, y, w, h])

    for k in list(frames.keys()):
        frames[k]['ids'] = np.array(frames[k]['ids'], dtype=int)
        frames[k]['boxes'] = np.array(frames[k]['boxes'], dtype=float)

    return frames

def iou_distance_matrix(objs, hyps, max_iou=0.5):
    objs = np.asarray(objs, dtype=float)
    hyps = np.asarray(hyps, dtype=float)

    n = objs.shape[0]
    m = hyps.shape[0]

    if n == 0 or m == 0:
        return np.empty((n, m))

    a_x1 = objs[:, 0][:, None]
    a_y1 = objs[:, 1][:, None]
    a_x2 = (objs[:, 0] + objs[:, 2])[:, None]
    a_y2 = (objs[:, 1] + objs[:, 3])[:, None]

    b_x1 = hyps[:, 0][None, :]
    b_y1 = hyps[:, 1][None, :]
    b_x2 = (hyps[:, 0] + hyps[:, 2])[None, :]
    b_y2 = (hyps[:, 1] + hyps[:, 3])[None, :]

    inter_w = np.clip(np.minimum(a_x2, b_x2) - np.maximum(a_x1, b_x1), 0, None)
    inter_h = np.clip(np.minimum(a_y2, b_y2) - np.maximum(a_y1, b_y1), 0, None)
    inter_area = inter_w * inter_h

    area_a = objs[:, 2] * objs[:, 3]
    area_b = hyps[:, 2] * hyps[:, 3]

    union = area_a[:, None] + area_b[None, :] - inter_area
    iou = np.zeros((n, m), dtype=float)
    valid_union = union > 0
    iou[valid_union] = inter_area[valid_union] / union[valid_union]

    dist = np.full_like(iou, np.nan)
    mask = iou >= max_iou
    dist[mask] = 1.0 - iou[mask]
    return dist

def evaluate_sequence(gt_path, res_path, iou_threshold=0.5):
    gt_frames = load_visdrone_mot_annotations(gt_path)
    res_frames = load_visdrone_mot_annotations(res_path)

    acc = mm.MOTAccumulator(auto_id=True)

    all_frame_ids = sorted(set(gt_frames.keys()) | set(res_frames.keys()))

    for frame_id in all_frame_ids:
        gt = gt_frames.get(frame_id, {'ids': np.array([], int), 'boxes': np.zeros((0, 4))})
        hyp = res_frames.get(frame_id, {'ids': np.array([], int), 'boxes': np.zeros((0, 4))})

        gt_ids = gt['ids']
        gt_boxes = gt['boxes']
        hyp_ids = hyp['ids']
        hyp_boxes = hyp['boxes']

        if len(gt_boxes) == 0 and len(hyp_boxes) == 0:
            acc.update([], [], [])
            continue

        dists = iou_distance_matrix(gt_boxes, hyp_boxes, max_iou=iou_threshold)
        acc.update(gt_ids, hyp_ids, dists)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=['num_frames', 'mota', 'idf1', 'num_objects', 'num_switches'],
        name='VisDroneSeq'
    )
    print(summary)
    return summary

if __name__ == '__main__':
    base_root = r'D:\nptel_project'
    vis_root = os.path.join(base_root, 'data', 'VisDrone2019-MOT')
    runs_root = os.path.join(base_root, 'runs', 'botsort')

    seq_name = 'uav0000086_00000_v'

    gt_path = os.path.join(vis_root, 'val', 'annotations', f'{seq_name}.txt')
    # res_path = os.path.join(runs_root, f'{seq_name}.txt')
    res_path = os.path.join(runs_root, f'{seq_name}_interp.txt') # Evaluate interpolated results

    print("[INFO] GT path: ", gt_path)
    print("[INFO] Pred path: ", res_path)

    if not os.path.exists(gt_path):
        print("[ERROR] GT file not found:", gt_path)
    elif not os.path.exists(res_path):
        print("[ERROR] Prediction file not found:", res_path)
    else:
        evaluate_sequence(gt_path, res_path)
