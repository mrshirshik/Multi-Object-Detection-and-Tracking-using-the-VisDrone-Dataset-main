import os
import glob
import cv2
import numpy as np

class VisDroneSequence:
    """
    Represents a single VisDrone MOT sequence: frames + annotations.
    """
    def __init__(self, seq_dir, ann_path=None):
        self.seq_dir = seq_dir
        self.ann_path = ann_path

        # Load and sort all frame paths
        self.frame_paths = sorted(
            glob.glob(os.path.join(seq_dir, '*.jpg'))
        )

        # Load annotations if available
        self.annotations = {}
        if ann_path is not None and os.path.exists(ann_path):
            ann = np.loadtxt(ann_path, delimiter=',')
            if ann.ndim == 1:
                ann = ann[None, :]  # handle 1-line file

            for row in ann:
                frame_idx = int(row[0])  # 1-based frame index in VisDrone
                self.annotations.setdefault(frame_idx, []).append(row)

            # Convert lists to arrays
            for k in list(self.annotations.keys()):
                self.annotations[k] = np.vstack(self.annotations[k])

    def __len__(self):
        return len(self.frame_paths)

    def get_frame(self, idx):
        """
        idx: 0-based frame index
        Returns:
            img_bgr: np.ndarray (OpenCV BGR)
            gt: np.ndarray of annotation rows for this frame or None
        """
        img_path = self.frame_paths[idx]
        img = cv2.imread(img_path)

        frame_idx = idx + 1  # VisDrone is 1-based
        gt = self.annotations.get(frame_idx, None)
        return img, gt


class VisDroneMOTDataset:
    """
    High-level dataset for VisDrone2019-MOT (train/val).
    """
    def __init__(self, root, split='train'):
        """
        root: path to VisDrone2019-MOT folder
              e.g. D:/nptel_project/data/VisDrone2019-MOT
        split: 'train' or 'val'
        """
        self.root = root
        self.split = split

        self.split_dir = os.path.join(root, split)
        self.seq_root = os.path.join(self.split_dir, 'sequences')
        self.ann_root = os.path.join(self.split_dir, 'annotations')

        self.seq_names = sorted(os.listdir(self.seq_root))
        self.sequences = []

        for name in self.seq_names:
            seq_dir = os.path.join(self.seq_root, name)
            if not os.path.isdir(seq_dir):
                continue

            ann_path = os.path.join(self.ann_root, f'{name}.txt')
            if not os.path.exists(ann_path):
                ann_path = None

            self.sequences.append(
                VisDroneSequence(seq_dir, ann_path)
            )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]






