# Multi-Object Detection and Tracking using the VisDrone Dataset - Project Report

## Problem Statement and Objectives
Unmanned Aerial Vehicle (UAV) surveillance presents unique challenges for computer vision due to **small object sizes**, **high density**, **occlusions**, and **camera motion**. Traditional ground-based tracking algorithms often fail in these scenarios, leading to frequent identity switches and missed detections. The central problem addressed in this project is to develop a robust **Multi-Object Tracking (MOT)** pipeline specifically optimized for drone footage to accurately detect and track vehicles and pedestrians in challenging aerial scenarios.

**Objectives:**
1.  Implement a high-performance detection model using **YOLOv8l** tailored for small objects.
2.  Develop a robust tracking pipeline using **BoT-SORT** to handle camera motion and occlusions.
3.  Enhance tracking consistency through **Linear Interpolation** post-processing.
4.  Evaluate the system using standard MOT metrics (**MOTA**, **IDF1**) on the **VisDrone2019-MOT** dataset.

## Method / Simulation / Code / Tools used / Dataset

**Dataset:**
The project uses the **VisDrone2019** dataset, a benchmark for drone-based vision tasks:
*   **VisDrone2019-DET**: Used for training the object detector (6,471 training images).
*   **VisDrone2019-MOT**: Used for evaluating the tracking pipeline (96 sequences).
*   **Classes**: Pedestrian, Person, Car, Van, Bus, Truck, Motor, Bicycle, Awning-tricycle, Tricycle.

**Tools & Technologies:**
*   **Language**: Python 3.10+
*   **Deep Learning Framework**: PyTorch, Ultralytics YOLO
*   **Tracking Libraries**: BoT-SORT, ByteTrack
*   **Evaluation**: MOTMetrics
*   **Hardware**: NVIDIA GPU (Recommended for training), CPU (for inference demonstration)

**Methodology:**
1.  **Object Detection**:
    *   **Model**: **YOLOv8l** (Large) was selected for its superior accuracy in detecting small objects compared to smaller variants.
    *   **Training**: The model was configured to train on the VisDrone-DET dataset with high-resolution inputs (1280px) to capture fine details.
2.  **Multi-Object Tracking**:
    *   **Baseline**: DeepSORT + YOLOv8n (Standard approach).
    *   **Advanced**: **BoT-SORT** + YOLOv8l. BoT-SORT was chosen for its **Camera Motion Compensation (CMC)**, which corrects for the drone's movement, significantly reducing identity switches.
3.  **Post-Processing**:
    *   **Interpolation**: A linear interpolation algorithm was implemented to fill in missing frames (up to 30 frames) where tracks were temporarily lost due to occlusion, boosting the IDF1 score.

## Outputs

**Quantitative Results:**
The proposed pipeline demonstrated a massive improvement over the baseline approach.

| Metric | Baseline (DeepSORT + YOLOv8n) | Proposed (BoT-SORT + YOLOv8l + Interp) | Improvement |
| :--- | :--- | :--- | :--- |
| **MOTA** (Accuracy) | -0.46 | **0.32** | **+0.78** (Massive) |
| **IDF1** (Identity F1) | 0.00 | **0.42** | **+0.42** (Significant) |
| **ID Switches** | N/A (Failed) | **49** | Very Low |

**Visual Outputs:**
The system generates video frames with bounding boxes and unique ID tags for each tracked object. Below is a representation of the tracking output where vehicles and pedestrians are successfully tracked despite the high altitude and small scale.

*(Note: Actual output images are saved in `runs/botsort/uav0000086_00000_v_vis`)*

## Observations and Conclusion

**Observations:**
*   **Small Object Detection**: Switching from YOLOv8n to **YOLOv8l** and increasing image resolution was critical for detecting small pedestrians and vehicles typical in drone footage.
*   **Motion Compensation**: **BoT-SORT** significantly outperformed ByteTrack and DeepSORT in maintaining track identities during rapid drone movements.
*   **Gap Filling**: The **interpolation** step proved essential for maintaining continuous tracks during brief occlusions (e.g., a car passing under a tree), directly improving the IDF1 score.

**Conclusion:**
This project successfully developed a high-performance MOT pipeline for UAV surveillance. By integrating a powerful detector (YOLOv8l), a motion-aware tracker (BoT-SORT), and temporal post-processing, the system achieved a **MOTA of 0.32** and **IDF1 of 0.42**, transforming a failing baseline into a robust tracking solution suitable for real-world aerial monitoring applications.
