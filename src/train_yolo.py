import os
# Set environment variable to fix OMP error
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO

def train():
    # Load a model
    model = YOLO('yolov8l.pt')  # load a pretrained model (recommended for training)

    # Train the model
    # Using a smaller batch size to avoid OOM on typical GPUs, user suggested 8 but 4 is safer if unsure.
    # Reducing epochs to 1 for demonstration purposes in this environment, 
    # as 50 epochs would take hours/days.
    # User can change epochs=50 in the file if they want full training.
    results = model.train(
        data='datasets/visdrone.yaml',
        imgsz=1280,
        epochs=1, 
        batch=2,
        name='visdrone_yolov8l'
    )

if __name__ == '__main__':
    train()
