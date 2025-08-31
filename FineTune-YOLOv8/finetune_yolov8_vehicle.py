from ultralytics import YOLO
from PIL import Image

model = YOLO('yolov8m.pt')

dataset_config = './vehicle.yaml'

model.train(
    data=dataset_config,
    epochs=100,         
    imgsz=512,          
    batch=8,          
    device='cuda',
    lr0=0.001,           
    lrf=0.1,
    optimizer='SGD',
    workers=4,          
    augment=True,
    val=True
)


model.val()