from typing import Dict, List
try:
    from ultralytics import YOLO; UL=True
except ImportError:
    UL=False

class DentalYOLOv11:
    def __init__(self,model_path="yolov11x.pt",device="auto"):
        if not UL: raise ImportError("pip install ultralytics")
        self.device=device; self.model=YOLO(model_path)
    def train(self,data_yaml,project="runs/dental",name="yolov11_dental"):
        self.model.train(data=data_yaml,epochs=150,imgsz=640,batch=16,
                         project=project,name=name,device=self.device,
                         patience=20,save=True,amp=True,hsv_s=0.0,mosaic=0.5,degrees=5.0)
    def predict(self,image_path,conf_threshold=0.25,iou_threshold=0.45):
        r=self.model.predict(source=image_path,conf=conf_threshold,iou=iou_threshold,device=self.device)
        return [{"bbox_xyxy":r[0].boxes.xyxy[i].cpu().numpy().tolist(),
                 "confidence":float(r[0].boxes.conf[i]),
                 "class_id":int(r[0].boxes.cls[i]),
                 "class_name":r[0].names[int(r[0].boxes.cls[i])]} for i in range(len(r[0].boxes))]
