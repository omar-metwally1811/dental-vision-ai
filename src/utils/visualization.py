import cv2, numpy as np
from typing import List, Dict
COLORS = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(255,0,255),(0,255,255),
          (128,0,0),(0,128,0),(0,0,128),(128,128,0),(128,0,128),(0,128,128),
          (255,128,0),(0,255,128),(128,0,255)]

def draw_detections(image: np.ndarray, detections: List[Dict]) -> np.ndarray:
    img = cv2.cvtColor(image.copy(), cv2.COLOR_GRAY2BGR) if len(image.shape)==2 else image.copy()
    for det in detections:
        x1,y1,x2,y2 = [int(v) for v in det["bbox_xyxy"]]
        color = COLORS[det.get("class_id",0) % len(COLORS)]
        label = f"T{det['tooth_number']} {det['class_name']} {det['confidence']:.2f}" \
                if det.get("tooth_number") else f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
        (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
        cv2.rectangle(img,(x1,y1-th-4),(x1+tw,y1),color,-1)
        cv2.putText(img,label,(x1,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    return img

def draw_segmentation_mask(image: np.ndarray, mask: np.ndarray, alpha=0.4) -> np.ndarray:
    img = cv2.cvtColor(image.copy(), cv2.COLOR_GRAY2BGR) if len(image.shape)==2 else image.copy()
    overlay = img.copy()
    for i, color in enumerate(COLORS): overlay[mask==i] = color
    return cv2.addWeighted(img, 1-alpha, overlay, alpha, 0)
