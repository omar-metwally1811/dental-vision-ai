import cv2, numpy as np, torch
from pathlib import Path
from typing import Tuple
try:
    import pydicom; PYDICOM=True
except ImportError:
    PYDICOM=False

class DentalImagePreprocessor:
    def __init__(self, target_size=(512,512), xray_type="panoramic"):
        self.target_size = target_size
        self.xray_type   = xray_type

    def load_image(self, path):
        p = Path(path)
        if p.suffix.lower() == ".dcm": return self._load_dicom(p)
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: raise ValueError(f"Cannot load: {path}")
        return img

    def _load_dicom(self, p):
        if not PYDICOM: raise ImportError("pip install pydicom")
        ds = pydicom.dcmread(str(p))
        img = ds.pixel_array.astype(np.float32)
        if hasattr(ds,"WindowCenter") and hasattr(ds,"WindowWidth"):
            c,w = float(ds.WindowCenter), float(ds.WindowWidth)
            img = np.clip(img, c-w/2, c+w/2)
            img = ((img-(c-w/2))/w*255)
        else:
            img = (img-img.min())/(img.max()-img.min()+1e-8)*255
        return img.astype(np.uint8)

    def normalize_histogram(self, img):
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(img)

    def denoise(self, img, strength=7):
        return cv2.fastNlMeansDenoising(img, h=strength, templateWindowSize=7, searchWindowSize=21)

    def sharpen(self, img):
        return cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img,(0,0),2.0), -0.5, 0)

    def gamma_correction(self, img, gamma=1.2):
        table = np.array([(i/255.0)**(1/gamma)*255 for i in range(256)]).astype(np.uint8)
        return cv2.LUT(img, table)

    def remove_artifacts(self, img):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, k, iterations=1)

    def standardize_orientation(self, img):
        h,w = img.shape[:2]
        if img[:h//2,w//2:].mean() > img[:h//2,:w//2].mean():
            img = cv2.flip(img,1)
        return img

    def resize_with_padding(self, img, target):
        h,w = img.shape[:2]; th,tw = target
        scale = min(tw/w, th/h)
        nw,nh = int(w*scale), int(h*scale)
        resized = cv2.resize(img,(nw,nh), interpolation=cv2.INTER_LANCZOS4)
        canvas  = np.zeros((th,tw), dtype=np.uint8)
        pt,pl   = (th-nh)//2, (tw-nw)//2
        canvas[pt:pt+nh, pl:pl+nw] = resized
        return canvas

    def to_3channel(self, img):
        return np.stack([img,img,img], axis=-1)

    def normalize_tensor(self, img):
        img = img.astype(np.float32)/255.0
        img = (img - np.array([0.485,0.456,0.406])) / np.array([0.229,0.224,0.225])
        return torch.from_numpy(img.transpose(2,0,1)).float()

    def full_pipeline(self, path, enhance=True):
        img = self.load_image(path)
        if enhance:
            img = self.denoise(img)
            img = self.normalize_histogram(img)
            img = self.sharpen(img)
            img = self.gamma_correction(img)
        if self.xray_type == "panoramic": img = self.standardize_orientation(img)
        img = self.remove_artifacts(img)
        img = self.resize_with_padding(img, self.target_size)
        return self.normalize_tensor(self.to_3channel(img)), img.copy()
