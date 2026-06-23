import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms(image_size=512, task="segmentation"):
    bbox_params = A.BboxParams(format="yolo", label_fields=["class_labels"],
                               min_area=100, min_visibility=0.3) if task=="detection" else None
    T = [
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=5,
                           border_mode=cv2.BORDER_CONSTANT, p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.7),
        A.GaussianBlur(blur_limit=(3,5), p=0.3),
        A.GaussNoise(var_limit=(5.0,20.0), p=0.4),
        A.RandomGamma(gamma_limit=(80,120), p=0.4),
        A.Sharpen(alpha=(0.1,0.3), lightness=(0.9,1.1), p=0.3),
        A.ElasticTransform(alpha=50, sigma=5, p=0.2),
        A.CoarseDropout(max_holes=4, max_height=20, max_width=20, fill_value=0, p=0.2),
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2(),
    ]
    return A.Compose(T, bbox_params=bbox_params) if bbox_params else A.Compose(T)

def get_val_transforms(image_size=512):
    return A.Compose([A.Resize(image_size,image_size),
                      A.Normalize(mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225)),
                      ToTensorV2()])
