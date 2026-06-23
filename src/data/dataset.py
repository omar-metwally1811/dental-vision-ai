import json, cv2, torch, numpy as np, pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from src.data.preprocessing import DentalImagePreprocessor
from src.data.augmentation import get_train_transforms, get_val_transforms

class DentalSegmentationDataset(Dataset):
    def __init__(self, csv_path, img_dir, mask_dir, split="train", num_classes=15, image_size=512):
        self.df = pd.read_csv(csv_path)
        self.img_dir, self.mask_dir = Path(img_dir), Path(mask_dir)
        self.num_classes, self.image_size = num_classes, image_size
        self.preprocessor = DentalImagePreprocessor(target_size=(image_size,image_size))
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tensor, _ = self.preprocessor.full_pipeline(str(self.img_dir/row["image_filename"]))
        mask = cv2.imread(str(self.mask_dir/row["mask_filename"]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask,(self.image_size,self.image_size),interpolation=cv2.INTER_NEAREST)
        return {"image":tensor, "mask":torch.from_numpy(mask).long(), "image_id":row["image_id"]}

class DentalDetectionDataset(Dataset):
    def __init__(self, csv_path, img_dir, ann_dir, split="train", image_size=640):
        self.df = pd.read_csv(csv_path)
        self.img_dir, self.ann_dir = Path(img_dir), Path(ann_dir)
        self.preprocessor = DentalImagePreprocessor(target_size=(image_size,image_size))
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tensor, original = self.preprocessor.full_pipeline(str(self.img_dir/row["image_filename"]))
        with open(self.ann_dir/row["annotation_filename"]) as f: ann = json.load(f)
        boxes = [[d["bbox"][0],d["bbox"][1],d["bbox"][0]+d["bbox"][2],d["bbox"][1]+d["bbox"][3]]
                 for d in ann.get("detections",[])]
        labels= [d["category_id"] for d in ann.get("detections",[])]
        return {"image":tensor,"original":original,
                "boxes":torch.tensor(boxes,dtype=torch.float32),
                "labels":torch.tensor(labels,dtype=torch.long),
                "image_id":row["image_id"]}

def collate_detection_fn(batch):
    return {"images":torch.stack([b["image"] for b in batch]),
            "boxes":[b["boxes"] for b in batch],
            "labels":[b["labels"] for b in batch],
            "image_ids":[b["image_id"] for b in batch]}
