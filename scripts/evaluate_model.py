#!/usr/bin/env python3
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse,torch,yaml,numpy as np
from torch.utils.data import DataLoader
from src.data.dataset import DentalSegmentationDataset
from src.models.unet import DentalUNet
from src.evaluation.metrics import DentalMetricsCalculator
from src.utils.dental_constants import CLASS_NAMES
def evaluate(config,checkpoint):
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=DentalUNet(num_classes=config["num_classes"],pretrained=False)
    ckpt=torch.load(checkpoint,map_location=device)
    model.load_state_dict(ckpt["model_state_dict"]); model.to(device).eval()
    ds=DentalSegmentationDataset("data/splits/test.csv","data/processed/images/","data/processed/masks/",split="val",num_classes=config["num_classes"])
    loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=2)
    calc=DentalMetricsCalculator(config["num_classes"],CLASS_NAMES)
    ap,at=[],[]
    with torch.no_grad():
        for batch in loader:
            out=model(batch["image"].to(device))
            ap.append(torch.argmax(out["logits"],dim=1).cpu().numpy().ravel())
            at.append(batch["mask"].numpy().ravel())
    pf,tf=np.concatenate(ap),np.concatenate(at)
    iou=calc.compute_mean_iou(pf,tf); df=calc.compute_classification_metrics(tf,pf)
    print(f"mIoU: {iou['mIoU']:.4f}"); print(df.to_string(index=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/unet_config.yaml")
    p.add_argument("--checkpoint",default="checkpoints/unet/best_model.pth")
    a=p.parse_args()
    with open(a.config) as f: config=yaml.safe_load(f)
    evaluate(config,a.checkpoint)
