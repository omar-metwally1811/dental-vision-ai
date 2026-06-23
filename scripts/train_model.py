#!/usr/bin/env python3
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse,logging,yaml,torch
from torch.utils.data import DataLoader
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")

def train_unet(config):
    from src.data.dataset import DentalSegmentationDataset
    from src.models.unet import DentalUNet
    from src.training.trainer import DentalTrainer,build_optimizer,build_scheduler
    from src.training.losses import HybridSegLoss
    train_ds=DentalSegmentationDataset("data/splits/train.csv","data/processed/images/","data/processed/masks/",split="train",num_classes=config["num_classes"])
    val_ds  =DentalSegmentationDataset("data/splits/val.csv",  "data/processed/images/","data/processed/masks/",split="val",  num_classes=config["num_classes"])
    train_loader=DataLoader(train_ds,batch_size=config["batch_size"],shuffle=True, num_workers=config.get("num_workers",4),pin_memory=True)
    val_loader  =DataLoader(val_ds,  batch_size=config["batch_size"],shuffle=False,num_workers=2)
    model=DentalUNet(num_classes=config["num_classes"],pretrained=True)
    criterion=HybridSegLoss(num_classes=config["num_classes"])
    optimizer=build_optimizer(model,config)
    scheduler=build_scheduler(optimizer,config,len(train_loader))
    device=config.get("device","auto")
    if device=="auto": device="cuda" if torch.cuda.is_available() else "cpu"
    DentalTrainer(model,train_loader,val_loader,criterion,optimizer,scheduler,config,device).fit(
        config["epochs"],config.get("checkpoint_dir","checkpoints/unet/"))

def train_yolo(config):
    from src.models.yolov11 import DentalYOLOv11
    DentalYOLOv11(model_path=config.get("model","yolov11x.pt")).train(
        "configs/dental_dataset.yaml",project=config.get("project","runs/dental"),name=config.get("run_name","yolov11"))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["unet","yolo"],default="unet")
    p.add_argument("--config",required=True)
    a=p.parse_args()
    with open(a.config) as f: config=yaml.safe_load(f)
    (train_unet if a.model=="unet" else train_yolo)(config)
