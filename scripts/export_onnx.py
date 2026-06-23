#!/usr/bin/env python3
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse,torch
from src.models.unet import DentalUNet
def export(checkpoint,output,image_size=512,num_classes=15):
    model=DentalUNet(num_classes=num_classes,pretrained=False)
    ckpt=torch.load(checkpoint,map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    dummy=torch.randn(1,3,image_size,image_size)
    torch.onnx.export(model,dummy,output,input_names=["image"],output_names=["logits","aux"],
        dynamic_axes={"image":{0:"batch"},"logits":{0:"batch"}},opset_version=17,do_constant_folding=True)
    print(f"Saved → {output}")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",default="models/unet_dental.onnx")
    p.add_argument("--image-size",type=int,default=512)
    a=p.parse_args(); export(a.checkpoint,a.output,a.image_size)
