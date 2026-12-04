import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

class ConvBNReLU(nn.Module):
    def __init__(self,ic,oc,k=3):
        super().__init__()
        self.b=nn.Sequential(nn.Conv2d(ic,oc,k,padding=k//2,bias=False),nn.BatchNorm2d(oc),nn.ReLU(True),
                              nn.Conv2d(oc,oc,k,padding=k//2,bias=False),nn.BatchNorm2d(oc),nn.ReLU(True))
    def forward(self,x): return self.b(x)

class DecoderBlock(nn.Module):
    def __init__(self,ic,sc,oc):
        super().__init__()
        self.up=nn.ConvTranspose2d(ic,ic//2,2,stride=2)
        self.conv=ConvBNReLU(ic//2+sc,oc)
    def forward(self,x,skip):
        x=self.up(x)
        if x.shape!=skip.shape: x=F.interpolate(x,size=skip.shape[2:],mode="bilinear",align_corners=False)
        return self.conv(torch.cat([x,skip],dim=1))

class DentalUNet(nn.Module):
    def __init__(self,num_classes=15,pretrained=True):
        super().__init__()
        self.num_classes=num_classes
        bb=efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT if pretrained else None)
        f=bb.features
        # Encoder stages (EfficientNet-B4 output for a 512x512 input):
        #   enc1 -> 24ch @1/2, enc2 -> 32ch @1/4, enc3 -> 56ch @1/8, enc4 -> 160ch @1/16
        self.enc1=f[:2]; self.enc2=f[2]; self.enc3=f[3]; self.enc4=f[4:6]
        # Bottleneck: remaining stages -> 1792ch @1/32, projected to 512ch
        self.bottleneck=nn.Sequential(f[6:9],nn.Conv2d(1792,512,1))
        self.dec4=DecoderBlock(512,160,256); self.dec3=DecoderBlock(256,56,128)
        self.dec2=DecoderBlock(128,32,64);  self.dec1=DecoderBlock(64,24,32)
        self.final_up=nn.ConvTranspose2d(32,32,2,stride=2)
        self.head=nn.Sequential(ConvBNReLU(32,32),nn.Conv2d(32,num_classes,1))
        self.aux_head=nn.Conv2d(256,num_classes,1)
    def forward(self,x):
        e1=self.enc1(x);e2=self.enc2(e1);e3=self.enc3(e2);e4=self.enc4(e3)
        b=self.bottleneck(e4)
        d4=self.dec4(b,e4);d3=self.dec3(d4,e3);d2=self.dec2(d3,e2);d1=self.dec1(d2,e1)
        logits=self.head(self.final_up(d1))
        aux=F.interpolate(self.aux_head(d4),size=x.shape[2:],mode="bilinear",align_corners=False)
        return {"logits":logits,"aux":aux}
    def predict(self,x): return torch.softmax(self.forward(x)["logits"],dim=1)
