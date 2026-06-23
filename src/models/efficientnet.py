import torch, torch.nn as nn
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
class DentalEfficientNet(nn.Module):
    def __init__(self,num_classes=15,pretrained=True,dropout=0.3):
        super().__init__()
        self.backbone=efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT if pretrained else None)
        in_f=self.backbone.classifier[1].in_features
        self.backbone.classifier=nn.Sequential(nn.Dropout(dropout),nn.Linear(in_f,512),nn.GELU(),
                                               nn.Dropout(dropout/2),nn.Linear(512,num_classes))
    def forward(self,x): return self.backbone(x)
    def predict_proba(self,x): return torch.sigmoid(self.forward(x))
