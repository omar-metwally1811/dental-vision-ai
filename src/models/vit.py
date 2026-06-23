import torch, torch.nn as nn
from typing import Dict
try:
    from transformers import ViTModel, ViTConfig; TR=True
except ImportError:
    TR=False
class DentalViT(nn.Module):
    def __init__(self,num_classes=15,pretrained=True,dropout=0.3):
        super().__init__()
        if not TR: raise ImportError("pip install transformers")
        self.vit=ViTModel.from_pretrained("facebook/dinov2-base") if pretrained else \
                 ViTModel(ViTConfig(image_size=512,patch_size=16,num_channels=3,
                                   hidden_size=768,num_attention_heads=12,num_hidden_layers=12))
        hs=self.vit.config.hidden_size
        self.pool=nn.Sequential(nn.Linear(hs,512),nn.GELU(),nn.Dropout(dropout))
        self.classifier=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Dropout(dropout),nn.Linear(256,num_classes))
    def forward(self,x)->Dict:
        out=self.vit(pixel_values=x,output_attentions=True)
        return {"pathology_logits":self.classifier(self.pool(out.last_hidden_state[:,0])),
                "attention_maps":out.attentions}
    def get_attention_maps(self,x):
        with torch.no_grad(): out=self.vit(pixel_values=x,output_attentions=True)
        return out.attentions[-1].mean(dim=1)[:,0,1:]
