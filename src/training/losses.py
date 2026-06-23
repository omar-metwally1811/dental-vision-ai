import torch, torch.nn as nn, torch.nn.functional as F
class FocalLoss(nn.Module):
    def __init__(self,alpha=0.25,gamma=2.0,num_classes=15):
        super().__init__(); self.alpha=alpha; self.gamma=gamma
    def forward(self,logits,targets):
        ce=F.cross_entropy(logits,targets,reduction="none"); pt=torch.exp(-ce)
        return (self.alpha*(1-pt)**self.gamma*ce).mean()
class DiceLoss(nn.Module):
    def __init__(self,smooth=1.0,num_classes=15):
        super().__init__(); self.smooth=smooth; self.nc=num_classes
    def forward(self,logits,targets):
        p=torch.softmax(logits,dim=1)
        t=F.one_hot(targets,self.nc).permute(0,3,1,2).float()
        i=(p*t).sum(dim=(2,3)); u=p.sum(dim=(2,3))+t.sum(dim=(2,3))
        return 1-((2*i+self.smooth)/(u+self.smooth)).mean()
class HybridSegLoss(nn.Module):
    def __init__(self,focal_weight=0.5,dice_weight=0.5,aux_weight=0.4,num_classes=15):
        super().__init__()
        self.focal=FocalLoss(num_classes=num_classes); self.dice=DiceLoss(num_classes=num_classes)
        self.fw=focal_weight; self.dw=dice_weight; self.aw=aux_weight
    def forward(self,output,targets):
        main=self.fw*self.focal(output["logits"],targets)+self.dw*self.dice(output["logits"],targets)
        aux =self.fw*self.focal(output["aux"],targets)  +self.dw*self.dice(output["aux"],targets)
        return main+self.aw*aux
