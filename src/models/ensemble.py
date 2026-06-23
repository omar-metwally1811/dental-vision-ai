import torch, torch.nn as nn
class DentalEnsemble(nn.Module):
    def __init__(self,models,weights=None):
        super().__init__()
        self.models=nn.ModuleList(models)
        self.weights=weights or [1.0/len(models)]*len(models)
    @torch.no_grad()
    def forward(self,x):
        outs=[]
        for m,w in zip(self.models,self.weights):
            o=m(x); logits=o["logits"] if isinstance(o,dict) else o
            outs.append(torch.softmax(logits,dim=1)*w)
        return torch.stack(outs).sum(dim=0)
