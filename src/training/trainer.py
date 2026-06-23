import torch, torch.nn as nn, numpy as np, logging
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from typing import Dict, Optional
try:
    import mlflow, mlflow.pytorch; ML=True
except ImportError:
    ML=False

class DentalTrainer:
    def __init__(self,model,train_loader,val_loader,criterion,optimizer,scheduler,config,device="cuda"):
        self.model=model.to(device); self.train_loader=train_loader; self.val_loader=val_loader
        self.criterion=criterion; self.optimizer=optimizer; self.scheduler=scheduler
        self.config=config; self.device=device; self.scaler=GradScaler()
        self.best_val_loss=float("inf"); self.patience_counter=0
        self.logger=logging.getLogger("DentalTrainer")
        logging.basicConfig(level=logging.INFO,format="%(asctime)s %(name)s %(levelname)s %(message)s")

    def train_epoch(self):
        self.model.train(); total,steps=0.0,0
        for batch in self.train_loader:
            imgs=batch["image"].to(self.device); masks=batch["mask"].to(self.device)
            self.optimizer.zero_grad()
            with autocast(): loss=self.criterion(self.model(imgs),masks)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(),1.0)
            self.scaler.step(self.optimizer); self.scaler.update()
            total+=loss.item(); steps+=1
        return {"train_loss":total/steps}

    @torch.no_grad()
    def val_epoch(self):
        self.model.eval(); total,steps=0.0,0; preds_all,tgts_all=[],[]
        for batch in self.val_loader:
            imgs=batch["image"].to(self.device); masks=batch["mask"].to(self.device)
            with autocast(): out=self.model(imgs); loss=self.criterion(out,masks)
            total+=loss.item(); steps+=1
            preds_all.append(torch.argmax(out["logits"],dim=1).cpu().numpy())
            tgts_all.append(masks.cpu().numpy())
        pf=np.concatenate([p.ravel() for p in preds_all])
        tf=np.concatenate([t.ravel() for t in tgts_all])
        nc=self.config["num_classes"]
        ious=[((pf==c)&(tf==c)).sum()/max(((pf==c)|(tf==c)).sum(),1) for c in range(nc)]
        return {"val_loss":total/steps,"val_miou":float(np.mean(ious))}

    def fit(self,epochs,checkpoint_dir="checkpoints/"):
        Path(checkpoint_dir).mkdir(parents=True,exist_ok=True)
        ctx=mlflow.start_run(run_name=self.config.get("run_name","dental")) if ML else _Dummy()
        with ctx:
            if ML: mlflow.log_params(self.config)
            for epoch in range(1,epochs+1):
                tm=self.train_epoch(); vm=self.val_epoch()
                if self.scheduler:
                    self.scheduler.step(vm["val_loss"]) if isinstance(self.scheduler,
                        torch.optim.lr_scheduler.ReduceLROnPlateau) else self.scheduler.step()
                if ML: mlflow.log_metrics({**tm,**vm},step=epoch)
                self.logger.info(f"Epoch {epoch:03d} | loss={tm['train_loss']:.4f} | "
                                 f"val={vm['val_loss']:.4f} | mIoU={vm['val_miou']:.4f}")
                if vm["val_loss"]<self.best_val_loss:
                    self.best_val_loss=vm["val_loss"]; self.patience_counter=0
                    ckpt=Path(checkpoint_dir)/"best_model.pth"
                    torch.save({"epoch":epoch,"model_state_dict":self.model.state_dict(),
                                "optimizer_state_dict":self.optimizer.state_dict(),
                                "val_loss":vm["val_loss"],"val_miou":vm["val_miou"],
                                "config":self.config},ckpt)
                    self.logger.info(f"  ✓ Saved (mIoU={vm['val_miou']:.4f})")
                else:
                    self.patience_counter+=1
                if self.patience_counter>=self.config.get("patience",20):
                    self.logger.info(f"Early stopping at epoch {epoch}"); break

class _Dummy:
    def __enter__(self): return self
    def __exit__(self,*a): pass

def build_optimizer(model,config):
    enc,dec=[],[]
    for n,p in model.named_parameters():
        (enc if any(k in n for k in ("enc","vit","backbone")) else dec).append(p)
    return torch.optim.AdamW([{"params":enc,"lr":config["lr"]*config.get("encoder_lr_factor",0.1)},
                               {"params":dec,"lr":config["lr"]}],
                             weight_decay=config.get("weight_decay",1e-4))

def build_scheduler(optimizer,config,steps_per_epoch):
    warmup=torch.optim.lr_scheduler.LinearLR(optimizer,start_factor=0.1,end_factor=1.0,
               total_iters=config.get("warmup_epochs",5)*steps_per_epoch)
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
               T_max=config["epochs"]*steps_per_epoch,
               eta_min=config["lr"]*config.get("eta_min_factor",0.01))
    return torch.optim.lr_scheduler.SequentialLR(optimizer,[warmup,cosine],
               milestones=[config.get("warmup_epochs",5)*steps_per_epoch])
