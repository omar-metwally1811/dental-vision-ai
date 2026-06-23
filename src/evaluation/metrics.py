import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from typing import List, Dict, Optional

class DentalMetricsCalculator:
    def __init__(self,num_classes=15,class_names=None):
        self.num_classes=num_classes
        self.class_names=class_names or [str(i) for i in range(num_classes)]
    def compute_iou(self,pred,target,cls):
        return ((pred==cls)&(target==cls)).sum()/(((pred==cls)|(target==cls)).sum()+1e-8)
    def compute_mean_iou(self,pred,target):
        d={self.class_names[c]:self.compute_iou(pred,target,c) for c in range(self.num_classes)}
        d["mIoU"]=float(np.mean(list(d.values()))); return d
    def compute_dice(self,pred,target):
        d={}
        for c in range(self.num_classes):
            p,t=(pred==c).astype(float),(target==c).astype(float)
            d[self.class_names[c]]=(2*(p*t).sum())/(p.sum()+t.sum()+1e-8)
        d["mDice"]=float(np.mean(list(d.values()))); return d
    def compute_classification_metrics(self,y_true,y_pred,y_prob=None):
        rows=[]
        for c,name in enumerate(self.class_names):
            tp=((y_true==c)&(y_pred==c)).sum(); fp=((y_true!=c)&(y_pred==c)).sum()
            fn=((y_true==c)&(y_pred!=c)).sum()
            pr=tp/(tp+fp+1e-8); rc=tp/(tp+fn+1e-8); f1=2*pr*rc/(pr+rc+1e-8)
            row={"Class":name,"Precision":round(pr,4),"Recall":round(rc,4),"F1":round(f1,4)}
            if y_prob is not None:
                try: row["AUC-ROC"]=round(roc_auc_score((y_true==c).astype(int),y_prob[:,c]),4)
                except: row["AUC-ROC"]=float("nan")
            rows.append(row)
        df=pd.DataFrame(rows)
        macro=df.mean(numeric_only=True).to_dict(); macro["Class"]="MACRO_AVG"
        return pd.concat([df,pd.DataFrame([macro])],ignore_index=True)
    def _box_iou(self,b1,b2):
        xi1,yi1=max(b1[0],b2[0]),max(b1[1],b2[1])
        xi2,yi2=min(b1[2],b2[2]),min(b1[3],b2[3])
        inter=max(0,xi2-xi1)*max(0,yi2-yi1)
        return inter/((b1[2]-b1[0])*(b1[3]-b1[1])+(b2[2]-b2[0])*(b2[3]-b2[1])-inter+1e-8)
    def compute_map(self,predictions,ground_truths):
        aps=[]
        for c in range(self.num_classes):
            tp_list,n_gt=[],0
            for preds,gts in zip(predictions,ground_truths):
                cp=sorted([p for p in preds if p["class_id"]==c],key=lambda x:x["confidence"],reverse=True)
                cg=[g for g in gts if g["class_id"]==c]; n_gt+=len(cg); matched=[False]*len(cg)
                for pred in cp:
                    bi,bv=-1,0
                    for i,gt in enumerate(cg):
                        if not matched[i]:
                            iou=self._box_iou(pred["bbox_xyxy"],gt["bbox_xyxy"])
                            if iou>bv: bv,bi=iou,i
                    tp_list.append(1 if bv>=0.5 and bi>=0 else 0)
                    if bv>=0.5 and bi>=0: matched[bi]=True
            if n_gt==0: aps.append(0.0); continue
            tc=np.cumsum(tp_list); fc=np.cumsum([1-t for t in tp_list])
            aps.append(float(np.trapz(tc/(tc+fc+1e-8),tc/n_gt)))
        return {"mAP@50":float(np.mean(aps)),"per_class_AP":dict(zip(self.class_names,aps))}
