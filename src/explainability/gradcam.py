import cv2, torch, torch.nn as nn, numpy as np
from typing import Optional, Tuple

class GradCAM:
    def __init__(self,model,target_layer):
        self.model=model; self.gradients=None; self.activations=None
        self._hooks=[
            target_layer.register_forward_hook(lambda m,i,o: setattr(self,"activations",o.detach())),
            target_layer.register_backward_hook(lambda m,gi,go: setattr(self,"gradients",go[0].detach())),
        ]
    def generate(self,tensor,target_class,target_size=(512,512)):
        self.model.eval(); tensor=tensor.requires_grad_(True)
        out=self.model(tensor); logits=out["logits"] if isinstance(out,dict) else out
        self.model.zero_grad(); logits[:,target_class].sum().backward()
        cam=torch.relu((self.gradients.mean(dim=(2,3),keepdim=True)*self.activations).sum(dim=1)).squeeze().cpu().numpy()
        cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        return cv2.resize(cam,target_size)
    def overlay_on_image(self,image,cam,alpha=0.4):
        if len(image.shape)==2: image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        heatmap=cv2.applyColorMap((cam*255).astype(np.uint8),cv2.COLORMAP_JET)
        return cv2.addWeighted(image,1-alpha,heatmap,alpha,0)
    def cleanup(self):
        for h in self._hooks: h.remove()

class DentalExplainer:
    def __init__(self,model,model_type="unet"):
        self.model=model
        layer=(model.enc4[-1] if hasattr(model,"enc4") else list(model.backbone.features.children())[-1])
        self.gradcam=GradCAM(model,layer)
    def explain(self,tensor,original_image,target_class,class_name):
        cam=self.gradcam.generate(tensor,target_class,target_size=original_image.shape[:2][::-1])
        overlay=self.gradcam.overlay_on_image(original_image,cam)
        with torch.no_grad():
            out=self.model(tensor); logits=out["logits"] if isinstance(out,dict) else out
            conf=float(torch.softmax(logits,dim=1)[0,target_class])
        h,w=cam.shape; py,px=np.unravel_index(cam.argmax(),cam.shape)
        v="upper" if py<h/2 else "lower"
        hp="left" if px<w/3 else ("right" if px>2*w/3 else "central")
        region=f"{v}-{hp}"
        return {"class_name":class_name,"confidence":conf,"cam_heatmap":cam,
                "overlay_image":overlay,"focus_description":region,
                "summary":f"Detected '{class_name}' with {conf:.1%} confidence in {region} region."}
