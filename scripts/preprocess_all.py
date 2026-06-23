#!/usr/bin/env python3
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path; from tqdm import tqdm; import cv2
from src.data.preprocessing import DentalImagePreprocessor
RAW=Path("data/raw/"); OUT=Path("data/processed/images/"); OUT.mkdir(parents=True,exist_ok=True)
for xt in ["panoramic","periapical","bitewing"]:
    src=RAW/xt
    if not src.exists(): print(f"Skip {xt} (no data)"); continue
    prep=DentalImagePreprocessor(xray_type=xt)
    imgs=list(src.glob("*.png"))+list(src.glob("*.jpg"))+list(src.glob("*.dcm"))
    print(f"Processing {len(imgs)} {xt} images…")
    for p in tqdm(imgs):
        try:
            _,original=prep.full_pipeline(str(p))
            cv2.imwrite(str(OUT/f"{xt}_{p.stem}.png"),original)
        except Exception as e: print(f"  ✗ {p.name}: {e}")
print("Done ✓")
