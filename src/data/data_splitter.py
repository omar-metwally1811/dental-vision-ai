import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

def create_stratified_split(df, output_dir="data/splits/", val_ratio=0.15, test_ratio=0.15, seed=42):
    np.random.seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    df["strat_key"] = df["study_type"]+"_"+df["primary_pathology"]
    sgkf = StratifiedGroupKFold(n_splits=int(1/test_ratio), shuffle=True, random_state=seed)
    tv_idx, te_idx = next(sgkf.split(df, df["strat_key"], groups=df["patient_id"]))
    tv_df, te_df = df.iloc[tv_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    sgkf2 = StratifiedGroupKFold(n_splits=int((1-test_ratio)/val_ratio), shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf2.split(tv_df, tv_df["strat_key"], groups=tv_df["patient_id"]))
    tr_df = tv_df.iloc[tr_idx].reset_index(drop=True)
    va_df = tv_df.iloc[va_idx].reset_index(drop=True)
    tr_df.to_csv(f"{output_dir}/train.csv", index=False)
    va_df.to_csv(f"{output_dir}/val.csv",   index=False)
    te_df.to_csv(f"{output_dir}/test.csv",  index=False)
    print(f"Train:{len(tr_df)} Val:{len(va_df)} Test:{len(te_df)}")
    return {"train":tr_df,"val":va_df,"test":te_df}
