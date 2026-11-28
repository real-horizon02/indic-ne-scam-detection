#!/usr/bin/env python
"""
Timing test: 1 fold of MuRIL, IndicBERT-v2, and XLM-R on the v2 partition.
Reports: training time, eval time, throughput (samples/sec), parameter count, and macro-F1.
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models_transformer import TransformerModel
from src.config import TEXT_COL, LABEL_COL
from src.evaluate import compute_metrics

data_path = os.path.join(ROOT, "data", "processed", "dedup_v2.parquet")
df = pd.read_parquet(data_path)

rep = 0
fold = 0
seed = 42

fold_col = f"fold_v2_r{rep}"
val_col  = f"val_v2_r{rep}_f{fold}"

test_mask  = df[fold_col] == fold
train_mask = (~test_mask) & (df[val_col] == 0)
val_mask   = (~test_mask) & (df[val_col] == 1)

train = df[train_mask]
val   = df[val_mask]
test  = df[test_mask]

texts_train = train[TEXT_COL].tolist()
texts_val   = val[TEXT_COL].tolist()
texts_test  = test[TEXT_COL].tolist()
y_train     = train[LABEL_COL].values
y_val       = val[LABEL_COL].values
y_test      = test[LABEL_COL].values

print(f"Dataset split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

models = ["indicbert", "muril", "xlmr"]
results = []

for m_name in models:
    print(f"\n{'='*50}\nTiming model: {m_name}\n{'='*50}")
    t0 = time.time()
    model = TransformerModel(m_name, seed=seed)
    
    # Measure fit time
    t_fit_start = time.time()
    model.fit(texts_train, y_train, texts_val, y_val, output_subdir=f"timing_{m_name}")
    fit_time = time.time() - t_fit_start
    
    # Measure inference time and throughput
    t_inf_start = time.time()
    y_prob = model.predict_proba(texts_test)
    inf_time = time.time() - t_inf_start
    y_pred = (y_prob >= 0.5).astype(int)
    
    total_time = time.time() - t0
    throughput = len(texts_test) / inf_time
    
    # Parameters
    param_count = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    
    metrics = compute_metrics(y_test, y_pred, y_prob)
    
    res = {
        "model": m_name,
        "params_total": param_count,
        "params_trainable": trainable_params,
        "fit_time_s": round(fit_time, 2),
        "inference_time_s": round(inf_time, 3),
        "throughput_samples_per_s": round(throughput, 1),
        "total_time_s": round(total_time, 2),
        "macro_f1": round(metrics["macro_f1"], 4),
        "roc_auc": round(metrics["roc_auc"], 4) if "roc_auc" in metrics else None,
        "fraud_recall": round(metrics["fraud_r"], 4) if "fraud_r" in metrics else None,
    }
    print(f"Results for {m_name}:")
    print(json.dumps(res, indent=2))
    results.append(res)

print("\n" + "="*70)
print("Summary of 1-fold timing:")
print(pd.DataFrame(results).to_string(index=False))

