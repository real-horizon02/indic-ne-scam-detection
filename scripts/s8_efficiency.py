#!/usr/bin/env python
"""
S8 — Efficiency:
msg/s, ms/msg, and peak VRAM at batch 1 and 256 (50 warm-up batches) for trained models;
parameter or feature counts.
Run: python scripts/s8_efficiency.py
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch

from src.config import TABLES_DIR
from src.models_classical import FormatXGB, LRModel, TfidfXGB
from src.models_cnn import CharCNNModel

os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
sample_texts = df["text_normalized"].tolist()

def benchmark_inference(predict_fn, texts, batch_size, n_warmup=20, n_bench=50):
    # Prepare batches
    batches = []
    for i in range(0, min(len(texts), (n_warmup + n_bench) * batch_size), batch_size):
        b = texts[i:i+batch_size]
        if len(b) == batch_size:
            batches.append(b)
    
    if len(batches) < n_warmup + 5:
        # duplicate to have enough batches
        batches = (batches * ((n_warmup + n_bench) // max(1, len(batches)) + 2))[:n_warmup + n_bench]

    # Warmup
    for i in range(min(n_warmup, len(batches))):
        predict_fn(batches[i])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Benchmark
    bench_batches = batches[n_warmup:n_warmup+n_bench]
    t0 = time.perf_counter()
    for b in bench_batches:
        predict_fn(b)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    else:
        peak_vram_mb = 0.0
    elapsed = time.perf_counter() - t0

    total_msgs = len(bench_batches) * batch_size
    msg_per_sec = total_msgs / elapsed
    ms_per_msg = (elapsed / total_msgs) * 1000.0

    return {
        "batch_size": batch_size,
        "msg_per_sec": msg_per_sec,
        "ms_per_msg": ms_per_msg,
        "peak_vram_mb": peak_vram_mb
    }

models = {
    "lr": LRModel(seed=42),
    "tfidf_xgb": TfidfXGB(seed=42),
    "format_xgb": FormatXGB(seed=42),
    "char_cnn": CharCNNModel(seed=42),
}

# Quick fit on 1000 samples for benchmarking
train_sub = df.sample(n=min(2000, len(df)), random_state=42)
y_sub = train_sub["label_binary"].values
texts_sub = train_sub["text_normalized"].tolist()

records = []
for name, model in models.items():
    print(f"Benchmarking {name} ...")
    model.fit(texts_sub, y_sub, texts_sub[:100], y_sub[:100])
    
    # Param / feature count
    if hasattr(model, "pipeline") and model.pipeline is not None:
        n_params = len(model.pipeline.named_steps["tfidf"].get_feature_names_out())
    elif hasattr(model, "clf") and hasattr(model.clf, "n_features_in_"):
        n_params = model.clf.n_features_in_
    elif hasattr(model, "model") and isinstance(model.model, torch.nn.Module):
        n_params = sum(p.numel() for p in model.model.parameters())
    else:
        n_params = np.nan

    for bs in [1, 256]:
        res = benchmark_inference(model.predict, sample_texts, batch_size=bs)
        res.update({"model": name, "num_params_or_features": n_params})
        records.append(res)
        print(f"  BS={bs}: {res['msg_per_sec']:.1f} msg/s | {res['ms_per_msg']:.3f} ms/msg | VRAM: {res['peak_vram_mb']:.1f} MB")

df_eff = pd.DataFrame(records)
df_eff.to_csv(os.path.join(TABLES_DIR, "s8_efficiency.csv"), index=False)
print("\n=== Efficiency Benchmark Table ===")
print(df_eff.to_string(index=False))

print("\n[DONE] S8 complete.")
