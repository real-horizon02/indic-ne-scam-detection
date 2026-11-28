#!/usr/bin/env python
"""Quick data inspection script."""
import pandas as pd
import numpy as np

df = pd.read_parquet('data/processed/dedup.parquet')

print('=== Fraud families and their categories ===')
fraud_df = df[df['label']=='fraud']
fraud_fam_cats = fraud_df.groupby('family_id')['category'].first()
print(fraud_fam_cats)
print()
print('=== Fraud family sizes ===')
print(fraud_df.groupby('family_id').size().sort_values(ascending=False))
print()
print('=== Legit family sizes ===')
legit_df = df[df['label']=='legit']
print(legit_df.groupby('family_id').size().sort_values(ascending=False))
print()

# Check val splits
for rep in range(3):
    for fold in range(5):
        val_col = f'val_r{rep}_f{fold}'
        fold_col = f'fold_r{rep}'
        val_data = df[(df[fold_col] != fold) & (df[val_col] == 1)]
        fraud_in_val = val_data[val_data['label']=='fraud']['family_id'].nunique()
        legit_in_val = val_data[val_data['label']=='legit']['family_id'].nunique()
        print(f'  Val r{rep}_f{fold}: {len(val_data)} rows, fraud_fams={fraud_in_val}, legit_fams={legit_in_val}')

