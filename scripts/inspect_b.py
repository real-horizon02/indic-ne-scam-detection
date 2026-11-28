import sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
df_dedup = pd.read_parquet('data/processed/dedup.parquet')
print('=== B1: FAMILIES ===')
print('Total families in dedup:', df_dedup['family_id'].nunique())
fraud_fams = df_dedup[df_dedup['label'] == 'fraud']['family_id'].unique()
legit_fams = df_dedup[df_dedup['label'] == 'legit']['family_id'].unique()
print('Fraud families count:', len(fraud_fams))
print('Legit families count:', len(legit_fams))
overlap = set(fraud_fams) & set(legit_fams)
print('Overlap between fraud and legit families:', len(overlap))

print('\n=== B2: FOLD SIZES ACROSS 3 REPEATS ===')
for rep in range(3):
    fold_col = f'fold_r{rep}'
    counts = df_dedup[fold_col].value_counts().sort_index().to_dict()
    print(f'Repeat {rep} fold test sizes: {counts}')

print('\n=== B3: INNER VALIDATION SET (15% OF FAMILIES) ===')
zero_fraud_folds = []
for rep in range(3):
    for fold in range(5):
        val_col = f'val_r{rep}_f{fold}'
        val_df = df_dedup[df_dedup[val_col] == 1]
        n_fraud_rows = (val_df['label'] == 'fraud').sum()
        n_legit_rows = (val_df['label'] == 'legit').sum()
        f_fraud_fams = val_df[val_df['label'] == 'fraud']['family_id'].nunique()
        f_legit_fams = val_df[val_df['label'] == 'legit']['family_id'].nunique()
        tot_fams = val_df['family_id'].nunique()
        if f_fraud_fams == 0:
            zero_fraud_folds.append(f'r{rep}_f{fold}')
        print(f'rep {rep} fold {fold}: val_rows={len(val_df)} (fraud={n_fraud_rows}, legit={n_legit_rows}), val_fams={tot_fams} (fraud_fams={f_fraud_fams}, legit_fams={f_legit_fams})')
print('Folds with zero fraud families in validation set:', zero_fraud_folds)

