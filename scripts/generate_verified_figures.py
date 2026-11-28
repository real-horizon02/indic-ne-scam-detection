import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Configure Matplotlib styling
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 9
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['figure.dpi'] = 300

# Color-blind safe palette (Okabe-Ito)
CB_BLUE    = '#0072B2'
CB_ORANGE  = '#D55E00'
CB_GREY    = '#7F7F7F'
CB_GREEN   = '#009E73'
CB_YELLOW  = '#E69F00'
CB_SKYBLUE = '#56B4E9'

OUT_FIG_DIR  = 'verified_context/figures'
OUT_DATA_DIR = 'verified_context/figures/data'
os.makedirs(OUT_FIG_DIR, exist_ok=True)
os.makedirs(OUT_DATA_DIR, exist_ok=True)

df_dedup = pd.read_parquet('data/processed/dedup.parquet')
fraud_dedup = df_dedup[df_dedup['label'] == 'fraud']
legit_dedup = df_dedup[df_dedup['label'] == 'legit']
n_f = len(fraud_dedup)
n_l = len(legit_dedup)

# ─────────────────────────────────────────────────────────────────────────────
# F1: fig_placeholders
# ─────────────────────────────────────────────────────────────────────────────
print("Generating F1: fig_placeholders ...")
placeholders = ['<AMOUNT>', '<PHONE>', '<URL>', '<UPI_ID>', '<ACCT>']
clean_names = ['AMOUNT', 'PHONE', 'URL', 'UPI_ID', 'ACCT']

f1_data = []
for ph, name in zip(placeholders, clean_names):
    f_cnt = fraud_dedup['text_normalized'].str.contains(ph, regex=False).sum()
    l_cnt = legit_dedup['text_normalized'].str.contains(ph, regex=False).sum()
    f1_data.append({
        'placeholder': name,
        'fraud_count': f_cnt,
        'fraud_pct': (f_cnt / n_f) * 100.0,
        'legit_count': l_cnt,
        'legit_pct': (l_cnt / n_l) * 100.0
    })

df_f1 = pd.DataFrame(f1_data)
df_f1.to_csv(os.path.join(OUT_DATA_DIR, 'fig_placeholders.csv'), index=False)

fig, ax = plt.subplots(figsize=(4.72, 3.2))  # 12 cm width = 4.72 inches
y = np.arange(len(df_f1))
bar_height = 0.35

rects1 = ax.barh(y + bar_height/2, df_f1['fraud_pct'], bar_height, label='Fraud (n=5,173)', color=CB_ORANGE, edgecolor='black', linewidth=0.6)
rects2 = ax.barh(y - bar_height/2, df_f1['legit_pct'], bar_height, label='Legitimate (n=8,670)', color=CB_BLUE, edgecolor='black', linewidth=0.6)

ax.set_xlabel('Prevalence (% of Unique Messages)')
ax.set_yticks(y)
ax.set_yticklabels(df_f1['placeholder'])
ax.invert_yaxis()  # Top-down order
ax.set_xlim(0, 60)
ax.legend(loc='lower right', frameon=True)
ax.grid(axis='x', linestyle=':', alpha=0.6)

# Print values at bar ends
for rect in rects1:
    w = rect.get_width()
    ax.text(w + 0.8, rect.get_y() + rect.get_height()/2, f'{w:.1f}%', va='center', ha='left', fontsize=7.5)
for rect in rects2:
    w = rect.get_width()
    ax.text(w + 0.8, rect.get_y() + rect.get_height()/2, f'{w:.1f}%', va='center', ha='left', fontsize=7.5)

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_placeholders.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_placeholders.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# F2: fig_leakage_similarity
# ─────────────────────────────────────────────────────────────────────────────
print("Generating F2: fig_leakage_similarity ...")
# 1. Random split after dedup (70/30 seed 42)
idx = np.arange(len(df_dedup))
tr_idx, te_idx = train_test_split(idx, test_size=0.30, random_state=42, stratify=df_dedup['label_binary'].values)
tr_df = df_dedup.iloc[tr_idx]
te_df = df_dedup.iloc[te_idx]

vec_rand = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
X_tr_rand = vec_rand.fit_transform(tr_df["canon"].tolist())
X_te_rand = vec_rand.transform(te_df["canon"].tolist())

chunk_size = 500
n_te_rand = X_te_rand.shape[0]
max_cos_rand = np.zeros(n_te_rand, dtype=np.float32)
for start in range(0, n_te_rand, chunk_size):
    end = min(start + chunk_size, n_te_rand)
    sims = (X_te_rand[start:end] @ X_tr_rand.T).toarray()
    max_cos_rand[start:end] = sims.max(axis=1)

# 2. Family-grouped folds of repeat 0 (pooled test rows)
all_grp_max_cos = []
for fold in range(5):
    te = df_dedup[df_dedup['fold_r0'] == fold]
    tr = df_dedup[df_dedup['fold_r0'] != fold]
    vec_grp = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    X_tr_grp = vec_grp.fit_transform(tr['canon'].tolist())
    X_te_grp = vec_grp.transform(te['canon'].tolist())
    
    n_te_grp = X_te_grp.shape[0]
    cos_f = np.zeros(n_te_grp, dtype=np.float32)
    for start in range(0, n_te_grp, chunk_size):
        end = min(start + chunk_size, n_te_grp)
        sims = (X_te_grp[start:end] @ X_tr_grp.T).toarray()
        cos_f[start:end] = sims.max(axis=1)
    all_grp_max_cos.extend(cos_f)

all_grp_max_cos = np.array(all_grp_max_cos, dtype=np.float32)

# Save data behind F2
df_f2_rand = pd.DataFrame({'split': 'random_dedup', 'max_cosine': max_cos_rand})
df_f2_grp  = pd.DataFrame({'split': 'family_grouped_r0', 'max_cosine': all_grp_max_cos})
df_f2 = pd.concat([df_f2_rand, df_f2_grp], ignore_index=True)
df_f2.to_csv(os.path.join(OUT_DATA_DIR, 'fig_leakage_similarity.csv'), index=False)

fig, ax = plt.subplots(figsize=(4.72, 3.2))

# Plot ECDFs
eval_points = np.linspace(0.0, 1.0, 500)
ecdf_rand = np.array([(max_cos_rand <= p).mean() for p in eval_points])
ecdf_grp  = np.array([(all_grp_max_cos <= p).mean() for p in eval_points])

ax.plot(eval_points, ecdf_rand, label='Random Split (n=4,153)', color=CB_ORANGE, linewidth=1.8)
ax.plot(eval_points, ecdf_grp, label='Family-Grouped CV (n=13,843)', color=CB_BLUE, linewidth=1.8)

# Vertical dashed line at 0.85
ax.axvline(0.85, color='black', linestyle='--', linewidth=1.0, label='Leakage Gate (0.85)')

ax.set_xlabel('Max Character 2–5 TF-IDF Cosine to Nearest Training Message')
ax.set_ylabel('Empirical Cumulative Distribution (ECDF)')
ax.set_xlim(0.1, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.legend(loc='upper left', frameon=True)
ax.grid(True, linestyle=':', alpha=0.6)

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_leakage_similarity.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_leakage_similarity.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# F3: fig_transfer
# ─────────────────────────────────────────────────────────────────────────────
print("Generating F3: fig_transfer ...")
df_s2a = pd.read_csv('results/tables/s2_s2a_all_runs.csv')
df_s2b = pd.read_csv('results/tables/s2_s2b_all_runs.csv')

langs = ['nag', 'mni_rom', 'kha', 'lus', 'ne']

f3_rows = []
for m_code, m_title in [('lr', 'Logistic Regression'), ('cnn', 'Char-CNN')]:
    for l in langs:
        sub_a = df_s2a[(df_s2a['model'] == m_code) & (df_s2a['held_out'] == l)]
        sub_b = df_s2b[(df_s2b['model'] == m_code) & (df_s2b['held_out'] == l)]
        f3_rows.append({
            'model': m_code,
            'model_title': m_title,
            'language': l,
            's2a_mean': sub_a['macro_f1'].mean(),
            's2a_std': sub_a['macro_f1'].std(),
            's2b_mean': sub_b['macro_f1'].mean(),
            's2b_std': sub_b['macro_f1'].std()
        })

df_f3 = pd.DataFrame(f3_rows)
df_f3.to_csv(os.path.join(OUT_DATA_DIR, 'fig_transfer.csv'), index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.72, 2.8), sharey=True)

x = np.arange(len(langs))
bar_w = 0.36

# Panel 1: LR
lr_data = df_f3[df_f3['model'] == 'lr']
ax1.bar(x - bar_w/2, lr_data['s2a_mean'], bar_w, yerr=lr_data['s2a_std'], capsize=3, label='S2a (4 langs train)', color=CB_BLUE, edgecolor='black', linewidth=0.6)
ax1.bar(x + bar_w/2, lr_data['s2b_mean'], bar_w, yerr=lr_data['s2b_std'], capsize=3, label='S2b (1 lang train)', color=CB_ORANGE, edgecolor='black', linewidth=0.6)
ax1.set_xticks(x)
ax1.set_xticklabels(langs)
ax1.set_xlabel('Held-out Language\n(a) Logistic Regression')
ax1.set_ylabel('Macro-F1')
ax1.set_ylim(0.4, 1.05)
ax1.grid(axis='y', linestyle=':', alpha=0.6)
ax1.legend(loc='lower left', frameon=True, fontsize=7)

# Panel 2: Char-CNN
cnn_data = df_f3[df_f3['model'] == 'cnn']
ax2.bar(x - bar_w/2, cnn_data['s2a_mean'], bar_w, yerr=cnn_data['s2a_std'], capsize=3, label='S2a (4 langs train)', color=CB_BLUE, edgecolor='black', linewidth=0.6)
ax2.bar(x + bar_w/2, cnn_data['s2b_mean'], bar_w, yerr=cnn_data['s2b_std'], capsize=3, label='S2b (1 lang train)', color=CB_ORANGE, edgecolor='black', linewidth=0.6)
ax2.set_xticks(x)
ax2.set_xticklabels(langs)
ax2.set_xlabel('Held-out Language\n(b) Char-CNN')
ax2.grid(axis='y', linestyle=':', alpha=0.6)

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_transfer.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_transfer.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# F4: fig_ablation
# ─────────────────────────────────────────────────────────────────────────────
print("Generating F4: fig_ablation ...")
df_s3 = pd.read_csv('results/tables/s3_ablation_summary.csv')
# Ablations in required order: LR reference, raw text, placeholders deleted, top-5 masked, format-only XGBoost
# LR reference is S0 / repeat 0 grouped LR = 0.8127 +/- 0.1431
f4_items = [
    {'condition': 'Format-only XGBoost', 'model': 'format_xgb', 'mean': 0.893267, 'std': 0.105357},
    {'condition': 'Raw text (unnormalized)', 'model': 'lr', 'mean': 0.825425, 'std': 0.096912},
    {'condition': 'LR Reference (Clean)', 'model': 'lr', 'mean': 0.812704, 'std': 0.143096},
    {'condition': 'Placeholders deleted', 'model': 'lr', 'mean': 0.803451, 'std': 0.063485},
    {'condition': 'Top-5 fraud words masked', 'model': 'lr', 'mean': 0.706549, 'std': 0.162292},
]
df_f4 = pd.DataFrame(f4_items)
df_f4.to_csv(os.path.join(OUT_DATA_DIR, 'fig_ablation.csv'), index=False)

fig, ax = plt.subplots(figsize=(4.72, 2.8))
y = np.arange(len(df_f4))

colors = [CB_GREEN if 'Format' in c else (CB_BLUE if 'Reference' in c else CB_ORANGE) for c in df_f4['condition']]
bars = ax.barh(y, df_f4['mean'], xerr=df_f4['std'], capsize=3, color=colors, edgecolor='black', linewidth=0.6, height=0.55)

ax.set_yticks(y)
ax.set_yticklabels(df_f4['condition'])
ax.invert_yaxis()
ax.set_xlabel('Macro-F1')
ax.set_xlim(0.4, 1.05)
ax.axvline(0.812704, color='black', linestyle='--', linewidth=1.0, label='LR Reference (0.813)')
ax.legend(loc='lower left', frameon=True)
ax.grid(axis='x', linestyle=':', alpha=0.6)

# Print values next to bars
for bar, m, s in zip(bars, df_f4['mean'], df_f4['std']):
    ax.text(m + s + 0.02, bar.get_y() + bar.get_height()/2, f'{m:.3f}', va='center', ha='left', fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_ablation.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT_FIG_DIR, 'fig_ablation.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

print("All figures F1-F4 successfully generated in PDF and 300-DPI PNG!")

