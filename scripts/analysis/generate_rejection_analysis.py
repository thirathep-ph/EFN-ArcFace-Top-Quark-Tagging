import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

CODE = Path(r"D:\research\ArcEFN")
EXP = Path(r"D:\research\ArcEFN\experiments\robustness_s16_m05")
PAPER = Path(r"D:\research\ArcEFN-paper")
OUT_FIG = PAPER / "paper" / "figures" / "rejection_zone.png"
OUT_TAB = Path(r"D:\research\ArcEFN-paper\experiments_frozen\robustness_s16_m05\rejection_zone_table.txt")

# Load artifacts
kin = json.load(open(EXP / "ood_kinematics.json"))
jood = json.load(open(CODE / "experiments" / "jetnet_ood_results.json"))

# --- Collect per-class margins from ood_kinematics + jetnet_ood_results ---
cls = ['gluon', 'light_quark', 'W_boson', 'Z_boson', 'top']
margins = {}
for c in ['gluon','light_quark','W_boson','Z_boson','top']:
    m = c
    margins[m] = {
        'M': np.array(kin['jetnet'][c]['M']),
        'tau32': np.array(kin['jetnet'][c]['tau32']),
        'girth': np.array(kin['jetnet'][c]['girth']),
        'mass': np.array(kin['jetnet'][c]['mass']),
    }

# Binary labels: 0=QCD (gluon,light_quark,W,Z), 1=Top
labels = {}
for c in ['gluon','light_quark','W_boson','Z_boson']:
    labels[m] = np.zeros(len(margins[m]['M']))
labels['top'] = np.ones(len(margins['top']['M']))

# Concatenate all
all_M = np.concatenate([margins[c]['M'] for c in ['gluon','light_quark','W_boson','Z_boson','top']])
all_y = np.concatenate([labels[c] for c in ['gluon','light_quark','W_boson','Z_boson','top']])
all_tau32 = np.concatenate([margins[c]['tau32'] for c in ['gluon','light_quark','W_boson','Z_boson','top']])
all_girth = np.concatenate([margins[c]['girth'] for c in ['gluon','light_quark','W_boson','Z_boson','top']])
all_mass = np.concatenate([margins[c]['mass'] for c in ['gluon','light_quark','W_boson','Z_boson','top']])
all_class = np.concatenate([np.full(len(margins[c]['M']), i) for i,c in enumerate(['gluon','light_quark','W_boson','Z_boson','top'])])

# --- Rejection analysis ---
thresholds = np.arange(0.0, 0.31, 0.02)  # |M| thresholds
results = []
all_M = np.concatenate([margins[c]['M'] for c in ['gluon','light_quark','W_boson','Z_boson','top']])
all_y = np.concatenate([labels[c] for c in ['gluon','light_quark','W_boson','Z_boson','top']])

thresholds = np.arange(0.0, 0.31, 0.02)
results = []
for thr in thresholds:
    keep = np.abs(all_M) >= thr
    if keep.sum() == 0:
        continue
    y_true = all_y[keep]
    y_pred = (all_M[keep] > 0).astype(int)
    tp = np.sum((y_pred==1) & (y_true==1))
    fp = np.sum((y_pred==1) & (y_true==0))
    tn = np.sum((y_pred==0) & (y_true==0))
    fn = np.sum((y_pred==0) & (y_true==1))
    tpr = tp/(tp+fn) if (tp+fn)>0 else 0
    fpr = fp/(fp+tn) if (fp+tn)>0 else 0
    prec = tp/(tp+fp) if (tp+fp)>0 else 0
    cov = keep.mean()
    rej = 1-cov
    results.append({
        'thr': thr, 'coverage': cov, 'rejection_rate': rej,
        'TPR': tpr, 'FPR': fpr, 'precision': prec,
        'accuracy': (tp+tn)/(tp+tn+fp+fn) if (tp+tn+fp+fn)>0 else 0
    })

# Save table
tab_lines = ["|thr|coverage|rej_rate|TPR|FPR|precision|acc|",
             "|---|---|---|---|---|---|---|"]
for r in results:
    tab_lines.append(f"|{r['thr']:.2f}|{r['coverage']:.3f}|{r['rejection_rate']:.3f}|{r['TPR']:.3f}|{r['FPR']:.4f}|{r['precision']:.3f}|{r['accuracy']:.3f}|")
Path(r"D:\research\ArcEFN-paper\experiments_frozen\robustness_s16_m05\rejection_zone_table.txt").write_text("\n".join(tab_lines))

# Figure: |M| vs tau32 scatter
fig, ax = plt.subplots(figsize=(6,5))
colors = {'gluon':'tab:blue','light_quark':'tab:cyan','W_boson':'tab:orange','Z_boson':'tab:red','top':'tab:green'}
for cname in ['gluon','light_quark','W_boson','Z_boson','top']:
    m = margins[cname]
    ax.scatter(np.abs(m['M']), m['tau32'], s=1, alpha=0.3, c=colors[m], label=cname, rasterized=True)
ax.axvline(0, color='k', ls='--', lw=1, label='Boundary (M=0)')
ax.set_xlabel('|M| (distance from boundary)')
ax.set_ylabel(r'$\tau_{32}$')
ax.set_xlim(0, 0.8)
ax.set_ylim(0, 1.1)
ax.legend(fontsize=8, markerscale=3)
ax.set_title("No-man's-land: |M| vs $\\tau_{32}$ (full 880k JetNet events)")
plt.tight_layout()
fig.savefig(r"D:\research\ArcEFN-paper\paper\figures\rejection_zone.png", dpi=300)
print("Saved rejection_zone.png")

print("Done")