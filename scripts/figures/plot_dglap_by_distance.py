import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
d = json.load(open(EXP / "robustness_s16_m05" / "dglap_by_distance.json"))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
for cname, color, label in [("qcd", "tab:blue", "QCD"), ("top", "tab:red", "Top")]:
    rows = d[cname]
    bins = [r["bin"] for r in rows]
    a1.plot(bins, [r["alpha"] for r in rows], "o-", color=color, label=label)
    a2.plot(bins, [r["r2"] if r["r2"] is not None else np.nan for r in rows], "s-", color=color, label=label)
a1.axhline(0, color="grey", lw=0.5)
a1.set_ylabel(r"exponent $\alpha$")
a1.set_title(r"DGLAP $P(z_g)=A z_g^{\alpha}(1-z_g)^{\beta}$ along the model coordinate")
a1.legend(); a1.grid(alpha=0.2)
a2.axhline(0.9, color="grey", ls="--", lw=0.6)
a2.set_ylim(-0.05, 1.05)
a2.set_ylabel(r"fit quality $R^2$")
a2.set_xlabel("prototype-distance bin (0 = near, 9 = far)")
a2.grid(alpha=0.2)
for a in (a1, a2):
    a.set_xticks(range(10))
fig.tight_layout()
out = EXP / "robustness_s16_m05" / "dglap_by_distance.png"
fig.savefig(out, dpi=150)
print("saved", out)
