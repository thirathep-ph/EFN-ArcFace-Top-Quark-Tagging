"""Disentangle: is 2D collapse from ArcFace TRAINING or from the head alone?

Take EFN backbone from the CE-trained Linear baseline (frozen), attach a NEW
ArcFace head (s=16, m=0.5), train ONLY the head, then measure PCA cum2.

Compare:
  EFN+ArcFace (joint training):  cum2 = 1.000
  EFN+Linear+CE (baseline):     cum2 = 0.899
  EFN-frozen(CE) + ArcFace head: cum2 = ?   <- this experiment

Output: experiments/robustness_s16_m05/efn_ce_plus_arcface.npz + stdout summary.
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcefn.models.efn_arcface import EFN, get_efn_features  # noqa: E402
from arcefn.data.loader import load_events_by_indices  # noqa: E402
from arcefn.utils.paths import EXPERIMENTS  # noqa: E402

try:
    import torch_directml
    DEV = torch_directml.device()
except ImportError:
    DEV = torch.device("cpu")
OUT = EXPERIMENTS / "robustness_s16_m05"
N_TRAIN, N_TEST, EPOCHS = 20000, 10000, 10
S, M = 16.0, 0.5


class ArcHead(nn.Module):
    def __init__(self, dim, ncls=2):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(ncls, dim)*0.1)
    def forward(self, e, y=None):
        z=F.normalize(e,dim=1); w=F.normalize(self.centers,dim=1)
        cos=z@w.T
        if y is None: return cos
        cm=torch.cos(torch.acos(cos.clamp(-1+1e-6,1-1e-6))+M)
        ids=torch.arange(self.centers.shape[0], device=y.device).unsqueeze(0)
        oh=(ids==y.unsqueeze(1)).float()
        return S*(oh*cm+(1-oh)*cos)


def load_backbone():
    # Prefer the CPU-resident copy: checkpoint.pt saved from DirectML cannot
    # be unpickled by CPU-only torch builds.
    _ckpt=ROOT/'experiments/baselines_linear_seed_42/checkpoint.pt'
    _cpu=_ckpt.with_name('checkpoint_cpu.pt')
    if _cpu.exists(): _ckpt=_cpu
    sd=torch.load(_ckpt,map_location=DEV,weights_only=False)
    net=EFN(input_dim=2,particle_dim=128,jet_dim=64)
    base={}
    for k,v in sd.items():
        if k.startswith('efn.'): base[k[4:]]=v
        elif k.startswith('embedding.'): base[k[10:]]=v
    _res=net.load_state_dict(base,strict=False)
    print('backbone from', _ckpt.name, 'missing=', _res.missing_keys,
          'unexpected=', _res.unexpected_keys, flush=True)
    if _res.missing_keys:
        raise SystemExit(f'backbone checkpoint missing keys {_res.missing_keys}; refusing partial load')
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net


def emb(net, ids):
    ev=load_events_by_indices(str(EXPERIMENTS.parent/'data/top_tagging/test.h5'),ids,trim_padding=False)
    outs=[]
    with torch.no_grad():
        for i in range(0,len(ev),256):
            x=torch.stack([torch.as_tensor(np.asarray(ev[i:i+256].E,dtype=np.float32)),
                           torch.as_tensor(np.asarray(ev[i:i+256].px,dtype=np.float32)),
                           torch.as_tensor(np.asarray(ev[i:i+256].py,dtype=np.float32)),
                           torch.as_tensor(np.asarray(ev[i:i+256].pz,dtype=np.float32))],dim=-1)
            c,z=get_efn_features(x,None)
            outs.append(net(c,z,None).numpy())
    return np.concatenate(outs)


def main():
    t0=time.time()
    net=load_backbone()
    emb_all=np.load(OUT/'embeddings.npz')
    X=emb_all['embeddings'].astype(np.float32); lab=emb_all['labels'].astype(int)
    # map cached embeddings -> need raw events; use test indices order
    ids=np.arange(len(X))
    rng=np.random.default_rng(42)
    tr=rng.choice(ids,size=min(N_TRAIN,len(ids)),replace=False)
    te=rng.choice(ids,size=min(N_TEST,len(ids)),replace=False)
    print('extract train/test emb...',flush=True)
    Etr=emb(net,tr.tolist()); Ete=emb(net,te.tolist())
    ytr=torch.from_numpy(lab[tr]).to(DEV).to(DEV); yte=lab[te]
    torch.manual_seed(42)
    head=ArcHead(64).to(DEV); opt=torch.optim.Adam(head.parameters(),lr=1e-3)
    Et=torch.from_numpy(Etr).to(DEV)
    for ep in range(EPOCHS):
        head.train()
        for i in range(0,len(Et),512):
            loss=F.cross_entropy(head(Et[i:i+512],ytr[i:i+512]),ytr[i:i+512])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            acc=(head(Et).argmax(1)==ytr).float().mean().item()
        print(f'ep{ep+1} loss{loss.item():.4f} tracc{acc:.4f}',flush=True)
    with torch.no_grad():
        cos=head(torch.from_numpy(Ete).to(DEV)).cpu().numpy()
    np.savez_compressed(OUT/'frozen_efn_head_cos.npz', cos=cos, labels=yte,
                        centers=F.normalize(head.centers.detach(),dim=1).cpu().numpy())
    acc=float((cos.argmax(1)==yte).mean())
    print(f'TEST acc (frozen EFN-CE + ArcFace head): {acc:.4f}',flush=True)
    Xn=Ete/(np.linalg.norm(Ete,axis=1,keepdims=True)+1e-10)
    _,s,_=np.linalg.svd(Xn-Xn.mean(0),full_matrices=False)
    v=s**2/(s**2).sum()
    cum2=float(v[:2].sum())
    print(f'PCA cum2={cum2:.4f} (joint ArcFace 1.000; Linear-CE 0.899)',flush=True)
    (OUT/'frozen_efn_ce_arcface.json').write_text(
        json.dumps({"accuracy": acc, "pca_cum2": cum2,
                    "n_test": int(len(yte)), "epochs": EPOCHS}, indent=2),
        encoding='utf-8')
    w=F.normalize(head.centers.detach(),dim=1).cpu().numpy()
    for cls in (0,1):
        m=yte==cls
        d=np.arccos(np.clip(np.sum(Xn[m]*w[cls],axis=1),-1,1))
        q=np.quantile(d,[0,.5,1])
        print(f'class{cls} n={int(m.sum())} q{q}',flush=True)
    np.savez_compressed(OUT/'efn_ce_plus_arcface.npz',emb=Ete,labels=yte,pca=v)
    print('saved in',round(time.time()-t0),'s',flush=True)

if __name__=='__main__': main()
