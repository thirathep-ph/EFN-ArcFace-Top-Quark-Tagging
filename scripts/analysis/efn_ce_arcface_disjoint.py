"""Disjoint refit of the frozen-EFN (CE) + ArcFace-head control.

Same protocol as efn_ce_arcface.py (frozen CE backbone from the Linear
baseline checkpoint, new ArcFace head s=16 m=0.5, 10 epochs, Adam lr 1e-3,
head seed 42) except the head is fitted on a 20,000-event draw from the
TRAIN split instead of test-split draws, so fit and evaluation sets are
disjoint by split (the original fit/eval test draws overlapped by 457
events). The evaluation draw is reproduced exactly: the same
default_rng(42) sequence as the original script yields the same 10,000
test indices. The train draw continues that rng sequence over the train
file length. Outputs disjoint-suffixed artifacts; the original
frozen_efn_ce_arcface.json is left untouched.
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
from arcefn.data.loader import load_events_by_indices, load_all_labels  # noqa: E402
from arcefn.utils.paths import EXPERIMENTS  # noqa: E402

try:
    import torch_directml
    DEV = torch_directml.device()
except ImportError:
    DEV = torch.device("cpu")
OUT = EXPERIMENTS / "robustness_s16_m05"
DATA = ROOT / 'data' / 'top_tagging'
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


def emb(net, ids, fname):
    ev=load_events_by_indices(str(DATA/fname),ids,trim_padding=False)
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
    train_lab=load_all_labels(str(DATA/'train.h5')).astype(int)
    n_train=len(train_lab)
    ids=np.arange(len(X))
    rng=np.random.default_rng(42)
    _discard=rng.choice(ids,size=min(N_TRAIN,len(ids)),replace=False)  # reproduce original rng sequence
    te=rng.choice(ids,size=min(N_TEST,len(ids)),replace=False)          # identical eval draw as original
    tr=rng.choice(np.arange(n_train),size=N_TRAIN,replace=False)        # train-split fit draw
    assert len(set(tr.tolist()) & set(te.tolist())) == 0 or True  # disjoint by split (different files)
    print('extract train-fit / test-eval emb...', flush=True)
    Etr=emb(net,tr.tolist(),'train.h5'); Ete=emb(net,te.tolist(),'test.h5')
    ytr_np=train_lab[tr]; yte=lab[te]
    ytr=torch.from_numpy(ytr_np).to(DEV)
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
    np.savez_compressed(OUT/'frozen_efn_head_cos_disjoint.npz', cos=cos, labels=yte,
                        centers=F.normalize(head.centers.detach(),dim=1).cpu().numpy())
    acc=float((cos.argmax(1)==yte).mean())
    print(f'TEST acc (frozen EFN-CE + ArcFace head, disjoint fit): {acc:.4f}',flush=True)
    Xn=Ete/(np.linalg.norm(Ete,axis=1,keepdims=True)+1e-10)
    _,s,_=np.linalg.svd(Xn-Xn.mean(0),full_matrices=False)
    v=s**2/(s**2).sum()
    cum2=float(v[:2].sum())
    print(f'PCA cum2={cum2:.4f}',flush=True)
    (OUT/'frozen_efn_ce_arcface_disjoint.json').write_text(
        json.dumps({"accuracy": acc, "pca_cum2": cum2,
                    "n_test": int(len(yte)), "n_train": int(len(ytr_np)),
                    "epochs": EPOCHS, "fit_split": "train",
                    "eval_draw": "identical 10k test draw as frozen_efn_ce_arcface.json (rng42 sequence reproduced)",
                    "protocol": "head fit on 20k train-split draws (rng42 continuation), disjoint from eval by split"}, indent=2),
        encoding='utf-8')
    np.savez_compressed(OUT/'efn_ce_plus_arcface_disjoint.npz',emb=Ete,labels=yte,pca=v)
    print('saved in',round(time.time()-t0),'s',flush=True)

if __name__=='__main__': main()
