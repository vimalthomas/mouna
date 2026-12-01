#!/usr/bin/env python3
"""Per-sign 'good' fingerprint floor, so diffuse signs (YOU: fluent signers point
in varied directions, centroid loose) aren't failed by the flat global 0.6, while
tight signs keep a strict bar. The floor only ever LOOSENS (clamped to [0.45, 0.60]).

For each sign, embeddings of its approved clips; a leave-one-out similarity to the
sign's centroid gives the honest within-sign distribution. floor = clamp(p10, .45, .60).
Then the cost is measured: at the new floors, how many OTHER signs' clips now score
'good' against a sign (false accepts) vs at 0.60. Writes the floors into
sign_references.pkl under each sign's 'good_floor'.
Run: ./venv/bin/python scripts/calibrate_good_floor.py [--write]
"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from build_sign_references_v2 import MAX_SEQ_LEN, MODEL_PATH, V4CANON_PATH, DECISIONS_PATH, load_raw_lookup
from mouna.data.handedness import canonicalize_handedness
from mouna.data.part_normalize import normalize_per_part
from mouna.models.transformer import PoseTransformer
REFS = ROOT/"data/references/sign_references.pkl"
PRON_KP = ROOT/"data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet"
LO, HI = 0.45, 0.60


def main():
    ck = torch.load(ROOT/MODEL_PATH, map_location="cpu", weights_only=False); cfg=ck["config"]
    m = PoseTransformer(**{k:v for k,v in cfg.items() if k!="num_classes"}, num_classes=cfg["num_classes"])
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    def emb(flat):
        n=normalize_per_part(canonicalize_handedness(np.asarray(flat,np.float32),target="right"))
        T=min(len(n),MAX_SEQ_LEN); x=np.zeros((MAX_SEQ_LEN,n.shape[1]),np.float32); x[:T]=n[:T]
        with torch.no_grad(): e=m.forward_features(torch.from_numpy(x)[None],torch.tensor([T]))[0].numpy()
        return e/(np.linalg.norm(e)+1e-8)

    dec=pd.read_csv(ROOT/DECISIONS_PATH); ok=set(dec[dec.decision=="ok"].video_id.astype(str))
    raw=load_raw_lookup()
    byword={}
    v4=pd.read_parquet(ROOT/V4CANON_PATH, columns=["video_id","gloss","source"])
    v4["vid"]=v4.video_id.astype(str); v4=v4[v4.vid.isin(ok)&(v4.source!="openpose_recovered")]
    for _,r in v4.iterrows():
        f=raw.get(r.vid)
        if f is not None: byword.setdefault(r.gloss,[]).append(emb(f))
    for _,r in pd.read_parquet(PRON_KP).query("success and kind=='pronoun'").iterrows():
        byword.setdefault(r.gloss,[]).append(emb(pickle.loads(r.keypoints_pickle)))

    signs=sorted(byword); cent={}
    for s in signs:
        E=np.stack(byword[s]); c=E.mean(0); cent[s]=c/np.linalg.norm(c)
    floors={}
    for s in signs:
        E=np.stack(byword[s]); n=len(E)
        if n<4:                       # too few clips to calibrate a spread: keep strict
            floors[s]=HI; continue
        loo=[float(E[i]@(lambda c:c/np.linalg.norm(c))((E.sum(0)-E[i])/(n-1))) for i in range(n)]
        floors[s]=min(HI,max(LO,round(float(np.percentile(loo,10)),2)))
    # false-accept cost: other signs' clips scoring 'good' against s, at 0.60 vs new floor
    worse=[]
    for s in signs:
        others=np.stack([e for w in signs if w!=s for e in byword[w]])
        sim=others@cent[s]
        fa_old=float((sim>=0.60).mean()); fa_new=float((sim>=floors[s]).mean())
        if fa_new-fa_old>0.02:
            worse.append((s,floors[s],round(fa_old,3),round(fa_new,3)))
            floors[s]=HI          # loosening this sign would accept look-alikes: keep 0.60
    loosened={s:floors[s] for s in signs if floors[s]<0.60}
    print(f"{len(signs)} signs; loosened below 0.60: {len(loosened)}")
    for s,f in sorted(loosened.items(), key=lambda x:x[1]):
        print(f"  {s:8s} floor {f}")
    print("\nsigns where looser floor adds >2% false-accepts:", worse or "none")
    if "--write" in sys.argv:
        refs=pickle.load(open(REFS,"rb"))
        for s in signs:
            if s in refs: refs[s]["good_floor"]=floors[s]
        pickle.dump(refs,open(REFS,"wb"))
        print(f"\nwrote good_floor into {len(signs)} references")


if __name__=="__main__":
    main()
