"""
Improved Proposed-S: RIME optimizes a CONTRAST-PRESERVING weighted soft-maximum
base (not an averaging blend) under an INFORMATION-oriented fitness (drop SSIM,
add SD) -- applying the Proposed-CL insight to the metaheuristic variant.

Old S: BG_F = W*BG_A + (1-W)*BG_B  (blend -> averages contrast); fitness has SSIM.
New S: BG_F = (W*BG_A^p + (1-W)*BG_B^p)^(1/p)  (per-region soft-max, keeps contrast);
       fitness = w_en*EN + w_sd*SD + w_mi*MI + w_qabf*Qabf on the RECONSTRUCTED image
       (detail precomputed once, so RIME stays fast). Fourier applied at the end.

Run:  CUDA_VISIBLE_DEVICES=0 python experiment/exp_improved_s.py --n 6   # quick subset
      CUDA_VISIBLE_DEVICES=0 python experiment/exp_improved_s.py        # full + z-rank
"""
import os, sys, json, argparse, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metric_std as M
from experiment.config import MLGF as C, DATASETS, CKPT_DIR
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.base.rime import RIME
from experiment.base.coa import blockwise_to_weightmap
from experiment.exp_learned_base import ss_fuse           # frozen detail net
from experiment.eval_std import _viff, _cc

BITS=1.0/np.log(2); P=8; GAIN=1.15; ALPHA=0.25; BLOCK=16; SIG=8.0
COLS=['EN','SD','SF','AG','MI','VIF','Qabf','SCD','CC','PSNR']
dec=MLGFDecomposer(r_large=C['r_large'],r_medium=C['r_medium'],eps=C['eps'])

def gfl(p):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED)
    if im.ndim==3: im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    return im.astype(np.float64)/255.0

def fourier(F0,A,B,alpha=ALPHA):
    Ff=np.fft.fft2(F0); mag=np.abs(Ff); ph=np.angle(Ff)
    magT=np.maximum(np.abs(np.fft.fft2(A)),np.abs(np.fft.fft2(B)))
    amp=mag+alpha*(magT-mag); amp[0,0]=mag[0,0]
    return np.fft.ifft2(amp*np.exp(1j*ph)).real

def improved_s_fuse(A,B,wts,pop,iters,seed=42):
    (bgA,lsA,ssA),(bgB,lsB,ssB)=dec.decompose_pair(A,B)
    tb=lambda x: torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0).to('cuda')
    with torch.no_grad(): ss=ss_fuse(tb(ssA),tb(ssB)).squeeze().cpu().numpy().astype(np.float64)
    D=np.where(np.abs(lsA)>=np.abs(lsB),lsA,lsB)+ss        # detail (precomputed, fixed)
    H,W=A.shape; bgAp=bgA**P; bgBp=bgB**P
    a8,b8=to_uint8(A),to_uint8(B); af,bf=a8.astype(np.float64),b8.astype(np.float64)
    w_en,w_sd,w_mi,w_qabf=wts
    def fit(flat):
        Wm=blockwise_to_weightmap(flat,H,W,BLOCK,SIG)
        bgf=(Wm*bgAp+(1-Wm)*bgBp+1e-12)**(1.0/P)
        F8=to_uint8(bgf+GAIN*D); f=F8.astype(np.float64)
        en=np.clip(M.entropy(f)/8,0,1); sd=np.clip(M.variance(f)/100,0,1)
        mi=np.clip(M.mutual_information(af,bf,f)*BITS/4,0,1); qa=M.qg_petrovic(af,bf,f)
        return w_en*en+w_sd*sd+w_mi*mi+w_qabf*qa
    dim=(H//BLOCK)*(W//BLOCK)
    opt=RIME(n_pop=pop,max_iter=iters,dim=dim,lb=0.0,ub=1.0,seed=seed)
    best,_=opt.optimise(fit)
    Wm=blockwise_to_weightmap(best,H,W,BLOCK,SIG)
    bgf=(Wm*bgAp+(1-Wm)*bgBp+1e-12)**(1.0/P)
    return to_uint8(fourier(bgf+GAIN*D,A,B))

def measure(a8,b8,F8):
    a,b,f=a8.astype(np.float64),b8.astype(np.float64),F8.astype(np.float64)
    return dict(EN=M.entropy(f),SD=M.variance(f),SF=M.spatial_frequency(f),AG=M.average_gradient(f),
                MI=M.mutual_information(a,b,f)*BITS,VIF=_viff(a,f)+_viff(b,f),Qabf=M.qg_petrovic(a,b,f),
                SCD=M.scd(a,b,f),CC=_cc(a,b,f),PSNR=M.psnr(a,b,f))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=0)
    ap.add_argument('--pop',type=int,default=20); ap.add_argument('--iters',type=int,default=80)
    ap.add_argument('--w',type=str,default='0.35,0.30,0.20,0.15')  # en,sd,mi,qabf
    args=ap.parse_args(); wts=tuple(float(x) for x in args.w.split(','))
    ext=json.load(open(os.path.join(os.path.dirname(__file__),'results/rq4_metrics_extended.json')))
    print(f"weights en,sd,mi,qabf={wts}  pop={args.pop} iters={args.iters}  n={'full' if not args.n else args.n}")
    import time
    for ds in ['CT-MRI','PET-MRI','SPECT-MRI']:
        A_DIR,B_DIR=DATASETS[ds]['test']['A'],DATASETS[ds]['test']['B']
        files=sorted(f for f in os.listdir(A_DIR) if f.lower().endswith('.png') and os.path.isfile(os.path.join(B_DIR,f)))
        if args.n: files=files[:args.n]
        acc={k:[] for k in COLS}; t0=time.time()
        for fn in files:
            A,B=gfl(os.path.join(A_DIR,fn)),gfl(os.path.join(B_DIR,fn))
            if A.shape!=B.shape: continue
            F8=improved_s_fuse(A,B,wts,args.pop,args.iters)
            for k,v in measure(to_uint8(A),to_uint8(B),F8).items(): acc[k].append(v)
        cv={k:float(np.mean(acc[k])) for k in COLS}
        oldS=ext[ds]['Proposed']; Cc=ext[ds]['Proposed-C']
        print(f"\n== {ds} (n={len(files)}, {time.time()-t0:.0f}s) ==")
        print(f"  {'metric':5}{'impS':>9}{'oldS':>9}{'C':>9}")
        for k in COLS: print(f"  {k:5}{cv[k]:9.3f}{oldS[k]:9.3f}{Cc[k]:9.3f}")
        if not args.n:   # full -> z-rank
            d=dict(ext[ds]); d['Proposed']=cv; models=list(d.keys())
            X=np.array([[d[m][k] for k in COLS] for m in models]); Z=(X-X.mean(0))/(X.std(0)+1e-12)
            sc=Z.mean(1); order=np.argsort(-sc); rk={models[order[i]]:i+1 for i in range(len(order))}
            print(f"  >>> improved-S z-rank #{rk['Proposed']}/{len(models)} (z{sc[models.index('Proposed')]:+.3f})  [old S #19/#23/#21, C #8/#14/#10]")
            ext[ds]['Proposed']=cv
    if not args.n:
        json.dump(ext,open(os.path.join(os.path.dirname(__file__),'results/rq4_improved_s.json'),'w'),indent=2)
        print("\nsaved results/rq4_improved_s.json (NOT overwriting main json)")

if __name__=='__main__': main()
