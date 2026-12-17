"""Diagnosis: (1) made-up images that follow the blur formula exactly; (2) real images, where does the formula put the best setting given plenty of images?"""
import sys; sys.path.insert(0,'local'); import numpy as np, torch, math, itertools, probe_jump as p
dev='cuda' if torch.cuda.is_available() else 'cpu'; data=p.load('outputs/probe_jump/spectra.npz'); DEV=[2,6,10,15,19,22,26,30,34,38]
def synth(v,rng):
    look,pol,ln,lm=data[v]; off=np.array(list(look)); A=np.log(np.maximum(np.exp(pol[look[(0,0,0)]].astype(float))-1,.05))+3; s=np.exp(rng.uniform(np.log(5),np.log(14))); r=np.exp(rng.normal(0,.25,2)); ph=rng.uniform(0,6.28); sg=rng.choice([-1,1]); q=ph+sg*math.pi/2+rng.normal(0,.15)
    z,a,b=off[:,0]*s,s*(r[0]*off[:,1]*np.cos(ph)+r[1]*off[:,2]*np.cos(q)),s*(r[0]*off[:,1]*np.sin(ph)+r[1]*off[:,2]*np.sin(q)); Y=A+np.stack([z*z+a*a+b*b,2*z*a,2*z*b],1)@p.BASIS.T+rng.normal(0,.15,(len(off),96)); return look,np.log(np.exp(Y)+1).astype(np.float32),ln*0,lm*0
cfg=dict(p.CFG,batch=50); rng=np.random.default_rng(0)
if 'synth' in sys.argv:
    d={v:synth(v,rng) for v in DEV}; st=[(v,tuple(int(x) for x in rng.integers(-2,3,3))) for v in DEV for _ in range(4)]
    s=p.Search(d,st,'corrected',cfg,dev); r=s.run(); print('made-up images: right',np.mean([q['right'] for q in r]),'images',np.mean([q['images'] for q in r]),'after 3 images spread',[t[2][4][4] for t in s.trail][:12])
if 'real' in sys.argv:
    for temper,rel,gain,deep,snr in ((2,.1,.15,2.5,2.),(2,.1,10.,2.5,2.),(2,.3,.15,1.5,4.),(2,.1,.15,1.5,4.)):
        out=[]
        for R in (1,2):
            c=dict(cfg,temper=temper,rel=rel,gain=gain,deep=deep,snr=snr,limit=40); s=p.Search(data,[(v,(0,0,0)) for v in DEV],'corrected',c,dev); s.R=None
            pts=[(0,0,0)]+[q for q in itertools.product((-R,0,R),repeat=3) if any(q)]
            for b in range(len(DEV)):
                for q in pts: s.look(b,q)
            s.n=max(len(q) for q in s.seen); s.th=s.draw(c['first']); s.update(None,s.evidence()); m=s.th.mean(1).cpu().numpy(); sd=s.th.std(1).cpu().numpy(); out.append((m,sd))
        print(f'temper {temper} rel {rel} gain {gain} deep {deep} snr {snr}')
        for b,v in enumerate(DEV): print('  ',v,' | '.join(f'27 images ±{R}: best at {np.round(m[b,:3],2)} ± {np.round(sd[b,:3],2)} scale {np.exp(m[b,3]):.1f} ratios {np.exp(m[b,4]):.2f} {np.exp(m[b,5]):.2f}' for R,(m,sd) in zip((1,2),out)))
