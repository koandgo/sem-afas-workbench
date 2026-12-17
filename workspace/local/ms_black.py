"""Black level of one SEM image from its own noise: in 8x8 patches, noise variance (from a high-pass residual) against patch mean.
Shot noise: variance = gain * (mean - black). The flattest patches in each brightness bin follow that line; the line meets zero at the black level."""
import numpy as np
def black(img):
    f=img.astype(np.float64); r=f[1:-1,1:-1]-(f[:-2,1:-1]+f[2:,1:-1]+f[1:-1,:-2]+f[1:-1,2:])/4      # residual; pure noise variance x 1.25
    n=(r.shape[0]//8)*8; R=r[:n,:n].reshape(n//8,8,n//8,8).var((1,3)).ravel()/1.25; Mn=f[1:-1,1:-1][:n,:n].reshape(n//8,8,n//8,8).mean((1,3)).ravel()
    q=np.quantile(Mn,np.linspace(.05,.95,10)); x,y=[],[]
    for a,b in zip(q,q[1:]):
        k=(Mn>=a)&(Mn<b)
        if k.sum()>=20: x.append(Mn[k].mean()); y.append(np.quantile(R[k],.2))
    x,y=np.array(x),np.array(y)
    if len(x)<3 or np.ptp(x)<5: return np.nan,np.nan
    g,c=np.polyfit(x,y,1); return (-c/g if g>1e-6 else np.nan),g
if __name__=="__main__":
    import sys,cv2; sys.path[:0]=["."]
    from sem_fastgym.oob_synth import GridImages
    for v in ("vol_05","vol_20","vol_30","vol_38"):
        g=GridImages("data/sem_fastgym_v1",v); rng=np.random.default_rng(int(v[4:])); rows=[]
        for i,o in enumerate(g.offsets()):
            x=cv2.imread(str(g._files[o]),cv2.IMREAD_GRAYSCALE); a,b=rng.uniform(.7,1.),rng.uniform(0,40)
            if i%9: continue
            y=np.clip(np.rint(a*x.astype(np.float32)+b),0,255).astype(np.uint8); b0,g0=black(x); b1,g1=black(y); rows.append((b0,b1,a*b0+b,x.mean(),g0,g1/a))
        R=np.array(rows); e=R[:,1]-R[:,2]; ok=np.isfinite(e)
        print(f"{v}: {ok.sum()} images | black level unaltered median {np.nanmedian(R[:,0]):.1f} (mean brightness {R[:,3].mean():.0f}), spread {np.nanstd(R[:,0]):.1f} | altered: error against the known value median {np.nanmedian(e):+.1f}, middle 80% {np.nanpercentile(e,10):+.1f} to {np.nanpercentile(e,90):+.1f} grey levels | gain estimate ratio {np.nanmedian(R[:,5]/R[:,4]):.2f}")
