"""Locked Bayesian finish (26 around, stop below 10%, hand over at 30% sure or 12 images), one test on the 30 samples not used for design; control = straight after the two probes."""
import sys; sys.path.insert(0,'local'); from probe_jump_bayes import *
if __name__=="__main__":
    ALL=list(range(1,41)); i=np.array([v for v in ALL if v not in DEV])-1; d=np.array(DEV)-1; old=json.load(open('outputs/probe_jump/finish_scores.json')); rng=np.random.default_rng(0); R={}
    J=[]; 
    for s,nm in (('corrected','divided out'),('raw','left in')):
        J+=[(f'{nm}, Bayesian finish',(s,ALL,(.1,2),'a')),(f'{nm}, Bayesian finish (repeat)',(s,ALL,(.1,2),'b')),(f'{nm}, Bayesian, no blur formula (control)',(s,ALL,(.1,2,.3,3),'a'))]
    with ProcessPoolExecutor(6) as p:
        for (k,_),r in zip(J,p.map(job,[j for _,j in J])): assert len(r)==1794 and max(x[2] for x in r)<=25; R[k]=per([x[:4] for x in r],ALL); print(k,'| within one step',round(100*np.mean([x[3]<=1 for x in r]),1),'| at the limit',round(100*np.mean([x[2]>=25 for x in r]),1),'%',flush=True)
    for k in ('left in, with finish','divided out, with finish','RL agent, recorded images only'): R[k]=np.array(old[k])
    f=lambda m:f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f}"
    for k,m in R.items(): print(f"{k:44s} 30 test: {f(m[i])} | all 40: {f(m)} | 1-13: {f(m[:13])} | 14-40: {f(m[13:])}")
    for nm in ('left in','divided out'):
        a=R[f'{nm}, Bayesian finish']
        for lab,b in (('RL','RL agent, recorded images only'),('six-neighbour check',f'{nm}, with finish'),('no blur formula',f'{nm}, Bayesian, no blur formula (control)')):
            for gl,ix in (('30 test',i),('all 40',np.arange(40))):
                x=(a-R[b])[ix][:,:2]; q=np.percentile(x[rng.integers(len(x),size=(20000,len(x)))].mean(1),[2.5,97.5],axis=0); print(f"{nm}: Bayesian minus {lab}, {gl}: success {x[:,0].mean():+.1f} ({q[0][0]:+.1f} to {q[1][0]:+.1f}), images {x[:,1].mean():+.1f} ({q[0][1]:+.1f} to {q[1][1]:+.1f}); better {(x[:,0]>0).sum()} worse {(x[:,0]<0).sum()}")
        print(nm,'under 60%:',{v:round(float(a[v-1,0])) for v in ALL if a[v-1,0]<60})
    json.dump({**old,**{k:m.tolist() for k,m in R.items()}},open('outputs/probe_jump/finish_scores.json','w'))
