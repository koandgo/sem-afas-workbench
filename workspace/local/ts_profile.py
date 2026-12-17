import sys; sys.path[:0]=[".","scripts","local"]; import time,torch,json,two_settings as T
import cProfile,pstats
t=time.time(); M=T.known('vol_18','raw'); print('build known',round(time.time()-t,1)); t=time.time(); M2=T.new(); print('build new',round(time.time()-t,1),len(M2['lib']))
import numpy as np
for m in (M,M2):
    m["lib"],m["sd"]=(torch.tensor(np.array(m[k],np.float16)).to(T.DEV) for k in ("lib","sd")); S=T.fixed(1,4)['vol_18']; f=T.score('vol_18','raw'); ask=lambda i,a:float(f[a]) if all(0<=q<h for q,h in zip(a,f.shape)) else None
    stamps=[]
    def asks(i,a): 
        if i==0: torch.cuda.synchronize(); stamps.append(time.time())
        return ask(i,a)
    T.batch(m,asks,[a for _,a in S],1); torch.cuda.synchronize(); stamps.append(time.time()); print('per step ms',[round(1000*(b-a)) for a,b in zip(stamps,stamps[1:])],'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2))
