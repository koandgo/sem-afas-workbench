"""What do the three signals look like around the best setting, and where do they mislead? choosing days only"""
import sys; sys.path[:0]=[".","local"]
import numpy as np, ms_signals as S
for d in (0,2,4,6):
    w,_=S.directions([u for u in S.VS if S.DAY[u]!=d],k=3)
    for v in [u for u in S.CHOOSE if S.DAY[u]==d]:
        f=S.signal(v,w); c=(np.array(f.shape[:3])-1)//2; g=f-f[tuple(c)]; line=lambda k,a:" ".join(f"{g[tuple(c+np.eye(3,dtype=int)[a]*s)][k]:5.1f}" for s in (-2,-1,1,2))
        s=g[...,0]*(1 if g[...,0].mean()<0 else -1); p=np.array(np.unravel_index(s.argmax(),s.shape))-c
        print(v,"size",f.shape[:3],"| sharp z",line(0,0),"| x",line(0,1),"| y",line(0,2),"| dir1 x",line(1,1),"y",line(1,2),"z",line(1,0),"| dir2 x",line(2,1),"y",line(2,2),"| peak at",p,f"+{s.max():.2f}")
