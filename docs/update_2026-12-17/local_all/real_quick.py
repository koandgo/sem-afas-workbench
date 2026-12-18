import sys; sys.path[:0]=[".","scripts","local"]
import arms; from arms import *
S=[(v,s) for v in VS for s in ST[v][:4]]
for m in ('lmin','lmin2_mean'):
    for q in ({'level':'train'},{'real':True,'level':'lmin'},{'real':True,'level':'train'},{'real':True,'level':'train','gap':.05},{'real':True,'level':'train','gap':.15},{'real':True,'level':'train','risk':2.0},{'real':True,'level':'train','bias':2.0}):
        score(m+' '+json.dumps({k:v for k,v in q.items()}).replace('"','')[1:-1],{**q,'measures':[m]},S,save=False)
