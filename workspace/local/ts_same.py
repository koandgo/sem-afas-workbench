import sys,importlib.util,time; sys.path[:0]=[".","scripts","local"]; import numpy as np, two_settings as T
sp=importlib.util.spec_from_file_location('old',sys.argv[1]+'/two_settings_loop.py'); O=importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
for v,s in (('vol_03','raw'),('vol_30','corrected')):
    t=time.time(); a=O.known(v,s); t1=time.time(); b=T.known(v,s); t2=time.time(); print(v,s,'same numbers',a['info']==b['info'],'same maps',np.allclose(np.array(a['lib']),np.array(b['lib'])),'slow %.1fs fast %.1fs'%(t1-t,t2-t1),{k:b['info'][k] for k in ('fall','gap','noise','grow')})
