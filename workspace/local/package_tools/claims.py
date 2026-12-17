"""Writes results/per_sample.csv and results/claims.csv for the AFAS package from the saved result files."""
import csv,json,numpy as np
from pathlib import Path
P=Path('local/afas-package/bayes_search/results'); O=Path('outputs/claude_agents'); VS=[f'vol_{i:02d}' for i in range(1,41)]
A=json.load(open(O/'vs_afas.json')); names={'RL agent, 25':'rl_cap25','RL agent, 50':'rl_cap50','ours stop80, 25':'search80_cap25','ours stop90, 25':'search90_cap25','ours stop80, 50':'search80_cap50','ours stop90, 50':'search90_cap50','AFAS no stencil, 25':'probejump_cap25','AFAS stencil, 25':'probejump_stencil_cap25','AFAS no stencil, 50':'probejump_cap50','AFAS stencil, 50':'probejump_stencil_cap50','AFAS stencil days out, 50':'probejump_stencil_daysout_cap50'}
fold={v:f['fold'] for f in json.load(open('configs/folds_cv5.json'))['folds'] for v in f['val']}; tune={v for v,_ in json.load(open(O/'sets.json'))['tune']}; M={r['volume_id']:r for r in csv.DictReader(open('data/sem_fastgym_v1/volumes.csv'))}
with (P/'per_sample.csv').open('w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['volume_id','fold','date','starts','used_for_tuning']+[f'{n}_{k}' for n in names.values() for k in ('success','images')])
    for v in VS: w.writerow([v,fold[v],M[v]['acquired_date'],M[v]['n_images'],int(v in tune)]+[round(x,4) for k in names for x in A[k][v]])
rows=[]; add=lambda id,what,val,img,avg,cap,starts,st,src,cav='': rows.append([id,what,val,img,avg,cap,starts,st,src,cav])
LEAK='published rules: lmin not brightness-corrected, simulated margin allowed'; N=np.array([int(M[v]['n_images']) for v in VS]); no=np.array([v not in('vol_14','vol_16','vol_17') for v in VS]); lo=np.arange(40)<13
for k,n in names.items():
    t=np.array([A[k][v] for v in VS]); cap=25 if n.endswith('cap25') else 50; st='replay' if 'probejump' in n else 'measured'; src='source/local/vs_afas.py'
    add(n+'.per_sample',k,round(100*t[:,0].mean(),1),round(t[:,1].mean(),1),'per sample',cap,25346,st,src,LEAK); s=(t*N[:,None]).sum(0)/N.sum(); add(n+'.per_start',k,round(100*s[0],1),round(s[1],1),'per start',cap,25346,st,src,LEAK)
    for g,m in (('samples_1_13',lo),('samples_14_40',~lo),('without_14_16_17',no)): add(f'{n}.{g}',f'{k}, {g}',round(100*t[m,0].mean(),1),round(t[m,1].mean(),1),'per sample',cap,int(N[m].sum()),st,src,LEAK)
add('gp.cap25','GP search with lmin, no maps, own stop rule',86.6,18.8,'per sample',25,25346,'measured','source/local/full_report.py',LEAK)
add('gp_old.cap25','First GP search (guided_bo), standard measures',60.6,'','per sample',25,25346,'measured','source/baselines/agentic_bo.py',LEAK); add('gp_old.cap50','First GP search (guided_bo), standard measures',71.0,'','per sample',50,25346,'measured','source/baselines/agentic_bo.py',LEAK)
for r in map(json.loads,open(O/'arms.jsonl')):
    if r['name'] not in ('old lmin','old lmin/mean2, lmin level'): continue
    t=np.array(r['table']); c=r['name']!='old lmin'
    for g,m in (('all',lo|~lo),('samples_1_13',lo),('samples_14_40',~lo)): add(('corrected' if c else 'uncorrected')+'.640.'+g,('Brightness divided out' if c else 'Uncorrected lmin')+f', stop 80%, {g}',round(100*t[m,0].mean(),1),round(t[m,1].mean(),1),'per sample',25,int(16*m.sum()),'provisional' if c else 'measured','source/local/arms.py','score level not final; simulated margin allowed' if c else LEAK)
add('rl_refused.cap25','RL agent, simulated images refused',50.3,20.6,'per sample',25,25346,'measured','source/local/real_use_rl.py','agent was trained with simulated images')
add('sim_use.rl','Share of RL searches using a simulated image (%)',38.2,'','per sample',25,25346,'measured','source/local/real_use_rl.py'); add('sim_use.search','Share of our searches using a simulated image (%)',59.2,'','per sample',25,640,'measured','source/local/real_use_new.py')
for k,(a,b) in {'all 32 maps':(85.0,14.7),'no same-day maps':(80.4,14.8),'no same-step maps':(82.7,14.7),'16 random maps':(85.0,15.4),'8 random maps':(79.6,15.2)}.items(): add('prior.'+k.replace(' ','_'),'Prior test: '+k,a,b,'per sample',25,480,'measured','source/local/overfit.py',LEAK)
for k,x in {'mix':(87.7,14.9,88.4,16.4),'ucb2':(87.7,16.3,89.1,18.3),'disagreement':(88.3,20.1,89.5,20.6),'information':(88.0,20.2,88.9,20.8),'expected_improvement':(85.0,17.8,86.4,19.3),'thompson':(84.1,17.8,85.8,19.3),'toptwo':(83.3,18.3,84.7,19.8),'ucb1':(81.9,19.3,83.0,20.7),'favourite':(76.2,19.4,76.6,20.6)}.items():
    for s,i in ((80,0),(90,2)): add(f'next_image.{k}.stop{s}',f'Next-image rule {k}, stop {s}%',x[i],x[i+1],'per sample',25,640,'measured','source/local/acq.py',LEAK)
for f in ('lab_stop','lab_near'):
    for k,r in json.load(open(O/f'{f}.json')).items(): add(f'early_stop.{k}','Stopping check '+json.dumps(r['q']),round(r['ok'],1),round(r['images'],1),'per start',25,len(r['rows']),'measured',f'source/local/{f}.py','tuning samples only; '+LEAK)
for r in json.load(open(O/'final_table.json')): add('claude_table.'+r['name'].lower().replace(' ','_').replace(',','').replace('%',''),r['name']+f" (RL on same starts {100*r['rl']:.1f})",round(100*r['success'],1),round(r['images'],1),'per start',25,r['n'],'measured','source/local/final_table.py','runs where Claude picks images were partly cut short by budget' if 'drives' in r['name'] else LEAK)
d=json.load(open(O/'grader_formats.json'))
for k in ('pair','swap','analyse','zoom','fft','table'): add('claude_pairs.'+k,f'Claude picks the sharper of two images, input format {k} (% right)',round(100*np.mean([(p>.5)==t for p,t in zip(d[k],d['truth'])]),1),'','per pair','',68,'measured','source/baselines/claude_formats.py')
add('claude_pairs.formula','Score formula on the same pairs (% right)',75.0,'','per pair','',68,'measured','source/baselines/claude_formats.py')
for k,a in (('lmin',39),('lmin_over_mean2',32),('lmin_over_variance',24)): add('rank_first.'+k,f'Samples where {k} ranks the best setting first (of 40)',a,'','count','','','measured','reproduce.py brightness','recorded images only')
with (P/'claims.csv').open('w',newline='',encoding='utf-8') as fh: w=csv.writer(fh); w.writerow('id what value images averaging limit starts status script caveat'.split()); w.writerows(rows)
print(len(rows),'claims'); [print(*r[:8],sep=' | ') for r in rows if r[0].split('.')[0] in ('corrected','uncorrected','claude_table') or r[0].endswith('.per_sample') or r[0].endswith('per_start')]
