"""Builds local/probe_jump_molab.zip: the search, the job runner, the recorded-only spectra and the non-edge starts."""
import zipfile,csv,collections; from pathlib import Path
s=Path('local/probe_jump.py').read_text(encoding='utf-8').replace('"outputs/probe_jump/spectra.npz"','str(__import__("pathlib").Path(__file__).resolve().parent / "spectra.npz")')
if 'cfg["seed"] = CFG["seed"] + i' in s: s=s.replace('cfg["seed"] = CFG["seed"] + i','cfg["seed"] = base + i').replace('todo = [r for r in rows if','base = cfg["seed"] * 1000003; todo = [r for r in rows if')
assert 'base + i' in s and 'base = cfg' in s
rows=list(csv.DictReader(open('outputs/fixed_starts_inner.csv',encoding='utf-8'))); print(len(rows),'starts',rows[0])
by=collections.defaultdict(list); [by[r['volume_id']].append(r) for r in rows]; o=[]           # one start per sample in turn, so a partial run is already balanced
for i in range(max(map(len,by.values()))): o+=[by[v][i] for v in sorted(by) if i<len(by[v])]
t='volume_id,iz,ix,iy\n'+''.join(f"{r['volume_id']},{r['iz']},{r['ix']},{r['iy']}\n" for r in o)
with zipfile.ZipFile('local/probe_jump_molab.zip','w',zipfile.ZIP_DEFLATED) as z: z.writestr('probe_jump.py',s); z.write('local/probe_jump_job.py','probe_jump_job.py'); z.write('local/probe_jump_start.py','start.py'); z.write('outputs/probe_jump/spectra.npz','spectra.npz'); z.writestr('starts.csv',t)
print(Path('local/probe_jump_molab.zip').stat().st_size/1e6,'MB')
