# Runs the packed molab file here on the CPU with tiny settings, to catch mistakes before anyone uploads it.
import sys,re,os; from pathlib import Path
t=Path('local/molab_search.py').read_text(); o=sys.argv[1].replace('\\','/'); os.environ.update(BANKS=o+'/fakebanks',OUTJ=o+'/smoke.jsonl',BATCH='8',CUDA_VISIBLE_DEVICES='')
t=t.replace('/marimo/',o+'/').replace("{'A': (0, 4), 'B': (4, 16)}","{'A': (0, 1), 'B': (1, 2)}").replace('range(3000)','range(60)').replace('tuner(\'best\', 300, 150,','tuner(\'best\', 3, 5,').replace('for a in np.ndindex(*SH[v])]','for a in list(np.ndindex(*SH[v]))[:1]]').replace('(0.0, 3.0, 6.0)','(0.0, 3.0)').replace("DEFAULTS = json.loads(","DEFAULTS = {**json.loads(",1)
t=re.sub(r"(DEFAULTS = \{\*\*json\.loads\('.*?'\))",r"\1, 'images': 3}",t,count=1).replace("p.get('guesses', 4000)","p.get('guesses', 300)").replace('np.repeat(np.arange(len(train)), 8','np.repeat(np.arange(len(train)), 8')
sys.argv=['x']; exec(compile(t,'m','exec'),dict(__name__='__main__'))
