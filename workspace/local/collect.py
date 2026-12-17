"""Save and book the answers of batches whose run was stopped (they are already paid for). collect.py TAG-PREFIX"""
import sys,json,time; sys.path[:0]=['.','scripts']
from baselines.claude_batch import Batch, STORE
B=Batch(0.0); rows=[json.loads(l) for l in open(STORE/'batches.jsonl')]; r=[r for r in rows if r['tag'].startswith(sys.argv[1])][-1]
booked=[json.loads(l)['tag'] for l in open(STORE/'spend.jsonl')]
if r['tag'] in booked: sys.exit(r['tag']+' already booked')
while (b:=B.client.messages.batches.retrieve(r['id'])).processing_status!='ended': time.sleep(10)
print(r['tag'],b.request_counts); m='claude-'+sys.argv[1].split(':')[0]+'-5-5'; got=[]
for x in B.client.messages.batches.results(r['id']):
    if x.result.type=='succeeded': got.append(B._save(STORE/'cache'/f'{x.custom_id}.json',(m,),x.result.message,.5))
B._book(got,r['tag'],0,'batch') if got else print('nothing billed')
