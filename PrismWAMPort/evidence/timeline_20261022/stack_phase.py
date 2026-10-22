import json,pathlib,sqlite3,collections,sys
p=pathlib.Path(sys.argv[1])
c=sqlite3.connect('file:'+str(p/'rank0_trace.sqlite')+'?mode=ro',uri=True)
base=c.execute('select utcEpochNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
main=c.execute("select globalTid from NVTX_EVENTS where text='S1_CAPTURE_WINDOW'").fetchone()[0]
phases=c.execute('select start,end,text from NVTX_EVENTS where text is not null and end is not null and globalTid=?',(main,)).fetchall()
counts=collections.defaultdict(collections.Counter)
for s in json.load(open(p/'python_stacks_rank0.json')):
 t=s['unix_ns']-base
 pp=[(b-a,name) for a,b,name in phases if a<=t<b and name!='S1_CAPTURE_WINDOW']
 phase=min(pp)[1] if pp else 'unmarked'
 for th in s['threads']:
  if th['name']!='MainThread':continue
  stack=th['stack'];top=stack[0]
  if 'conv.py' in top[0] or phase=='LingBot_frozen_prefix':
   sig=tuple((pathlib.Path(x[0]).name,x[1],x[2]) for x in stack[:10]);counts[phase][sig]+=1
out={phase:[{'count':n,'stack':sig} for sig,n in ct.most_common(4)] for phase,ct in counts.items()}
print(json.dumps(out,indent=2))
