import sqlite3,json,collections,bisect,sys
from pathlib import Path
root=Path(sys.argv[1]);c=sqlite3.connect('file:'+str(root/'rank0_trace.sqlite')+'?mode=ro',uri=True)
window=c.execute("select n.start,n.end,n.globalTid from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value)=?",('S1_CAPTURE_WINDOW',)).fetchone();lo,hi,tid=window

def union(intervals):
 out=[]
 for a,b in sorted((max(a,lo),min(b,hi)) for a,b in intervals if b is not None and b>lo and a<hi):
  if b<=a:continue
  if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
  else:out.append([a,b])
 return out

def size(a):return sum(y-x for x,y in a)
def overlap(a,b):
 i=j=0;total=0
 while i<len(a) and j<len(b):
  total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return total
kernels=list(c.execute('select k.start,k.end,s.value,k.correlationId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where k.end>? and k.start<?',(lo,hi)))
copies=list(c.execute('select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where end>? and start<?',(lo,hi)))
memsets=list(c.execute('select start,end from CUPTI_ACTIVITY_KIND_MEMSET where end>? and start<?',(lo,hi)))
active=union([(x[0],x[1]) for x in kernels]+copies+memsets);idle=[];cursor=lo
for a,b in active:
 if a>cursor:idle.append([cursor,a])
 cursor=max(cursor,b)
if cursor<hi:idle.append([cursor,hi])
phase_rows=list(c.execute("select n.start,n.end,coalesce(n.text,s.value),n.globalTid from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end>? and n.start<? and coalesce(n.text,s.value)!='S1_CAPTURE_WINDOW'",(lo,hi)))
main=[(a,b,n) for a,b,n,t in phase_rows if t==tid and n and not n.startswith(('cub::','nccl','NCCL'))]
phases={name:union([(a,b) for a,b,n in main if n==name]) for name in {x[2] for x in main}}
apis=list(c.execute('select e.start,e.end,s.value,e.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME e join StringIds s on e.nameId=s.id where e.end>? and e.start<? and e.globalTid=?',(lo,hi,tid)))
api_summary={}
for a,b,n,_ in apis:
 d=api_summary.setdefault(n,dict(count=0,total_s=0.,max_ms=0.));d['count']+=1;d['total_s']+=(min(b,hi)-max(a,lo))/1e9;d['max_ms']=max(d['max_ms'],(b-a)/1e6)
phase_launches=collections.Counter()
for a,b,n,_ in apis:
 if 'LaunchKernel' in n:
  containing=[(y-x,name) for x,y,name in main if x<=a<y]
  phase_launches[min(containing)[1] if containing else 'outside_marked_phase']+=1
phase_stats={n:dict(host_seconds=size(iv)/1e9,gpu_idle_seconds=overlap(idle,iv)/1e9,kernel_launch_calls=phase_launches[n]) for n,iv in phases.items()}
long=[]
for a,b in sorted(idle,key=lambda x:x[1]-x[0],reverse=True)[:20]:
 mid=(a+b)//2;names=[(y-x,n) for x,y,n in main if x<=mid<y]
 calls=sorted([(min(b,y)-max(a,x),n) for x,y,n,_ in apis if y>a and x<b],reverse=True)
 long.append(dict(start_s=(a-lo)/1e9,duration_ms=(b-a)/1e6,host_phase=min(names)[1] if names else 'outside_marked_phase',overlapping_cuda_apis=[dict(name=n,overlap_ms=d/1e6) for d,n in calls[:3]]))
load_intervals=union([(a,b) for a,b,n,_ in apis if n=='cuLibraryLoadData'])
sync_intervals=union([(a,b) for a,b,n,_ in apis if 'Synchronize' in n])
launch_intervals=union([(a,b) for a,b,n,_ in apis if 'LaunchKernel' in n])
overhead=[]
for table in ('PROFILER_OVERHEAD','CUPTI_ACTIVITY_KIND_OVERHEAD'):
 overhead.extend(c.execute(f'select start,end from {table} where end>? and start<?',(lo,hi)))
nsys_epoch=c.execute('select utcEpochNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
stacks=json.loads((root/'python_stacks_rank0.json').read_text());counts=collections.Counter();idle_counts=collections.Counter();sampled=0
for row in stacks:
 relative=row['unix_ns']-nsys_epoch
 if not lo<=relative<=hi:continue
 sampled+=1;in_idle=any(a<=relative<b for a,b in idle)
 for t in row['threads']:
  if t['name']!='MainThread' or not t['stack']:continue
  frame=t['stack'][0];key=f"{Path(frame[0]).name}:{frame[1]}:{frame[2]}";counts[key]+=1
  if in_idle:idle_counts[key]+=1
result=dict(capture_seconds=(hi-lo)/1e9,gpu_active_seconds=size(active)/1e9,gpu_idle_seconds=size(idle)/1e9,gpu_idle_fraction=size(idle)/(hi-lo),kernel_count=len(kernels),kernel_union_seconds=size(union([(a,b) for a,b,_,_ in kernels]))/1e9,memcpy_union_seconds=size(union(copies))/1e9,memset_union_seconds=size(union(memsets))/1e9,nccl_kernel_union_seconds=size(union([(a,b) for a,b,n,_ in kernels if 'nccl' in n.lower()]))/1e9,idle_during_library_load_s=overlap(idle,load_intervals)/1e9,idle_during_sync_api_s=overlap(idle,sync_intervals)/1e9,idle_during_kernel_launch_api_s=overlap(idle,launch_intervals)/1e9,profiler_reported_overhead_union_s=size(union(overhead))/1e9,phase_stats=phase_stats,cuda_api_summary=api_summary,longest_idle_gaps=long,python_samples_in_window=sampled,python_main_stack_counts=counts.most_common(15),python_main_idle_stack_counts=idle_counts.most_common(15),limitations=['rank0 only; GPU idle means no traced kernel/memcpy/memset, not SM occupancy','first optimizer update: cold CUDA module loading is included','profiling and Python sampling perturb timing; use unprofiled benchmark for throughput','OSRT/per-thread call durations overlap and must not be summed as wall time'])
(root/'timeline_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('cuda_api_summary','longest_idle_gaps','python_main_stack_counts','python_main_idle_stack_counts')},indent=2))
print('LONG_GAPS',json.dumps(long[:6],indent=2));print('IDLE_STACKS',idle_counts.most_common(8))
