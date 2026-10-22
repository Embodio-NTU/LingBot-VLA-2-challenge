import sqlite3,json,collections,bisect,sys
p=sys.argv[1]
c=sqlite3.connect('file:'+p+'?mode=ro',uri=True)
lo,hi=c.execute("select start,end from NVTX_EVENTS where text='S1_CAPTURE_WINDOW'").fetchone()
def merge(xs):
 out=[]
 for a,b in sorted((max(lo,a),min(hi,b)) for a,b in xs if a<hi and b>lo):
  if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
  else:out.append((a,b))
 return out
def dur(xs):return sum(b-a for a,b in merge(xs))/1e9
def overlap(a,b):
 a=merge(a);b=merge(b); i=j=0;out=[]
 while i<len(a) and j<len(b):
  s=max(a[i][0],b[j][0]);e=min(a[i][1],b[j][1])
  if e>s:out.append((s,e))
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return dur(out)
act=merge([x for t in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'] for x in c.execute('select start,end from '+t)])
idle=[]; last=lo
for a,b in act:
 if a>last:idle.append((last,a))
 last=max(last,b)
if last<hi:idle.append((last,hi))
loads=c.execute("select r.start,r.end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where s.value='cuLibraryLoadData'").fetchall()
phases=c.execute("select start,end,text,globalTid from NVTX_EVENTS where text is not null and text!='S1_CAPTURE_WINDOW' and end is not null").fetchall()
main=c.execute("select globalTid from NVTX_EVENTS where text='S1_CAPTURE_WINDOW'").fetchone()[0]
out={'capture_seconds':(hi-lo)/1e9,'main_thread':main,'gpu_idle_s':dur(idle),'overheads':{},'phase_kernels':{}}
for name,q in [('command_buffer_full','select start,end from CUPTI_ACTIVITY_KIND_OVERHEAD where overheadType=8'),('lazy_function_loading','select start,end from CUPTI_ACTIVITY_KIND_OVERHEAD where overheadType=7'),('profiler_overhead','select start,end from PROFILER_OVERHEAD')]:
 xs=c.execute(q).fetchall();out['overheads'][name]={'event_count':len(xs),'union_s':dur(xs),'during_gpu_idle_s':overlap(xs,idle),'during_library_load_s':overlap(xs,loads)}
# Correlate CUDA runtime launch with enclosing host NVTX phase, not GPU execution timestamps.
launches={corr:(a,b,tid) for a,b,tid,corr in c.execute('select start,end,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId is not null')}
ks=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0.]))
for a,b,corr,name in c.execute('select k.start,k.end,k.correlationId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName'):
 if a<lo or a>=hi:continue
 la=launches.get(corr)
 phase='unattributed'
 if la:
  candidates=[(e-s,n) for s,e,n,t in phases if t==la[2] and s<=la[0]<e]
  if candidates:phase=min(candidates)[1]
 kind=('BF16_direct_copy' if 'direct_copy_kernel_cuda' in name and 'BFloat16' in name else 'vol2col' if 'vol2col' in name else 'fill' if 'FillFunctor' in name else 'other')
 ks[phase][kind][0]+=1;ks[phase][kind][1]+=(b-a)/1e9
for phase,v in ks.items():out['phase_kernels'][phase]={k:{'count':x[0],'sum_kernel_s':x[1]} for k,x in v.items()}
# phase overhead slices.
for name in ['target_depth_VAE','condition_depth_VAE','RGB_VAE','LingBot_frozen_prefix','RGB_prefill','suffix_forward','backward_finite_gradient_accumulation','allreduce_clip_AdamW']:
 xs=[(a,b) for a,b,n,t in phases if n==name]
 buf=c.execute('select start,end from CUPTI_ACTIVITY_KIND_OVERHEAD where overheadType=8').fetchall()
 out.setdefault('phase_buffer_full_s',{})[name]=overlap(xs,buf)
print(json.dumps(out,indent=2))
