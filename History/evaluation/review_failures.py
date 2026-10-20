"""Blinded visual review sheets; never infer failure labels from model or score."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap
from PIL import Image,ImageDraw
import numpy as np
from History.evaluation.report import collect
from History.evaluation.statistics import paired,key,unique_valid

CATEGORIES=('perception_wrong_target','distractor','position_offset','jitter_intent_switch','other')


def paired_categories(index,annotations,history_group,control_group):
    """Describe same-scene outcome transitions after blinded annotation is complete."""
    if history_group==control_group:raise ValueError('Two distinct groups are required')
    by_id={annotation['review_id']:annotation for annotation in annotations}
    failures={(item['row']['group'],key(item['row'])):by_id[item['review_id']]['category']
              for item in index['failures']}
    selected={group:[row for row in index['cohort'] if row['group']==group]
              for group in (history_group,control_group)}
    if not all(selected.values()):raise ValueError('Both comparison groups must be present')
    if any(row['setting']!='randomized' or row['status']!='valid'
           for group_rows in selected.values() for row in group_rows):
        raise ValueError('Failure review compares randomized valid episodes only')
    maps={group:unique_valid(group_rows) for group,group_rows in selected.items()}
    success=paired(selected[history_group],selected[control_group])
    if not success['n']:raise ValueError('No paired randomized scenes')
    labels={}
    for group,group_rows in selected.items():
        for row in group_rows:
            identity=(group,key(row))
            label='success' if row['success'] else failures.get(identity)
            if label not in ('success',)+CATEGORIES:raise ValueError('Unannotated failed episode')
            labels[identity]=label
    outcomes=('success',)+CATEGORIES
    transitions={control_label:{history_label:0 for history_label in outcomes} for control_label in outcomes}
    for scene in sorted(set(maps[history_group])&set(maps[control_group])):
        transitions[labels[control_group,scene]][labels[history_group,scene]]+=1
    gains={category:transitions[category]['success'] for category in CATEGORIES}
    losses={category:transitions['success'][category] for category in CATEGORIES}
    if sum(gains.values())!=success['wins'] or sum(losses.values())!=success['losses']:
        raise ValueError('Category transitions disagree with paired success changes')
    changes={}
    for category in CATEGORIES:
        encoded={group:[dict(row,success=int(labels[group,key(row)]==category)) for row in group_rows]
                 for group,group_rows in selected.items()}
        comparison=paired(encoded[history_group],encoded[control_group])
        changes[category]=dict(paired_n=comparison['n'],
            history_rate=comparison['a_success'],control_rate=comparison['b_success'],
            delta=comparison['delta'],delta_ci=comparison['delta_ci'],
            mcnemar_exact_p=comparison['mcnemar_exact_p'])
    return dict(history_group=history_group,control_group=control_group,paired_success=success,
                matrix_rows_control_columns_history=transitions,control_failures_becoming_success=gains,
                control_successes_becoming_failure=losses,history_minus_control_category_prevalence=changes,
                interpretation='Descriptive same-scene behavior transitions; ambiguous failures are retained. '
                'Category intervals are exploratory, without multiplicity correction; no internal-cause claim.')


def pending_reviews(index,previous_annotations,limit=None):
    """Select unseen anonymous IDs while retaining the full cohort for audit."""
    if limit is not None and limit<1:raise ValueError('max-new must be positive')
    previous={}
    for path in previous_annotations:
        for row in json.loads(Path(path).read_text()):
            if row['review_id'] in previous:raise ValueError('Duplicate previous annotation')
            if row.get('category') not in CATEGORIES or row.get('confidence') not in ('high','medium','low') or not row.get('note'):
                raise ValueError('Previous annotation is not complete')
            if row['category']!='other' and not row.get('evidence_steps'):raise ValueError('Previous annotation lacks visual evidence')
            previous[row['review_id']]=row
    expected={r['review_id'] for r in index}
    if set(previous)-expected:raise ValueError('Previous annotations belong to another cohort')
    remaining=[r for r in index if r['review_id'] not in previous]
    selected=remaining if limit is None else remaining[:limit]
    return selected,dict(total_failures=len(index),previously_annotated=len(previous),new_sheets=len(selected),
                         pending_before_this_batch=len(remaining),pending_after_this_batch=len(remaining)-len(selected),
                         previous_annotations=[dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in previous_annotations])


def frames(video,indices,width=320,height=240):
    select='+'.join(f'eq(n\\,{i})' for i in indices)
    proc=subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vf',f'select={select},scale={width}:{height}',
                         '-vsync','0','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True)
    size=width*height*3
    if len(proc.stdout)!=len(indices)*size:raise ValueError('Review frame count mismatch')
    return np.frombuffer(proc.stdout,np.uint8).reshape(len(indices),height,width,3)


def prepare(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rows,sources,health=collect(a.root,a.group,not a.progress)
    cohort=[r for r in rows if r['setting']=='randomized' and r['status']=='valid']
    failures=[r for r in cohort if not r['success']]
    index=[]
    for row in failures:
        identity=json.dumps({k:row[k] for k in ['group','task','setting','seed','case_sha256']},sort_keys=True)
        blind=hashlib.sha256(('history-failure-review-v1:'+identity).encode()).hexdigest()[:16]
        index.append(dict(review_id=blind,row=row))
    index.sort(key=lambda r:r['review_id'])
    (out/'private_index.json').write_text(json.dumps(dict(sources=sources,health=health,cohort=cohort,failures=index),indent=2)+'\n')
    selected,progress=pending_reviews(index,a.previous_annotations or [],a.max_new)
    (out/'review_progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    template=[]
    for item in selected:
        blind=item['review_id'];row=item['row'];video=Path(row['job_dir'])/'rollout.mp4'
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                                'stream=nb_frames,width,height','-of','json',str(video)],text=True))['streams'][0]
        count=int(meta['nb_frames']);chosen=sorted(set(np.linspace(0,count-1,min(24,count),dtype=int).tolist()))
        images=frames(video,chosen)
        sheet=Image.new('RGB',(1280,110+270*((len(images)+3)//4)),color='white');draw=ImageDraw.Draw(sheet)
        heading=f"Review {blind} | task {row['task']} | frame number = completed outer-action count"
        draw.text((12,8),heading,fill='black')
        for n,line in enumerate(textwrap.wrap(row.get('instruction',''),160)):
            draw.text((12,30+15*n),line,fill='black')
        for i,(frame,number) in enumerate(zip(images,chosen)):
            x=i%4*320;y=110+i//4*270
            draw.text((x+4,y),f'outer step {number}',fill='black')
            sheet.paste(Image.fromarray(frame),(x,y+20))
        sheet.save(out/(blind+'.jpg'),quality=90)
        template.append(dict(review_id=blind,category=None,confidence=None,evidence_steps=[],note='',
                             sheet=blind+'.jpg',requires_video_review=False))
    (out/'annotations_template.json').write_text(json.dumps(template,indent=2)+'\n')
    (out/'README.md').write_text('# Blinded failure review\n\n'+
        'Inspect every sheet before labeling. Do not infer category from task, model identity or score. '+
        'The private index is for aggregation after annotation. Step labels are outer-action indices, not physical seconds.\n\n'+
        'Categories: perception_wrong_target; distractor; position_offset; jitter_intent_switch; other. '+
        'Unclear evidence belongs in other with an uncertainty note. At least one observed step and a behavior description are required. '+
        'Repeated-motion claims need consecutive frames/video inspection; sparse stills alone cannot prove jitter.\n')
    print('FAILURE_REVIEW_READY',json.dumps(progress),str(out))


def summarize(a):
    root=Path(a.review);index=json.loads((root/'private_index.json').read_text())
    annotations=json.loads(Path(a.annotations).read_text());by_id={r['review_id']:r for r in annotations}
    expected={r['review_id'] for r in index['failures']}
    if len(by_id)!=len(annotations) or set(by_id)!=expected:raise ValueError('Every failure must have exactly one annotation')
    groups={}
    for row in index['cohort']:
        g=groups.setdefault(row['group'],dict(valid_episodes=0,successes=0,failures=0,categories={c:0 for c in CATEGORIES},uncertain=0))
        g['valid_episodes']+=1;g['successes']+=row['success'];g['failures']+=1-row['success']
    for item in index['failures']:
        ann=by_id[item['review_id']]
        if ann['category'] not in CATEGORIES or ann['confidence'] not in ('high','medium','low') or not ann['note']:
            raise ValueError('Incomplete visual annotation')
        if ann['category']!='other' and not ann['evidence_steps']:raise ValueError('A specific failure category needs visual step evidence')
        g=groups[item['row']['group']];g['categories'][ann['category']]+=1;g['uncertain']+=ann['confidence']=='low'
    for g in groups.values():
        g['category_rates_all_valid']={c:n/g['valid_episodes'] for c,n in g['categories'].items()}
        if sum(g['categories'].values())!=g['failures']:raise ValueError('Failure counts do not sum')
    report=dict(groups=groups,reviewer=a.reviewer,annotation_sha256=hashlib.sha256(Path(a.annotations).read_bytes()).hexdigest(),
                method='blinded single primary behavior category; not proof of internal perception or intent causality')
    comparison=getattr(a,'compare_groups',None)
    if comparison:report['paired_categories']=paired_categories(index,annotations,*comparison)
    with Path(a.output).open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report,indent=2))


def segment(a):
    """Inspect consecutive outer-action frames without revealing model identity."""
    root=Path(a.review)
    index=json.loads((root/'private_index.json').read_text())
    matches=[r for r in index['failures'] if r['review_id']==a.review_id]
    if len(matches)!=1:raise ValueError('Unknown or duplicate review ID')
    if a.start<0 or not 1<=a.count<=48 or a.stride<1:
        raise ValueError('Require start >= 0, count 1..48 and stride >= 1')
    row=matches[0]['row'];video=Path(row['job_dir'])/'rollout.mp4'
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                            'stream=nb_frames','-of','json',str(video)],text=True))['streams'][0]
    count=int(meta['nb_frames'])
    chosen=list(range(a.start,min(count,a.start+a.count*a.stride),a.stride))
    if not chosen:raise ValueError('Requested segment starts after the last recorded frame')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    images=frames(video,chosen)
    sheet=Image.new('RGB',(1280,110+270*((len(images)+3)//4)),color='white');draw=ImageDraw.Draw(sheet)
    draw.text((12,8),f'Review {a.review_id} | task {row["task"]} | stride {a.stride} outer action(s)',fill='black')
    for n,line in enumerate(textwrap.wrap(row.get('instruction',''),160)):
        draw.text((12,30+15*n),line,fill='black')
    for i,(frame,number) in enumerate(zip(images,chosen)):
        x=i%4*320;y=110+i//4*270
        draw.text((x+4,y),f'outer step {number}',fill='black')
        sheet.paste(Image.fromarray(frame),(x,y+20))
    sheet.save(out/'segment.jpg',quality=90)
    proof=dict(review_id=a.review_id,outer_steps=chosen,consecutive=a.stride==1,
               total_video_frames=count,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    (out/'evidence.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--root',action='append',required=True);prep.add_argument('--group',action='append')
    prep.add_argument('--output',required=True);prep.add_argument('--progress',action='store_true')
    prep.add_argument('--previous-annotations',action='append',help='Completed earlier batch; IDs must remain in this cohort')
    prep.add_argument('--max-new',type=int,help='Prepare at most this many unseen failures, in anonymous ID order')
    summary=sub.add_parser('summarize')
    for key in ['review','annotations','reviewer','output']:summary.add_argument('--'+key,required=True)
    summary.add_argument('--compare-groups',nargs=2,metavar=('HISTORY','CONTROL'),
                         help='Add paired outcome transitions and category-prevalence differences')
    seg=sub.add_parser('segment')
    for key in ['review','review-id','output']:seg.add_argument('--'+key,required=True)
    seg.add_argument('--start',type=int,required=True);seg.add_argument('--count',type=int,default=24)
    seg.add_argument('--stride',type=int,default=1)
    a=p.parse_args()
    {'prepare':prepare,'summarize':summarize,'segment':segment}[a.command](a)
