"""Build a metadata-only clean subset from the reviewed workbook and verified seen text.

Input clean-semantics.json is exported by export_clean.py. No images are copied.
"""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
COLORS = r'black|white|red|green|blue|yellow|orange|purple|pink|brown|gray|grey|beige|silver|gold|golden|teal|cyan|magenta|coral|tan|navy|maroon'
OBJECTS = {
    'bottle': r'(?:pill)?bottle', 'block': r'(?:wooden)?block',
    'hammer': r'hammer', 'alarmclock': r'alarm[- ]?clock', 'bell': r'bell',
    'bin': r'(?:trash|dust)?bin', 'roller': r'roller|rolling (?:tool|pin)',
    'microphone': r'microphone|mic', 'mug': r'mug', 'pot': r'(?:kitchen)?pot',
    'can': r'can', 'playingcards': r'playingcards?|cards? (?:box|holder)|cards? pack',
    'stapler': r'stapler', 'laptop': r'laptop', 'microwave': r'microwave',
    'toycar': r'toycar|(?:toy )?car', 'phone': r'phone', 'soap': r'soap',
    'bread': r'bread', 'burger': r'hamburg(?:er)?|burger', 'fries': r'fries',
    'bowl': r'bowl', 'cup': r'cup', 'shoe': r'shoe|sneaker', 'fan': r'fan',
    'mouse': r'mouse', 'bottlecap': r'bottlecap|bottle cap',
    'container': r'container', 'remotecontrol': r'remote[- ]?control',
    'coffeebox': r'coffee[- ]?box|box for coffee', 'rubikscube': r'rubikscube|rubik.s cube|puzzle cube',
    'paymentsign': r'paymentsign|payment sign', 'scanner': r'scanner',
    'teabox': r'tea[- ]?(?:box|container)', 'seal': r'seal', 'switch': r'switch',
}
FIXTURES = r'\b(?:shoe[- ]?box|phone[- ]?stand|phone rack|displaystand|display stand|electronicscale|electronic scale|plasticbox|breadbasket|basket|rack|coaster|plate|skillet|tray|mat|pad|cabinet|drawer)\b'
OBJECT_RX = {k: re.compile(r'\b(?:' + v + r')s?\b', re.I) for k, v in OBJECTS.items()}
# Only manipulated objects, not destination fixtures. Dynamic tasks infer the first
# object per clause, then aggregate evidence across all seen paraphrases.
TARGETS = {
 'adjust_bottle':['bottle'], 'beat_block_hammer':['hammer'], 'blocks_ranking_rgb':['block'],
 'blocks_ranking_size':['block'], 'click_alarmclock':['alarmclock'], 'click_bell':['bell'],
 'dump_bin_bigbin':['bin'], 'grab_roller':['roller'], 'handover_block':['block'],
 'handover_mic':['microphone'], 'hanging_mug':['mug'], 'lift_pot':['pot'],
 'move_can_pot':['can'], 'move_pillbottle_pad':['bottle'], 'move_playingcard_away':['playingcards'],
 'move_stapler_pad':['stapler'], 'open_laptop':['laptop'], 'open_microwave':['microwave'],
 'pick_diverse_bottles':['bottle'], 'pick_dual_bottles':['bottle'],
 'place_bread_basket':['bread'], 'place_bread_skillet':['bread'],
 'place_burger_fries':['burger','fries'], 'place_can_basket':['can'],
 'place_cans_plasticbox':['can'], 'place_container_plate':['bowl','cup'],
 'place_dual_shoes':['shoe'], 'place_empty_cup':['cup'], 'place_fan':['fan'],
 'place_mouse_pad':['mouse'], 'place_phone_stand':['phone'], 'place_shoe':['shoe'],
 'press_stapler':['stapler'], 'put_bottles_dustbin':['bottle'], 'rotate_qrcode':['paymentsign'],
 'scan_object':['teabox'], 'stack_blocks_three':['block'], 'stack_blocks_two':['block'],
 'stack_bowls_three':['bowl'], 'stack_bowls_two':['bowl'], 'stamp_seal':['seal'], 'turn_switch':['switch'],
}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workbook_rows(path):
    with zipfile.ZipFile(path) as z:
        strings = [''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si', NS)]
        sheets = ET.fromstring(z.read('xl/workbook.xml')).findall('s:sheets/s:sheet', NS)
        sheet = next(s for s in sheets if s.get('name') == '任务结论')
        relid = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        rel = next(r for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels')) if r.get('Id') == relid)
        name = rel.get('Target').lstrip('/')
        if not name.startswith('xl/'): name = 'xl/' + name
        result = []
        for row in ET.fromstring(z.read(name)).findall('.//s:sheetData/s:row', NS):
            cells = {}
            for c in row:
                v = c.find('s:v', NS)
                if v is not None:
                    value = strings[int(v.text)] if c.get('t') == 's' else v.text
                else:
                    value = ''.join(c.itertext()) if c.get('t') == 'inlineStr' else ''
                cells[re.sub(r'\d', '', c.get('r'))] = value
            if cells.get('A') in ('P1', 'P2'):
                result.append(dict(row=int(row.get('r')), tier=cells['A'], task=cells['B'], setting=cells['C']))
        return result


def family(task):
    if task.startswith(('stack_', 'blocks_ranking')): return 'stack_order'
    if task.startswith(('click_', 'press_', 'stamp_', 'turn_')): return 'contact_actuation'
    if task.startswith('open_'): return 'articulation'
    if task.startswith('handover_'): return 'handover'
    if task.startswith(('pick_', 'grab_', 'lift_')): return 'grasp_lift'
    if task.startswith('place_a2b'): return 'spatial_relation'
    if task in ('adjust_bottle', 'rotate_qrcode', 'place_fan'): return 'orientation'
    if task == 'scan_object': return 'tool_scan'
    if task == 'beat_block_hammer': return 'tool_strike'
    if task == 'dump_bin_bigbin': return 'pour'
    if task == 'hanging_mug': return 'hang'
    return 'pick_place'


def semantics(task, seen):
    categories, colors = Counter(), Counter()
    allowed = TARGETS.get(task)
    for text in seen:
        text = re.sub(FIXTURES, 'destinationfixture', text, flags=re.I)
        # Separate destination clauses before extracting object-associated colours.
        clauses = re.split(r'\b(?:onto|into|on|to|beside|next to|left of|right of|then|after|before|and|using|press|stamp|mark)\b|[,;]', text.lower())
        found_categories, found_colors = set(), set()
        for clause in clauses:
            matches = [(m.start(), k) for k, rx in OBJECT_RX.items() for m in rx.finditer(clause)]
            matches += [(m.start(), 'fixture') for m in re.finditer(r'\bdestinationfixture\b',clause)]
            matches.sort()
            if not matches: continue
            if allowed:
                selected = {k for _, k in matches if k in allowed}
            else:
                selected = {k for _, k in matches if k != 'fixture'}
                selected = {next(k for _, k in matches if k != 'fixture')} if selected else set()
            if not selected: continue
            found_categories.update(selected)
            # Mixed noun clauses are ambiguous: keep category but do not assign colour.
            if len({k for _, k in matches}) == 1:
                found_colors.update(re.findall(r'\b(' + COLORS + r')\b', clause))
            if allowed is None:
                break  # first manipulated object; later nouns describe a destination
        categories.update(found_categories)
        colors.update({'gray' if c == 'grey' else 'gold' if c == 'golden' else c for c in found_colors})
    cat = categories.most_common(1)[0][0] if categories else 'unspecified'
    # Multi-object signatures and fixed RGB tasks retain multiple colours.
    if allowed and len(allowed) > 1:
        cat = '+'.join(sorted(k for k in allowed if categories[k])) or 'unspecified'
    if colors:
        peak = max(colors.values())
        significant = sorted(c for c, n in colors.items() if n >= max(3, peak * .5))
        color = '+'.join(significant) if significant else 'unspecified'
    else:
        color = 'unspecified'
    return cat, color, dict(categories), dict(colors)


def bounded_inverse(count, average):
    return max(.8, min(1.25, (average / count) ** .5))


def build(workbook, clean, out, repo):
    rows = workbook_rows(workbook)
    tier = {}
    for r in rows:
        tier[r['task']] = min(tier.get(r['task'], 'P2'), r['tier'])
    official = {line.split()[1] for line in (repo/'Training/data/train_clean.txt').read_text().splitlines()}
    if not tier or not set(tier) <= official: raise ValueError('Unknown or empty task selection')
    raw = {t['task']: t for t in json.loads(clean.read_text())}
    tasks = []
    for name in sorted(tier):
        source = raw[name]
        if {e['episode'] for e in source['episodes']} != set(range(50)): raise ValueError(name)
        manifest = json.loads((repo/f'Training/data/clean_episodes_{name}.manifest.json').read_text())
        approved = {e['episode']: e['instructions_sha256'] for e in manifest['episodes']}
        episodes = []
        for e in sorted(source['episodes'], key=lambda e: e['episode']):
            if approved[e['episode']] != e['instructions_sha256']: raise ValueError('Instruction provenance mismatch')
            cat, color, cats, colors = semantics(name, e['seen'])
            episodes.append({k: e[k] for k in ('episode','from','to','length','instructions_sha256')} | {
                'target_category':cat, 'target_colors':color, 'category_evidence':cats, 'color_evidence':colors})
        # Colour and object-category corrections are subordinate and bounded.
        cat_counts = Counter(e['target_category'] for e in episodes)
        color_counts = Counter(e['target_colors'] for e in episodes if e['target_colors'] != 'unspecified')
        for e in episodes:
            a = bounded_inverse(cat_counts[e['target_category']],50/len(cat_counts))
            b = bounded_inverse(color_counts[e['target_colors']],sum(color_counts.values())/len(color_counts)) if e['target_colors'] != 'unspecified' else 1.
            e['semantic_factor'] = max(.8,min(1.25,(a*b)**.5))
        z = sum(e['semantic_factor'] for e in episodes)
        for e in episodes: e['conditional_probability'] = e['semantic_factor']/z
        tasks.append(dict(task=name,tier=tier[name],family=family(name),frames=source['info'],episodes=episodes))
    # Preserve tier budgets (4*N_P1 : 1*N_P2) exactly; modest family balancing
    # cannot promote a P2 task above a P1 task.
    for p, base in (('P1',4.),('P2',1.)):
        group=[t for t in tasks if t['tier']==p]; counts=Counter(t['family'] for t in group)
        for t in group:t['family_factor']=bounded_inverse(counts[t['family']],len(group)/len(counts))
        z=sum(t['family_factor'] for t in group)
        for t in group:t['weight']=base*len(group)*t['family_factor']/z
    z=sum(t['weight'] for t in tasks)
    for t in tasks:t['probability']=t['weight']/z
    assert min(t['weight'] for t in tasks if t['tier']=='P1') > max(t['weight'] for t in tasks if t['tier']=='P2')
    result={'version':1,'source_workbook':workbook.name,'workbook_sha256':digest(workbook),'sheet':'任务结论',
            'selection_rule':'P1 union P2; overlap promoted to P1; no evaluation episode IDs used',
            'source_rows':rows,'base_task_weights':{'P1':4.,'P2':1.},
            'balance_bounds':[.8,1.25],'tasks':tasks}
    out.mkdir(parents=True,exist_ok=True)
    (out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (out/'tasks.txt').write_text(''.join('robotwin '+t['task']+'\n' for t in tasks))
    summary={'task_counts':dict(Counter(t['tier'] for t in tasks)), 'episodes':len(tasks)*50,
             'frames':sum(t['frames'] for t in tasks),'tier_probability':{p:sum(t['probability'] for t in tasks if t['tier']==p) for p in ('P1','P2')},
             'unspecified_color_episodes':sum(e['target_colors']=='unspecified' for t in tasks for e in t['episodes'])}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'task_weights.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['task','tier','family','weight','probability','episodes','frames','object_categories','color_signatures','unspecified_color_episodes'])
        for t in tasks:
            writer.writerow([t['task'],t['tier'],t['family'],t['weight'],t['probability'],50,t['frames'],len({e['target_category'] for e in t['episodes']}),len({e['target_colors'] for e in t['episodes']}),sum(e['target_colors']=='unspecified' for e in t['episodes'])])
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--workbook',type=Path,required=True);p.add_argument('--clean',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('Training/data/hard_p1p2_v6'))
    a=p.parse_args();build(a.workbook,a.clean,a.output,Path(__file__).resolve().parents[2])
