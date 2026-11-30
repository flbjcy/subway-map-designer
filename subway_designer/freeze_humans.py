"""Apply documented visual decisions and freeze only reviewed, passing samples."""
import argparse, hashlib, json
from pathlib import Path
from .curate_humans import group, RESERVED, DEV

VISUAL_REJECT={
 'dalian__baidu':'Long curved/irregular sections dilute the intended straight-route style',
 'ezhou__baidu':'Unnecessary shallow deviations dominate this simple single-route example',
 'nanning__amap':'Prominent non-octilinear diagonals and curved sections',
 'xuchang__amap':'Long off-axis sections in an otherwise trivial network',
 'ametro__irkutsk__metro':'Dense parallel compression unsuitable as a complete network layout',
}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--candidates',type=Path,required=True);ap.add_argument('--geographic',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    assert not a.output.exists(),'Never overwrite frozen data';a.output.mkdir(parents=True)
    source=json.loads((a.candidates/'manifest.json').read_text());m=dict(train={},validation={},records={},geographic_train={},geographic_validation={},reserved=sorted(RESERVED),development=sorted(DEV),audit=[],launch_ready=False,
      scope=source['scope'],visual_review='All 42 full-network candidates and 107 motif candidates inspected in contact sheets. Further strict motif alignment gate applied. This is geometry/source-consistency review, not current operator certification.')
    for key,record in source['records'].items():
        reason=VISUAL_REJECT.get(key);metrics=record['metrics']
        if record['kind']=='local_induced_motif' and (metrics['axis_fraction']<.95 or metrics['mean_axis_error']>.75):reason='Stricter local-motif alignment gate after visual review'
        if reason:m['audit'].append(dict(key=key,status='rejected',reason=reason));continue
        data=json.loads((a.candidates/(key+'.json')).read_text());data['colors']=['#'+x.lstrip('#').zfill(6) for x in data['colors']]
        city=group(data['city']);assert city not in RESERVED;data['city']=city
        split='validation' if city in DEV else 'train';(a.output/(key+'.json')).write_text(json.dumps(data,ensure_ascii=False))
        m[split].setdefault(city,[]).append(key);m['records'][key]=dict(record,city=city,split=split,visual_review='passed',sha256=hashlib.sha256((a.output/(key+'.json')).read_bytes()).hexdigest())
    gm=json.loads((a.geographic/'manifest.json').read_text())
    for split in ['train','validation']:
        for city,keys in gm[split].items():
            city=group(city)
            if city in RESERVED:continue
            dest='geographic_validation' if city in DEV or split=='validation' else 'geographic_train'
            for key in keys:
                d=json.loads((a.geographic/(key+'.json')).read_text());d['city']=city
                assert d['geo']==d['target'],'Geographic pool must not contain human targets'
                name='geo__'+key;(a.output/(name+'.json')).write_text(json.dumps(d,ensure_ascii=False));m[dest].setdefault(city,[]).append(name)
                m['records'][name]=dict(city=city,split=dest,kind='geographic_only',paired=False,source='previously_reconciled_geographic',sha256=hashlib.sha256((a.output/(name+'.json')).read_bytes()).hexdigest())
    train=set(m['train'])|set(m['geographic_train']);valid=set(m['validation'])|set(m['geographic_validation'])
    assert not train&valid and not (train|valid)&RESERVED
    train_ids={s for bank in ['train','geographic_train'] for keys in m[bank].values() for k in keys for s in json.loads((a.output/(k+'.json')).read_text())['station_ids']}
    valid_ids={s for bank in ['validation','geographic_validation'] for keys in m[bank].values() for k in keys for s in json.loads((a.output/(k+'.json')).read_text())['station_ids']}
    assert not train_ids&valid_ids,'Cross-split station identities'
    m['launch_ready']=True
    m['source_candidate_manifest_sha256']=hashlib.sha256((a.candidates/'manifest.json').read_bytes()).hexdigest()
    m['rejected_source_audit_sha256']=hashlib.sha256((a.candidates/'audit.json').read_bytes()).hexdigest()
    (a.output/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
    print(json.dumps({bank:dict(cities=len(m[bank]),records=sum(map(len,m[bank].values()))) for bank in ['train','validation','geographic_train','geographic_validation']},indent=2))

if __name__=='__main__':main()
