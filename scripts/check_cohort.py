"""Verify union of historical exact-mask receipts and targeted reruns."""
import argparse
import json
from pathlib import Path

def verify(history,rerun):
    h=json.loads(Path(history).read_text(encoding='utf-8'))
    r=json.loads(Path(rerun).read_text(encoding='utf-8'))
    if r.get('rehost_revision')!=h['revision']: raise ValueError('cohort revision mismatch')
    old=h['passed']; new=r['cases']; failed=h['failed']
    if {x['case'] for x in new}!={x['case'] for x in failed}: raise ValueError('rerun scope differs from failed cases')
    allrows=old+new
    if sorted(x['case'] for x in allrows)!=list(range(1,41)): raise ValueError('missing or duplicate cases')
    good=0; bad=[]; errors=[]
    for row in allrows:
        values=row.get('results',{})
        passed=set(values)=={'true','false'} and all(v.get('pass') and v['io_dice']==1. and abs(v['surface_relative_error'])<=.05 and v['open_edges']==0 and v['nonmanifold_edges']==0 for v in values.values())
        if passed: good+=1; errors.extend(abs(v['surface_relative_error']) for v in values.values())
        else: bad.append(row['case'])
    return {'cases':40,'passed_cases':good,'failed_cases':bad,'historically_reused_cases':len(old),
            'rerun_cases':len(new),'max_passing_relative_volume_error':max(errors),
            'all_pass':not bad,'scope':'reference masks and representation-only compaction, not segmentation accuracy'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('history'); p.add_argument('rerun'); p.add_argument('output'); a=p.parse_args()
    out=verify(a.history,a.rerun); Path(a.output).write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2)); raise SystemExit(0 if out['all_pass'] else 1)
