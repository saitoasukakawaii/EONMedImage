import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_cycle_resume import validate_payload,chain,_write,_files,_gen_files
from active_cycle_audit import expected_channels
from eonmedimage.exchange.bundle import digest

FIX={'period_s':.8,'phases':64,'cycles':3,'junctions':[[['0D',0],['1D',0]],[['1D',1],['3D',0]],[['3D',1],['0D',1]]],
     'max_global_inventory_drift_m3':1e-10}
ID={'ranks':1,'global_nodes':1,'channels':sorted(expected_channels({'network':[{'label':'b0001','M':2}]},1))}

def make(root,lo,hi):
    root.mkdir()
    gen=f'trials/trial-{hi}/checkpoint/generation_{hi}'
    t=FIX['period_s']*(hi/FIX['phases'])
    _write(root/'native-segment.json',{'first_phase':lo,'last_phase':hi,'time_s':t,'accepted_windows':hi-lo,'rejected_attempts':0,'native_generation':gen})
    (root/'checkpoint.txt').write_text(f'EONCOUPLE 1 {t} 3 3\nfixture test only\n')
    def port(i,p):return {'id':i,'inward_volume_m3':0.,'pressure_pa':p,'inward_work_j':0.}
    domains={d:{'volume_before_m3':1e-6,'volume_after_m3':1e-6,'ports':[port(0,1.),port(1,1.)]} for d in ('0D','1D','3D')}
    h={'rank':0,'ranks':1,'global_nodes':1,'channels':ID['channels']}
    with (root/'ledger.jsonl').open('w') as led,(root/'state_rank0.jsonl').open('w') as state:
        state.write(json.dumps(h)+'\n')
        for i in range(lo+1,hi+1):
            end=.8*(i/64)
            led.write(json.dumps({'phase_index':i,'t0':.8*((i-1)/64),'t1':end,'rejected':0,'domains':domains})+'\n')
            state.write(json.dumps({'phase_index':i,'time_s':end,'values':[0.]*len(ID['channels'])})+'\n')
    return gen,t

def test_segment_chain_checks_tamper_and_gaps(tmp_path):
    w=tmp_path/'work';w.mkdir();(w/'segments').mkdir();(w/'partition').mkdir()
    (w/'partition/rank0').write_text('partition fixture')
    _write(w/'identity.json',ID)
    prev=None
    for lo,hi in [(0,2),(2,4)]:
        root=w/'segments'/f'{lo:06d}-{hi:06d}'
        gen,t=make(root,lo,hi)
        g=w/gen;g.mkdir(parents=True)
        (g/'manifest').write_text(f'EONSim_checkpoint_v3 1 {hi} {t} .01\n')
        (g/'state_rank0.h5').write_bytes(b'fixture only')
        meta,_,audit=validate_payload(root,FIX,ID,lo,hi)
        _write(root/'receipt.json',{'schema':'eonmedimage.active-cycle-segment','version':1,
              'first_phase':lo,'last_phase':hi,'previous_receipt_sha256':prev,'identity_sha256':digest(w/'identity.json'),
              'files':_files(root),'partition_files':_files(w/'partition'),'native_generation':gen,
              'generation_files':_gen_files(w,gen,1,t),'audit':audit})
        prev=digest(root/'receipt.json')
    assert chain(w,ID,FIX)[1]==4
    (w/'.pending-interrupted').mkdir()
    assert chain(w,ID,FIX)[1]==4
    (w/'segments/000002-000004/checkpoint.txt').write_text('corrupt')
    with pytest.raises(ValueError,match='checksum'):chain(w,ID,FIX)

def test_payload_rejects_missing_phase_and_wrong_clock(tmp_path):
    root=tmp_path/'payload';make(root,0,2)
    assert validate_payload(root,FIX,ID,0,2)[2]['passed']
    p=root/'state_rank0.jsonl';p.write_text('\n'.join(p.read_text().splitlines()[:-1])+'\n')
    with pytest.raises(ValueError,match='incomplete'):validate_payload(root,FIX,ID,0,2)


def test_cross_segment_inventory_discontinuity_and_cumulative_drift(tmp_path):
    from active_cycle_resume import require_continuity
    root=tmp_path/'payload';make(root,0,2)
    initial,end=require_continuity(None,None,root,1e-10)
    assert initial==end
    with pytest.raises(ValueError,match='discontinuity'):
        require_continuity(initial,[1.1e-6,1e-6,1e-6],root,1e-10)
    with pytest.raises(ValueError,match='cumulative'):
        require_continuity([1.1e-6,1e-6,1e-6],end,root,1e-10)


def test_next_cycle_decision_from_complete_committed_states(tmp_path):
    from active_cycle_resume import assess_prefix
    f={**FIX,'periodic_relative':.001,'stable_comparisons_required':2,'phases':2,'cycles':4}
    segments=[]
    # Construct exact phase state records; no native runtime claim.
    for k in range(3):
        p=tmp_path/str(k);p.mkdir();segments.append(p)
        header={'rank':0,'ranks':1,'global_nodes':1,'channels':ID['channels']}
        with (p/'state_rank0.jsonl').open('w') as o:
            o.write(json.dumps(header)+'\n')
            for i in range(2*k+1,2*k+3):
                o.write(json.dumps({'phase_index':i,'time_s':.8*i/2,'values':[0.]*len(ID['channels'])})+'\n')
    assert assess_prefix([],0,ID,f)['next_end_phase']==2
    assert assess_prefix(segments[:2],4,ID,f)['state']=='NEED_MORE_CYCLES'
    assert assess_prefix(segments,5,ID,f)['state']=='PARTIAL_CYCLE'
    assert assess_prefix(segments,6,ID,f)['state']=='PERIODIC_CONVERGED'
    p=segments[-1]/'state_rank0.jsonl'
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    rows[-1]['values'][ID['channels'].index('3d.node.1.solid_d.1')]=1e-5
    p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    assert assess_prefix(segments,6,ID,f)['next_end_phase']==8
    assert assess_prefix(segments,6,ID,{**f,'cycles':3})['state']=='BUDGET_EXHAUSTED_NOT_CONVERGED'
