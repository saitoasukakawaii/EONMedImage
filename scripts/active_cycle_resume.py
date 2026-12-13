"""Immutable, same-workspace active-cycle segment journal (Linux/POSIX).

Each successful native segment is validated and published by atomic directory
rename. Native FSI generations and partition stay in the same workspace.
Failed or interrupted segments never change the committed prefix. The wrapper
does not delete scratch, transport checkpoints across rank counts, or extend
the reviewed solver horizon. Single writer; no promise of power-loss recovery
inside the native HDF5 writer. No patient data or background service.
"""
import argparse
from contextlib import contextmanager
try:
    import fcntl
except ImportError:  # pure evidence checks remain available on Windows
    fcntl=None
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import numpy as np
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.ale_ports import verify_ale
from eonmedimage.exchange.native_cardio1d import verify_native
from eonmedimage.exchange.coupling_ledger import audit_ledger
from active_cycle_audit import expected_channels,phase_comparison

SCHEMA='eonmedimage.active-cycle-journal'
SEGMENT='eonmedimage.active-cycle-segment'
GEN=re.compile(r'trials/trial-[0-9]+/checkpoint/generation_[0-9]+')
NAME=re.compile(r'(\d{6})-(\d{6})')


def _load(path):
    def pairs(x):
        d=dict(x)
        if len(d)!=len(x):raise ValueError('duplicate JSON key')
        return d
    def bad(_):raise ValueError('nonfinite JSON')
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=bad)


def _rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():raise ValueError('empty JSONL record')
            yield json.loads(line,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSONL')))


def _safe(path,root):
    path=Path(path)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('unsafe journal path')
    for p in path.relative_to(root).parents:
        if (root/p).is_symlink():raise ValueError('symlink in journal path')
    return path


def _files(root):
    if root.is_symlink() or not root.is_dir():raise ValueError('missing safe evidence directory')
    out={}
    for p in sorted(root.rglob('*')):
        _safe(p,root)
        if p.is_file():out[p.relative_to(root).as_posix()]=digest(p)
        elif not p.is_dir():raise ValueError('unsupported evidence filesystem object')
    if not out:raise ValueError('empty evidence directory')
    return out


def _sync_dir(path):
    fd=os.open(path,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def _write(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


@contextmanager
def lock(workspace):
    if fcntl is None:raise RuntimeError('native journal writer requires Linux/POSIX flock')
    workspace.mkdir(parents=True,exist_ok=True)
    if workspace.is_symlink():raise ValueError('unsafe workspace')
    fd=os.open(workspace/'.journal.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield fd
    finally:os.close(fd)


def fixture_identity(root):
    verify_ale(root/'mesh',root/'ale');verify_native(root/'native')
    f=_load(root/'fixture.json')
    links={'native_fsi_manifest_sha256':'ale/manifest.json','native_1d_manifest_sha256':'native/manifest.json','crosswalk_sha256':'crosswalk.json'}
    for k,p in links.items():
        if f[k]!=digest(root/p):raise ValueError('active fixture source checksum mismatch')
    import meshio
    fm=meshio.read(root/'ale/fluid.msh');sm=meshio.read(root/'ale/solid.msh')
    ft=fm.get_cells_type('triangle');tags=fm.get_cell_data('gmsh:physical','triangle')
    nodes=len(fm.points)+len(sm.points)-len(np.unique(ft[tags==3]))
    names=sorted(expected_channels(_load(root/'native/cardio1d.yaml'),nodes))
    inputs={p:digest(root/p) for p in ['fixture.json','mesh/manifest.json',*links.values()]}
    return f,{'inputs':inputs,'global_nodes':nodes,'channels':names}


def validate_payload(payload,fixture,identity,first,last):
    """Independent short/long segment checks, without recomputing past phases."""
    meta=_load(payload/'native-segment.json');T=fixture['period_s'];P=fixture['phases'];n=identity['ranks']
    t0=T*(first/P);t1=T*(last/P)
    if (meta['first_phase'],meta['last_phase'],meta['time_s'])!=(first,last,t1) or not GEN.fullmatch(meta['native_generation']):
        raise ValueError('native segment identity/endpoint mismatch')
    with (payload/'checkpoint.txt').open(encoding='utf-8') as cp:
        header=cp.readline().split()
    if len(header)!=5 or header[:2]!=['EONCOUPLE','1'] or float(header[2])!=t1 or header[3:]!=['3','3']:
        raise ValueError('outer checkpoint identity/clock mismatch')
    rows=list(_rows(payload/'ledger.jsonl'))
    if not rows or rows[0]['t0']!=t0 or rows[-1]['t1']!=t1 or len(rows)!=meta['accepted_windows'] or sum(x['rejected'] for x in rows)!=meta['rejected_attempts']:
        raise ValueError('incomplete accepted ledger')
    phase=first+1;clock=t0;bins=np.zeros(6);means=[]
    for row in rows:
        target=T*(phase/P)
        if row['phase_index']!=phase or row['t0']!=clock or not clock<row['t1']<=target:
            raise ValueError('segment phase coverage/clock mismatch')
        clock=row['t1']
        for j,dom in enumerate(('0D','1D','3D')):
            for p in row['domains'][dom]['ports']:bins[2*j+p['id']]+=p['inward_volume_m3']
        if clock==target:
            means.append(bins/(target-T*((phase-1)/P)));bins=np.zeros(6);phase+=1
    if phase!=last+1:raise ValueError('incomplete phase bins')
    audit=audit_ledger(rows,domain_ports={'0D':[0,1],'1D':[0,1],'3D':[0,1]},
        junctions=fixture['junctions'],abs_volume_m3=5e-13,abs_pressure_pa=1e-8,abs_work_j=1e-12,
        storage_abs_m3=1e-11,storage_relative=.03)
    if not audit['passed'] or audit['max_errors']['global_drift_m3']>fixture['max_global_inventory_drift_m3']:
        raise ValueError('segment conservation gate failed')
    channels=set();owners={};rank0=None;headers=[]
    paths=sorted(payload.glob('state_rank*.jsonl'))
    if {p.name for p in paths}!={f'state_rank{i}.jsonl' for i in range(n)}:raise ValueError('incomplete rank state set')
    for i in range(n):
        it=iter(_rows(payload/f'state_rank{i}.jsonl'));h=next(it);names=h['channels']
        if h['rank']!=i or h['ranks']!=n or h['global_nodes']!=identity['global_nodes'] or not names or len(names)!=len(set(names)) or channels&set(names):
            raise ValueError('state header mismatch')
        headers.append(h);channels.update(names)
        for name in names:
            if name.startswith('3d.node.'):
                gid=int(name.split('.')[2])
                if gid in owners and owners[gid]!=i:raise ValueError('duplicate node owner')
                owners[gid]=i
            elif i:raise ValueError('replicated 0D/1D state')
        state=list(it)
        if len(state)!=last-first:raise ValueError('incomplete segment state rows')
        matrix=np.array([r['values'] for r in state],float)
        if matrix.shape!=(last-first,len(names)) or not np.isfinite(matrix).all():raise ValueError('invalid phase state shape')
        for k,r in enumerate(state,first+1):
            if r['phase_index']!=k or r['time_s']!=T*(k/P):raise ValueError('state sample clock mismatch')
        if i==0:
            rank0=matrix[:,[names.index(f'port.mean_q.{j}') for j in range(6)]]
    if channels!=set(identity['channels']) or set(owners)!=set(range(1,identity['global_nodes']+1)):
        raise ValueError('missing or extra source-bound state channels')
    if not np.allclose(rank0,means,rtol=1e-10,atol=1e-14):raise ValueError('phase mean flux mismatch')
    # A segment which contains the first post-beat phase must also include
    # the same-partition exact replay marker from that window.
    if first<=P<last and not (payload/'replay.ok').is_file():raise ValueError('missing beat-boundary replay')
    return meta,headers,audit


def _gen_files(workspace,rel,ranks,time):
    if not isinstance(rel,str) or not GEN.fullmatch(rel):raise ValueError('invalid accepted generation name')
    p=_safe(workspace/rel,workspace)
    files=_files(p)
    if set(files)!={'manifest',*(f'state_rank{i}.h5' for i in range(ranks))}:
        raise ValueError('incomplete native checkpoint generation')
    h=(p/'manifest').read_text().split()
    if len(h)!=5 or h[0]!='EONSim_checkpoint_v3' or int(h[1])!=ranks or int(h[2])<1 or float(h[3])!=time or not math.isfinite(float(h[4])) or float(h[4])<=0:
        raise ValueError('native generation clock mismatch')
    return files


def inventory_bounds(payload):
    """First/last per-domain volume from accepted raw ledger, never inferred
    from a checkpoint filename or a corrected total."""
    begin=end=None
    for row in _rows(payload/'ledger.jsonl'):
        d=row['domains']
        if begin is None:begin=[float(d[k]['volume_before_m3']) for k in ('0D','1D','3D')]
        end=[float(d[k]['volume_after_m3']) for k in ('0D','1D','3D')]
    if begin is None or not np.isfinite(begin+end).all():raise ValueError('invalid accepted inventories')
    return begin,end


def require_continuity(initial,prior,payload,limit):
    begin,end=inventory_bounds(payload)
    if prior is not None and max(abs(x-y) for x,y in zip(prior,begin))>1e-11:
        raise ValueError('cross-segment domain inventory discontinuity')
    reference=begin if initial is None else initial
    # Check every accepted endpoint against the original run inventory,
    # so a succession of individually small segment drifts cannot accumulate.
    for row in _rows(payload/'ledger.jsonl'):
        v=math.fsum(row['domains'][k]['volume_after_m3'] for k in ('0D','1D','3D'))
        if not math.isfinite(v) or abs(v-math.fsum(reference))>limit:
            raise ValueError('cumulative inventory drift across segments')
    return reference,end


def chain(workspace,identity,fixture):
    root=workspace/'segments';root.mkdir(exist_ok=True)
    if root.is_symlink():raise ValueError('unsafe segment root')
    first=0;previous=None;result=[];prior_headers=None;initial=None;prior_end=None
    for p in sorted(root.iterdir()):
        m=NAME.fullmatch(p.name)
        if not m or not p.is_dir() or p.is_symlink():raise ValueError('unexpected segment directory')
        lo,hi=map(int,m.groups())
        if lo!=first or not lo<hi<=fixture['cycles']*fixture['phases']:raise ValueError('noncontiguous committed prefix')
        r=_load(p/'receipt.json')
        if (r.get('schema'),r.get('version'),r.get('first_phase'),r.get('last_phase'),r.get('previous_receipt_sha256'))!=(SEGMENT,1,lo,hi,previous) or r.get('identity_sha256')!=digest(workspace/'identity.json'):
            raise ValueError('segment receipt chain mismatch')
        files=_files(p);files.pop('receipt.json',None)
        if files!=r['files'] or _files(workspace/'partition')!=r['partition_files']:
            raise ValueError('segment or partition checksum mismatch')
        meta,headers,_=validate_payload(p,fixture,identity,lo,hi)
        initial,prior_end=require_continuity(initial,prior_end,p,fixture['max_global_inventory_drift_m3'])
        if meta['native_generation']!=r['native_generation'] or _gen_files(workspace,r['native_generation'],identity['ranks'],meta['time_s'])!=r['generation_files']:
            raise ValueError('accepted native generation checksum mismatch')
        if prior_headers is not None and prior_headers!=headers:raise ValueError('state schema changed between segments')
        prior_headers=headers;previous=digest(p/'receipt.json');first=hi
        result.append(p)
    return result,first,previous


def assess_prefix(segments,phase,identity,fixture):
    """Use only verified committed raw phase rows; no native solve or interpolation.

    A partial final beat can be inspected but cannot qualify as periodic.
    At a full beat boundary compare every captured physical state channel.
    """
    P=fixture['phases'];budget=fixture['cycles'];complete=phase//P;partial=phase%P
    if phase<0 or phase>budget*P:raise ValueError('prefix outside reviewed budget')
    report=None
    if complete>=2:
        count=complete*P
        names=[];blocks=[]
        for rank in range(identity['ranks']):
            rows=[];header=None
            for seg in segments:
                it=iter(_rows(seg/f'state_rank{rank}.jsonl'));h=next(it)
                if header is None:header=h
                elif header!=h:raise ValueError('phase header changed')
                for row in it:
                    if row['phase_index']<=count:rows.append(row['values'])
            if header is None or len(rows)!=count:raise ValueError('incomplete committed phase state')
            names.extend(header['channels']);blocks.append(np.asarray(rows,float))
        if set(names)!=set(identity['channels']) or len(names)!=len(set(names)):
            raise ValueError('committed phase channel identity mismatch')
        report=phase_comparison(np.column_stack(blocks),names,P,fixture['periodic_relative'],fixture['stable_comparisons_required'])
    if partial:state='PARTIAL_CYCLE'
    elif report is not None and report['converged']:state='PERIODIC_CONVERGED'
    elif phase==budget*P:state='BUDGET_EXHAUSTED_NOT_CONVERGED'
    else:state='NEED_MORE_CYCLES'
    return {'state':state,'last_phase':phase,'complete_cycles':complete,'partial_cycle_phases':partial,
            'reviewed_max_cycles':budget,'periodic_qualification':report,
            'next_end_phase':None if state in ('PERIODIC_CONVERGED','BUDGET_EXHAUSTED_NOT_CONVERGED') else min((complete+1)*P,budget*P)}


def run(root,workspace,exe,ranks,end,mpiexec):
    root=root.resolve();workspace=workspace.absolute();exe=exe.resolve()
    if not exe.is_file() or type(ranks)!=int or not 1<=ranks<=128:raise ValueError('native executable and rank count required')
    f,source=fixture_identity(root)
    with lock(workspace) as lock_fd:
        ident={'schema':SCHEMA,'version':1,'fixture':str(root),'workspace':str(workspace.resolve()),
               'binary_sha256':digest(exe),'ranks':ranks,**source}
        ip=workspace/'identity.json'
        if ip.is_symlink():raise ValueError('unsafe journal identity')
        if ip.exists():
            if _load(ip)!=ident:raise ValueError('journal fixture/binary/rank identity mismatch')
        else:
            if any(p.name!='.journal.lock' for p in workspace.iterdir()):raise ValueError('refuse initialization in nonempty workspace')
            _write(ip,ident);_sync_dir(workspace)
        segments,first,prev=chain(workspace,ident,f)
        if end is None:
            assessment=assess_prefix(segments,first,ident,f)
            if assessment['next_end_phase'] is None:return assessment
            end=assessment['next_end_phase']
        if type(end)!=int or not first<end<=f['cycles']*f['phases']:raise ValueError('end must extend committed prefix inside reviewed horizon')
        stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=workspace));payload=stage/'payload'
        previous=str(segments[-1]/'checkpoint.txt') if segments else '-'
        command=[str(mpiexec),'-n',str(ranks),str(exe),str(root),str(payload),str(workspace),str(first),str(end),previous]
        with (stage/'runner.log').open('xb') as log:
            proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=False,pass_fds=(lock_fd,))
        if proc.returncode!=0:raise RuntimeError(f'native segment failed ({proc.returncode}); evidence retained at {stage}')
        meta,headers,audit=validate_payload(payload,f,ident,first,end)
        initial=inventory_bounds(segments[0])[0] if segments else None
        prior_end=inventory_bounds(segments[-1])[1] if segments else None
        require_continuity(initial,prior_end,payload,f['max_global_inventory_drift_m3'])
        gen=_gen_files(workspace,meta['native_generation'],ranks,meta['time_s'])
        partition=_files(workspace/'partition')
        if segments:
            prior=_load(segments[-1]/'receipt.json')
            if partition!=prior['partition_files']:raise ValueError('partition changed')
            for i,h in enumerate(headers):
                if next(_rows(segments[-1]/f'state_rank{i}.jsonl'))!=h:raise ValueError('phase schema changed')
            # Verify previous immutable generation is still valid after native resume.
            oldmeta=_load(segments[-1]/'native-segment.json')
            if _gen_files(workspace,prior['native_generation'],ranks,oldmeta['time_s'])!=prior['generation_files']:
                raise ValueError('previous accepted generation changed')
        os.rename(stage/'runner.log',payload/'runner.log')
        receipt={'schema':SEGMENT,'version':1,'first_phase':first,'last_phase':end,
                 'previous_receipt_sha256':prev,'identity_sha256':digest(ip),'files':_files(payload),
                 'partition_files':partition,'native_generation':meta['native_generation'],'generation_files':gen,
                 'audit':audit,'command':command}
        _write(payload/'receipt.json',receipt)
        # fsync wrapper evidence; native HDF5 durability remains its own contract.
        for p in payload.rglob('*'):
            if p.is_file():
                with p.open('rb') as handle:os.fsync(handle.fileno())
        _sync_dir(payload)
        final=workspace/'segments'/f'{first:06d}-{end:06d}'
        if final.exists():raise FileExistsError(final)
        os.rename(payload,final);_sync_dir(final.parent);stage.rmdir()
        return {'state':'SEGMENT_COMMITTED','first_phase':first,'last_phase':end,
                'time_s':meta['time_s'],'accepted_windows':meta['accepted_windows'],'receipt_sha256':digest(final/'receipt.json')}


def status(root,workspace):
    f,source=fixture_identity(root.resolve())
    with lock(workspace):
        ident=_load(workspace/'identity.json')
        if ident.get('schema')!=SCHEMA or ident.get('version')!=1 or ident['fixture']!=str(root.resolve()) or ident['workspace']!=str(workspace.resolve()) or any(ident[k]!=v for k,v in source.items()):
            raise ValueError('journal identity mismatch')
        segments,phase,head=chain(workspace,ident,f)
        return {'state':'COMPLETE' if phase==f['cycles']*f['phases'] else 'READY_TO_RESUME','committed_segments':len(segments),
                'last_phase':phase,'next_phase':phase+1 if phase<f['cycles']*f['phases'] else None,
                'time_s':f['period_s']*(phase/f['phases']),'receipt_sha256':head,
                'unpublished_attempts':len(list(workspace.glob('.pending-*')))}


def assess(root,workspace):
    f,source=fixture_identity(root.resolve())
    with lock(workspace):
        ident=_load(workspace/'identity.json')
        if ident.get('schema')!=SCHEMA or ident.get('version')!=1 or ident['fixture']!=str(root.resolve()) or ident['workspace']!=str(workspace.resolve()) or any(ident[k]!=v for k,v in source.items()):raise ValueError('journal identity mismatch')
        segments,phase,head=chain(workspace,ident,f)
        return {**assess_prefix(segments,phase,ident,f),'head_receipt_sha256':head}


def assemble(root,workspace,dest):
    f,source=fixture_identity(root.resolve())
    with lock(workspace):
        ident=_load(workspace/'identity.json')
        if ident.get('schema')!=SCHEMA or ident.get('version')!=1 or ident['fixture']!=str(root.resolve()) or ident['workspace']!=str(workspace.resolve()) or any(ident[k]!=v for k,v in source.items()):raise ValueError('journal identity mismatch')
        segments,phase,head=chain(workspace,ident,f)
        assessment=assess_prefix(segments,phase,ident,f)
        if assessment['state'] not in ('PERIODIC_CONVERGED','BUDGET_EXHAUSTED_NOT_CONVERGED') or assessment['complete_cycles']<3:
            raise ValueError('converged complete prefix or exhausted reviewed cycle budget required')
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.assembled-',dir=dest.parent))
        try:
            with (tmp/'ledger.jsonl').open('xb') as out:
                for p in segments:
                    with (p/'ledger.jsonl').open('rb') as inp:shutil.copyfileobj(inp,out)
            for i in range(ident['ranks']):
                name=f'state_rank{i}.jsonl'
                with (tmp/name).open('xb') as out:
                    for j,p in enumerate(segments):
                        with (p/name).open('rb') as inp:
                            if j:inp.readline()
                            shutil.copyfileobj(inp,out)
            replay=[p/'replay.ok' for p in segments if (p/'replay.ok').is_file()]
            if not replay:raise ValueError('missing replay marker in complete journal')
            shutil.copyfile(replay[0],tmp/'replay.ok')
            _write(tmp/'journal-source.json',{'schema':'eonmedimage.assembled-active-cycle','version':1,
                 'identity_sha256':digest(workspace/'identity.json'),'head_receipt_sha256':head,
                 'fixture_sha256':digest(root/'fixture.json'),'accepted_cycles':assessment['complete_cycles'],
                 'reviewed_max_cycles':f['cycles'],'assessment':assessment,
                 'files':_files(tmp)})
            os.rename(tmp,dest)
        finally:
            if tmp.exists():shutil.rmtree(tmp)
    return dest


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('run','status','assess','assemble'):
        s=sub.add_parser(name);s.add_argument('fixture',type=Path);s.add_argument('workspace',type=Path)
        if name=='run':
            s.add_argument('exe',type=Path);s.add_argument('--ranks',type=int,default=1)
            group=s.add_mutually_exclusive_group(required=True)
            group.add_argument('--end-phase',type=int);group.add_argument('--next-cycle',action='store_true')
            s.add_argument('--mpiexec',default='mpiexec')
        if name=='assemble':s.add_argument('output',type=Path)
    a=p.parse_args()
    if a.cmd=='run':r=run(a.fixture,a.workspace,a.exe,a.ranks,a.end_phase,a.mpiexec)
    elif a.cmd=='status':r=status(a.fixture,a.workspace)
    elif a.cmd=='assess':r=assess(a.fixture,a.workspace)
    else:r={'assembled':str(assemble(a.fixture,a.workspace,a.output))}
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
