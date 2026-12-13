"""Verify immutable reviewed case inputs and execute a local solver intentionally."""
import csv
import json
from pathlib import Path
import subprocess
import numpy as np
from .bundle import digest,dump_json


def verify_prepared(root):
    from eonmesh.bundle import check
    from eonmesh.topology import audit_bundle
    root=Path(root).resolve()
    q=json.loads((root/'qualification.json').read_text(encoding='utf-8'))
    if q.get('state')!='PREPARED_NOT_SOLVED' or digest(root/'case.yaml')!=q.get('case_sha256') or digest(root/'mesh/manifest.json')!=q.get('mesh_manifest_sha256'):
        raise ValueError('prepared case provenance/hash mismatch')
    cfg=json.loads((root/'case.yaml').read_text(encoding='utf-8'))
    if cfg.get('mesh')!='mesh/fluid.msh' or cfg.get('output')!='results/fsi.vtu' or cfg['fsi']['domains']['solid_mesh']!='mesh/solid.msh':
        raise ValueError('unexpected prepared solver paths')
    quality=check(root/'mesh')
    if not audit_bundle(root/'mesh')['strict_pass'] or quality!=q['mesh_quality']:
        raise ValueError('prepared mesh differs from receipt')
    return cfg


def run_prepared(root,executable,*,timeout_s=1800):
    root=Path(root).resolve(); cfg=verify_prepared(root)
    exe=Path(executable).resolve(strict=True)
    if not exe.is_file() or type(timeout_s)!=int or not 1<=timeout_s<=86400: raise ValueError('explicit local solver and valid timeout required')
    # Do not overwrite any prior results or log. Preserve failed runs locally.
    out=root/'results'; out.mkdir(exist_ok=False)
    log=out/'solver.log'; status=out/'run-receipt.json'
    try:
        with log.open('x',encoding='utf-8') as f:
            process=subprocess.run([str(exe),'-case',str(root/'case.yaml')],cwd=root,stdout=f,stderr=subprocess.STDOUT,timeout=timeout_s)
        if process.returncode:
            dump_json(status,{'state':'FAILED','returncode':process.returncode,'scope':'local research execution'})
            raise RuntimeError(f'solver returned {process.returncode}; inspect local results/solver.log')
        with (out/'fsi.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        steps=int(cfg['fsi']['steps'])
        if [int(r['step']) for r in rows]!=list(range(1,steps+1)) or any(not all(np.isfinite(float(v)) for v in r.values()) for r in rows):
            raise ValueError('missing or nonfinite accepted time steps')
        end=float(rows[-1]['time'])
        if not np.isclose(end,float(cfg['fsi']['dt'])*steps,rtol=1e-10,atol=1e-12):
            raise ValueError('accepted duration differs from configured duration')
        if not (out/f'fsi_step{steps}.vtu').is_file() or not (out/f'fsi_step{steps}_solid.vtu').is_file():
            raise ValueError('missing final fluid or solid VTU')
        result={'state':'EXECUTED_NOT_CLINICALLY_VALIDATED','accepted_steps':steps,'end_time_s':end,
                'case_sha256':digest(root/'case.yaml'),'solver_sha256':digest(exe),
                'history_sha256':digest(out/'fsi.csv'),'scope':'solver execution receipt, not numerical/clinical qualification'}
        dump_json(status,result); return result
    except Exception:
        if not status.exists(): dump_json(status,{'state':'FAILED','scope':'local research execution'})
        raise
