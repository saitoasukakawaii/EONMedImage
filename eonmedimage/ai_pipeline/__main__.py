"""Headless AI commands; intentionally separate from existing CLI for compatibility."""
import argparse
import json
from pathlib import Path
from .adapters import default_registry
from .contracts import ModelSpec,inventory_digest
from .evidence import write_evidence,check_evidence
from .quality import review
from ..io.volume import read_volume

def main(argv=None):
    import sys
    argv=sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in ("interactive","dissection-research"):
        if argv[0]=="interactive":
            from .interactive import main as run
        else:
            from .dissection_research import main as run
        return run(argv[1:])
    p=argparse.ArgumentParser(prog="python -m eonmedimage.ai_pipeline")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("interactive",help="local point-prompt candidate commands")
    sub.add_parser("dissection-research",help="annotation coverage and candidate diagnostics")
    a=sub.add_parser("inventory"); a.add_argument("directory")
    a=sub.add_parser("predict"); a.add_argument("input"); a.add_argument("spec"); a.add_argument("output")
    a.add_argument("--device",default="cpu"); a.add_argument("--ground-truth"); a.add_argument("--min-dice",type=float)
    a=sub.add_parser("check"); a.add_argument("directory")
    a=sub.add_parser("review"); a.add_argument("input"); a.add_argument("prediction"); a.add_argument("spec"); a.add_argument("output")
    a.add_argument("--approve",action="store_true"); a.add_argument("--ground-truth"); a.add_argument("--min-dice",type=float)
    a=sub.add_parser("review-existing"); a.add_argument("evidence"); a.add_argument("corrected"); a.add_argument("output"); a.add_argument("--approve",action="store_true")
    for name in ("prepare-cfd","prepare-fsi"):
        a=sub.add_parser(name); a.add_argument("evidence"); a.add_argument("handoff_spec"); a.add_argument("output")
    a=sub.add_parser("export-labels"); a.add_argument("evidence"); a.add_argument("reference"); a.add_argument("output")
    a=sub.add_parser("check-review-chain"); a.add_argument("original"); a.add_argument("reviewed")
    a=sub.add_parser("cohort"); a.add_argument("dataset"); a.add_argument("model_config"); a.add_argument("output")
    a.add_argument("--device",default="cpu"); a.add_argument("--min-dice",required=True,type=float); a.add_argument("--min-cases",type=int,default=1); a.add_argument("--min-reference-cases",type=int,default=1); a.add_argument("--reuse",action="store_true")
    a=sub.add_parser("export-nnunet"); a.add_argument("dataset"); a.add_argument("spec"); a.add_argument("output")
    for cmd in ("import-graz","compare-aorta","train-nnunet","propose-vascular","qualify-fsi"):
        a=sub.add_parser(cmd)
        if cmd=="import-graz": a.add_argument("spec"); a.add_argument("output")
        elif cmd in ("compare-aorta","train-nnunet"):
            a.add_argument("dataset"); a.add_argument("spec"); a.add_argument("output")
        elif cmd=="propose-vascular":
            a.add_argument("labels"); a.add_argument("envelope"); a.add_argument("spec"); a.add_argument("output")
        else:
            a.add_argument("evidence"); a.add_argument("handoff"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("probe-runtime"); a.add_argument("python"); a.add_argument("device"); a.add_argument("--packages",nargs="*",default=[])
    a=sub.add_parser("qualify-model"); a.add_argument("input"); a.add_argument("spec"); a.add_argument("output")
    a.add_argument("--device",default="cuda:0"); a.add_argument("--ground-truth"); a.add_argument("--min-dice",type=float)
    a=sub.add_parser("import-graz40"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("--reuse",action="store_true")
    a=sub.add_parser("cascade"); a.add_argument("input"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("--device",default="cpu")
    a=sub.add_parser("evaluate-sites"); a.add_argument("dataset"); a.add_argument("site_spec"); a.add_argument("cohort")
    a.add_argument("--min-groups",required=True,type=int); a.add_argument("--min-dice",required=True,type=float)
    a=sub.add_parser("measure-tear"); a.add_argument("mask"); a.add_argument("spec"); a.add_argument("--approve",action="store_true")
    a=sub.add_parser("qualify-patient-flow"); a.add_argument("evidence"); a.add_argument("handoff"); a.add_argument("execution"); a.add_argument("measurement"); a.add_argument("spec")
    a=sub.add_parser("train-patches"); a.add_argument("dataset"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("--device",default="cpu"); a.add_argument("--resume",action="store_true"); a.add_argument("--max-epochs",type=int)
    a=sub.add_parser("export-patch-model"); a.add_argument("training_dir"); a.add_argument("output")
    a=sub.add_parser("create-training-job"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("execute-training-job"); a.add_argument("job"); a.add_argument("sha256")
    a=sub.add_parser("create-ablation-jobs"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("compare-studies"); a.add_argument("dataset"); a.add_argument("spec")
    a=sub.add_parser("audit-annotations"); a.add_argument("dataset"); a.add_argument("annotation_spec"); a.add_argument("--thin-ids",nargs="+",type=int,required=True); a.add_argument("--min-groups",type=int,default=1)
    a=sub.add_parser("assemble-annotations"); a.add_argument("image"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("describe-tears"); a.add_argument("dissection"); a.add_argument("--approve",action="store_true")
    a=sub.add_parser("geometry-sensitivity"); a.add_argument("baseline"); a.add_argument("spec"); a.add_argument("--approve",action="store_true")
    a=sub.add_parser("fsi-sensitivity"); a.add_argument("spec")
    a=sub.add_parser("prepare-multiscale"); a.add_argument("evidence"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("check-multiscale"); a.add_argument("evidence"); a.add_argument("directory")
    a=sub.add_parser("audit-release"); a.add_argument("spec")
    a=sub.add_parser("register-slurm"); a.add_argument("job_dir"); a.add_argument("job_id"); a.add_argument("--submitted",action="store_true")
    a=sub.add_parser("poll-slurm"); a.add_argument("job_dir")
    a=sub.add_parser("continue-nnunet"); a.add_argument("dataset"); a.add_argument("run"); a.add_argument("spec"); a.add_argument("--approve",action="store_true")
    a=sub.add_parser("build-volume-cache"); a.add_argument("dataset"); a.add_argument("output"); a.add_argument("--max-bytes",required=True,type=int)
    a=sub.add_parser("rank-pool"); a.add_argument("dataset"); a.add_argument("spec")
    a=sub.add_parser("refine-uncertainty"); a.add_argument("mesh"); a.add_argument("uncertainty"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("--approve",action="store_true")
    a=sub.add_parser("run-fsi-batch"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("--reuse",action="store_true")
    a=sub.add_parser("export-coupling"); a.add_argument("evidence"); a.add_argument("multiscale"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("audit-junctions"); a.add_argument("exchange"); a.add_argument("spec")
    a=sub.add_parser("audit-workflow"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("--reuse",action="store_true")
    args=p.parse_args(argv)
    if args.command=="register-slurm":
        from .scheduler import register_job
        print(json.dumps(register_job(args.job_dir,args.job_id,submitted_by_operator=args.submitted))); return 0
    if args.command=="poll-slurm":
        from .scheduler import poll_job
        print(json.dumps(poll_job(args.job_dir),allow_nan=False)); return 0
    if args.command=="continue-nnunet":
        from .nnunet_resume import continue_nnunet
        r=continue_nnunet(args.dataset,args.run,approved=args.approve,**json.loads(Path(args.spec).read_text()))
        print(json.dumps(r,allow_nan=False)); return 0
    if args.command=="build-volume-cache":
        from .volume_cache import build_cache
        build_cache(args.dataset,args.output,max_bytes=args.max_bytes); return 0
    if args.command=="rank-pool":
        from .active_learning import rank_pool
        doc=json.loads(Path(args.spec).read_text())
        entries=doc.pop("candidates")
        def candidates():
            for c in entries:
                if set(c)!={"case","group","image","predictions","roi"}: raise ValueError("explicit unlabeled pool required")
                yield {**c,"image":read_volume(c["image"]),"roi":read_volume(c["roi"],"mask"),
                       "predictions":[read_volume(p,"label") for p in c["predictions"]]}
        print(json.dumps(rank_pool(args.dataset,candidates(),**doc),allow_nan=False)); return 0
    if args.command=="refine-uncertainty":
        from .mesh_uncertainty import refine_from_uncertainty
        print(json.dumps(refine_from_uncertainty(args.mesh,read_volume(args.uncertainty),args.output,reviewed=args.approve,**json.loads(Path(args.spec).read_text())),allow_nan=False)); return 0
    if args.command=="run-fsi-batch":
        from .fsi_batch import run_fsi_batch
        r=run_fsi_batch(destination=args.output,reuse=args.reuse,**json.loads(Path(args.spec).read_text()))
        print(json.dumps(r,allow_nan=False)); return 0 if r["passed"] else 2
    if args.command=="export-coupling":
        from .coupling_exchange import export_coupling
        export_coupling(args.evidence,args.multiscale,args.output,**json.loads(Path(args.spec).read_text())); return 0
    if args.command=="audit-junctions":
        from .coupling_exchange import audit_junction_volumes
        r=audit_junction_volumes(json.loads(Path(args.exchange).read_text()),**json.loads(Path(args.spec).read_text()))
        print(json.dumps(r,allow_nan=False)); return 0 if r["passed"] else 2
    if args.command=="audit-workflow":
        from .research_workflow import audit_workflow
        r=audit_workflow(args.spec,args.output,reuse=args.reuse)
        print(json.dumps(r,allow_nan=False)); return 0 if r["passed"] else 2
    if args.command=="train-patches":
        from .patch_training import train_patches
        r=train_patches(args.dataset,args.spec,args.output,device=args.device,resume=args.resume,max_epochs_this_run=args.max_epochs)
        print(json.dumps(r,allow_nan=False)); return 0
    if args.command=="export-patch-model":
        from .patch_training import export_patch_model
        print(json.dumps(export_patch_model(args.training_dir,args.output),allow_nan=False)); return 0
    if args.command in ("create-training-job","create-ablation-jobs"):
        from .jobs import create_training_job,create_ablation_jobs
        fn=create_training_job if args.command=="create-training-job" else create_ablation_jobs
        fn(args.output,**json.loads(Path(args.spec).read_text())); return 0
    if args.command=="execute-training-job":
        from .jobs import execute_training_job
        print(json.dumps(execute_training_job(args.job,args.sha256),allow_nan=False)); return 0
    if args.command=="compare-studies":
        from .experiments import compare_studies
        r=compare_studies(args.dataset,**json.loads(Path(args.spec).read_text()))
        print(json.dumps(r,allow_nan=False)); return 0 if r["passed"] else 2
    if args.command=="audit-annotations":
        from .annotations import audit_annotation_coverage
        r=audit_annotation_coverage(args.dataset,args.annotation_spec,thin_ids=args.thin_ids,min_groups_per_split=args.min_groups)
        print(json.dumps(r,allow_nan=False)); return 0 if r["passed"] else 2
    if args.command=="assemble-annotations":
        from .annotations import assemble_annotations
        from ..io.volume import write_volume
        from ..exchange.bundle import dump_json
        import os,tempfile
        doc=json.loads(Path(args.spec).read_text())
        masks={k:read_volume(v,"mask") for k,v in doc.pop("masks").items()}
        label,r=assemble_annotations(read_volume(args.image),masks,**doc)
        dest=Path(args.output).absolute()
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".eon-annotation-",dir=dest.parent) as d:
            stage=Path(d)/"annotation"; stage.mkdir()
            write_volume(label,stage/"labels.npz"); dump_json(stage/"receipt.json",r)
            if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
            os.rename(stage,dest)
        return 0
    if args.command=="describe-tears":
        from ..exchange.dissection import load_dissection
        from .tear_geometry import describe_tears
        print(json.dumps(describe_tears(load_dissection(args.dissection),reviewed=args.approve),allow_nan=False)); return 0
    if args.command=="geometry-sensitivity":
        from .geometry_sensitivity import geometry_sensitivity
        from ..vascular.paths import VesselPath
        doc=json.loads(Path(args.spec).read_text())
        path=VesselPath(**doc.pop("path"))
        variants={k:read_volume(v,"mask") for k,v in doc.pop("variants").items()}
        r=geometry_sensitivity(read_volume(args.baseline,"mask"),variants,path,reviewed=args.approve,**doc)
        print(json.dumps(r,allow_nan=False)); return 0
    if args.command=="fsi-sensitivity":
        from .fsi_sensitivity import compare_fsi_variants
        print(json.dumps(compare_fsi_variants(**json.loads(Path(args.spec).read_text())),allow_nan=False)); return 0
    if args.command=="prepare-multiscale":
        from .multiscale_handoff import prepare_multiscale
        prepare_multiscale(args.evidence,destination=args.output,**json.loads(Path(args.spec).read_text())); return 0
    if args.command=="check-multiscale":
        from .multiscale_handoff import check_multiscale
        print(json.dumps(check_multiscale(args.evidence,args.directory),allow_nan=False)); return 0
    if args.command=="audit-release":
        from .release import audit_release
        r=audit_release(json.loads(Path(args.spec).read_text()))
        print(json.dumps(r,allow_nan=False)); return 0 if r["passed"] else 2
    if args.command=="probe-runtime":
        from .runtime import probe_runtime
        print(json.dumps(probe_runtime(args.python,args.device,packages=args.packages))); return 0
    if args.command=="qualify-model":
        from .runtime import qualify_model
        gt=read_volume(args.ground_truth,"label") if args.ground_truth else None
        result=qualify_model(read_volume(args.input),args.spec,args.output,device=args.device,ground_truth=gt,min_dice=args.min_dice)
        print(json.dumps({"state":result["state"]})); return 0 if result["passed"] else 2
    if args.command=="import-graz40":
        from .graz_cohort import import_full_graz
        config=json.loads(Path(args.spec).read_text())
        result=import_full_graz(destination=args.output,reuse=args.reuse,**config)
        print(json.dumps({"passed":result["passed"],"complete_cases":result["complete_cases"]})); return 0 if result["passed"] else 2
    if args.command=="cascade":
        from .cascade import coarse_to_fine
        from .contracts import fingerprint
        from ..exchange.bundle import dump_json,digest
        from ..io.volume import write_volume
        import os,tempfile
        doc=json.loads(Path(args.spec).read_text())
        if set(doc)!={"coarse","fine","policy"}: raise ValueError("two explicit model configurations and policy required")
        reg=default_registry(); src=read_volume(args.input)
        coarse,fine=[json.loads(Path(doc[k]).read_text()) for k in ("coarse","fine")]
        def call(volume,model):
            return reg.run(volume,ModelSpec(**model["model"]),device=args.device,**model.get("config",{}))
        pred,report=coarse_to_fine(src,lambda v:call(v,coarse),lambda v:call(v,fine),**doc["policy"])
        dest=Path(args.output).absolute()
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".eon-cascade-",dir=dest.parent) as d:
            stage=Path(d)/"cascade"; stage.mkdir()
            write_volume(pred,stage/"candidate.npz")
            report["models"]={k:digest(doc[k]) for k in ("coarse","fine")}
            dump_json(stage/"report.json",report)
            if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
            os.rename(stage,dest)
        return 0
    if args.command=="evaluate-sites":
        from .generalization import evaluate_sites
        result=evaluate_sites(args.dataset,args.site_spec,args.cohort,min_groups_per_stratum=args.min_groups,min_mean_dice=args.min_dice)
        print(json.dumps(result,allow_nan=False)); return 0 if result["passed"] else 2
    if args.command=="measure-tear":
        from .tear_measure import measure_reviewed_tear
        from ..vascular.contours import Frame
        doc=json.loads(Path(args.spec).read_text())
        frame=Frame(**doc.pop("frame"))
        print(json.dumps(measure_reviewed_tear(read_volume(args.mask,"mask"),frame,approved=args.approve,**doc))); return 0
    if args.command=="qualify-patient-flow":
        from .patient_validation import qualify_patient_flow
        doc=json.loads(Path(args.spec).read_text())
        result=qualify_patient_flow(args.evidence,args.handoff,args.execution,args.measurement,**doc)
        print(json.dumps(result,allow_nan=False)); return 0 if result["passed"] else 2
    if args.command in ("import-graz","compare-aorta","train-nnunet","propose-vascular","qualify-fsi"):
        config=json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if args.command=="import-graz":
            from .graz import import_graz
            import_graz(destination=args.output,**config); return 0
        if args.command=="compare-aorta":
            from .model_validation import compare_aorta
            result=compare_aorta(args.dataset,destination=args.output,**config)
            print(json.dumps({"passed":result["passed"],"cases":len(result["cases"]),"mean_dice":result["mean_dice"]})); return 0 if result["passed"] else 2
        if args.command=="train-nnunet":
            from .nnunet_training import train_nnunet
            result=train_nnunet(args.dataset,args.output,**config)
            print(json.dumps({"state":result["state"],"asset_sha256":result["asset_sha256"]})); return 0
        if args.command=="propose-vascular":
            from .vascular_proposals import thin_flap_candidates,tear_proposals,centerline_repair
            from ..vascular.paths import VesselPath
            from ..io.volume import write_volume
            from ..exchange.bundle import dump_json
            import os,tempfile
            mode=config.pop("mode")
            labels=read_volume(args.labels,"label"); envelope=read_volume(args.envelope,"mask")
            if "paths" in config:
                config["paths"]={int(k):VesselPath(v["points"],v["radii_mm"]) for k,v in config["paths"].items()}
            if "path" in config:
                v=config["path"]; config["path"]=VesselPath(v["points"],v.get("radii_mm"))
            if mode=="flap": volume,report=thin_flap_candidates(labels,envelope,**config)
            elif mode=="repair": volume,report=centerline_repair(labels,envelope,**config)
            elif mode=="tear": volume=None; report=tear_proposals(labels,envelope,**config)
            else: raise ValueError("unknown proposal mode")
            dest=Path(args.output).absolute()
            if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".eon-proposal-",dir=dest.parent) as d:
                stage=Path(d)/"proposal"; stage.mkdir()
                if volume is not None: write_volume(volume,stage/"candidate.npz")
                dump_json(stage/"report.json",report)
                if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
                os.rename(stage,dest)
            return 0
        from .solver_qualification import qualify_fsi
        result=qualify_fsi(args.evidence,args.handoff,destination=args.output,**config)
        print(json.dumps({"state":result["state"]})); return 0 if result["audit"]["passed"] else 2
    if args.command=="export-labels":
        from .qualification import export_labels
        print(json.dumps({"labels":export_labels(args.evidence,args.reference,args.output)})); return 0
    if args.command=="check-review-chain":
        from .qualification import check_review_chain
        print(json.dumps(check_review_chain(args.original,args.reviewed))); return 0
    if args.command=="cohort":
        from .cohort import run_cohort
        result=run_cohort(args.dataset,args.model_config,args.output,device=args.device,min_dice=args.min_dice,min_cases=args.min_cases,min_reference_cases=args.min_reference_cases,reuse=args.reuse)
        print(json.dumps({"passed":result["passed"],"cases":len(result["cases"]),"coverage_gaps":result["coverage_gaps"]}))
        return 0 if result["passed"] else 2
    if args.command=="export-nnunet":
        from .dataset import export_nnunet
        spec=json.loads(Path(args.spec).read_text(encoding="utf-8"))
        export_nnunet(args.dataset,args.output,**spec); return 0
    if args.command=="inventory": print(inventory_digest(args.directory)); return 0
    if args.command=="check":
        result=check_evidence(args.directory)
        print(json.dumps(result,allow_nan=False)); return 0 if result["passed"] else 2
    if args.command=="review-existing":
        from .evidence import review_existing
        path=review_existing(args.evidence,read_volume(args.corrected,"label"),args.output,approved=args.approve)
        print(json.dumps({"passed":check_evidence(path)["passed"],"reviewed":True})); return 0
    if args.command in ("prepare-cfd","prepare-fsi"):
        from .anatomy import prepare_reviewed_cfd,prepare_reviewed_fsi
        doc=json.loads(Path(args.handoff_spec).read_text(encoding="utf-8"))
        if args.command=="prepare-cfd":
            if set(doc)-{"mapping","geometry","connections"}: raise ValueError("unknown CFD handoff keys")
            prepare_reviewed_cfd(args.evidence,doc["mapping"],doc["geometry"],args.output,connections=doc.get("connections",()))
        else:
            if set(doc)-{"mapping","physics","allow_disconnected_false_lumen"}: raise ValueError("unknown FSI handoff keys")
            prepare_reviewed_fsi(args.evidence,doc["mapping"],doc["physics"],args.output,allow_disconnected_false_lumen=doc.get("allow_disconnected_false_lumen",False))
        print(json.dumps({"state":"PREPARED_NOT_SOLVED"})); return 0
    doc=json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if set(doc)-{"model","config"}: raise ValueError("unknown model configuration keys")
    spec=ModelSpec(**doc["model"])
    src=read_volume(args.input)
    gt=read_volume(args.ground_truth,"label") if args.ground_truth else None
    if args.command=="predict":
        pred=default_registry().run(src,spec,device=args.device,**doc.get("config",{}))
        receipt=None
    else:
        pred=read_volume(args.prediction,"label")
        receipt=review(src,pred,spec,approved=args.approve,ground_truth=gt,min_dice=args.min_dice)
    path=write_evidence(args.output,src,pred,spec,ground_truth=gt,min_dice=args.min_dice,receipt=receipt,device=getattr(args,"device","not_recorded_review_only"),configuration=doc.get("config") if args.command=="predict" else None)
    result=check_evidence(path)
    print(json.dumps({"passed":result["passed"],"scope":result["validation_scope"],"reviewed":receipt is not None}))
    return 0 if result["passed"] else 2

if __name__=="__main__": raise SystemExit(main())
