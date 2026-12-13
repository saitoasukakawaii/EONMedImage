# AI-112: bounded matched v2 ablations and ensemble export compatibility

The v2 trainer can execute matched full/frozen/LoRA arms, loss,
geometry, EMA or intensity augmentation contrasts. All undeclared
policy fields must match. Full/frozen/LoRA use the same compatible
encoder asset SHA; no foundation weight conversion is performed.
Validation uses the same marginal CE on fixed patches in all arms.

    python -m eonmedimage.ai_pipeline.resumable_ablation plan spec.json jobs
    python -m eonmedimage.ai_pipeline.resumable_ablation run jobs PLAN_SHA baseline
    python -m eonmedimage.ai_pipeline.resumable_ablation status jobs PLAN_SHA

Spec schema eonmedimage.ai.resumable-ablation.v2 contains contrast,
dataset, declaration, device (cpu or cuda:0), policies (absolute
v2 policy paths, including baseline), and resources. Resources are
partition, cpus, memory_gib, walltime_minutes and max_epochs_per_job.
No default cluster or GPU allocation is inferred. One immutable
Slurm script per arm is generated. Submit it on the approved cluster
only when ready; the tool never invokes sbatch. Each invocation
runs at most the frozen epoch budget, then exits. Run the same script
again after verifying the previous job ended. Completed epochs and
exports are independently checked, not retrained. No automatic
resubmission or lock removal. A partial initialization with missing
receipt requires operator inspection, not silent adoption.

Status compares actual optimizer update counts and a common
development validation metric, not statistical superiority or
held-out accuracy. The augmentation contrast is intensity perturbation
domain generalization, not a trained site-adaptation protocol.
No test images or labels are used in development.

The ensemble loader now accepts a v2 final export via its original
entry schema: run points to <arm>/final, receipt_sha256 is that
receipt's SHA and development_manifest is the exact development
manifest. It independently verifies the epoch chain and best export
tensors before using them. v1 receipts remain supported; previously
frozen v1 ensemble studies must use their pinned ensemble source
to reproduce original code identity, not rerun inference because
the current code was upgraded. No prior receipts are migrated.

CI exercises real small matched CPU full/LoRA training, bounded
continuation, no completed retraining, v2 ensemble ingestion and
script tamper rejection. Real transfer improvement and medical
accuracy remain unverified.
