# Formal Graz study: stage plans and recovery

This is a local orchestration layer for the already frozen 40-case nnU-Net
protocol. It does not start a new public-data experiment in CI and does
not submit remote Slurm jobs. It requires a compatible operator-controlled
server environment, initialized study, storage and GPU.

## Initialize on a GPU allocation

Use the existing pinned full-study contract and the exact runtime after
the native checkpoint-format compatibility branch is qualified:

    python scripts/ai_graz_study.py init init.json /data/graz-study

Do not reuse a study initialized under different implementation hashes.
Use a new workspace or the original pinned source for old studies.
The 24/8/8 split, plans, trainer names and gates remain unchanged.
The original study runtime checks CUDA during each stage, including
data preparation. Consequently the generated scripts currently request
one GPU for each stage. This is conservative, not optimal GPU utilization.

## Freeze four stage scripts

Example resources.json (adapt actual partition, memory and time to site):

    {"data":{"partition":"gpu","cpus":8,"memory_gib":96,"walltime_minutes":360},
     "baseline":{"partition":"gpu","cpus":8,"memory_gib":64,"walltime_minutes":2880},
     "topology":{"partition":"gpu","cpus":8,"memory_gib":64,"walltime_minutes":2880},
     "evaluate":{"partition":"gpu","cpus":8,"memory_gib":96,"walltime_minutes":720}}

These are illustrative requests, not measured requirements or promises.
Site limits and available storage must be checked before submission.
The initialized study timeout must allow the requested stage duration.
Create the plan outside the study directory:

    python -m eonmedimage.ai_pipeline.graz_execution plan /data/graz-study resources.json /data/graz-jobs

Save the printed plan_sha256 separately. Script text is reconstructed
from the frozen plan and verified, including when a checksum ledger is
changed. No GPU probe is performed for plan generation or artifact status.
Only submit jobs when their actual resources and paths are approved.
The operator can submit serial jobs with real Slurm afterok dependencies:

    D=$(sbatch --parsable /data/graz-jobs/data.sh)
    B=$(sbatch --parsable --dependency=afterok:"$D" /data/graz-jobs/baseline.sh)
    T=$(sbatch --parsable --dependency=afterok:"$B" /data/graz-jobs/topology.sh)
    sbatch --dependency=afterok:"$T" /data/graz-jobs/evaluate.sh

These commands assume ordinary single-cluster numeric job IDs. On
federated clusters, follow site-specific job ID and dependency syntax.
Do not submit multiple plans for the same workspace or run direct study
commands while a plan is active. Existing locks are never stolen.

## Recovery

Completed stages verify existing artifacts before reuse. A failed data
preparation retains the verified raw export inventory. If native
preprocessing is partial, inspect it and explicitly archive the partial
preprocessed/results folders after establishing no active process.
The retry verifies and reuses the raw export and preserves previous logs.
It does not silently trust incomplete plans or overwrite partial outputs.

For interrupted native training, inspect the exact upstream selected
checkpoint and approve its digest. Create a *new* execution plan with
--resume-json containing a mapping such as {"baseline":"<64 hex SHA256>"}.
Use the actual verified checkpoint digest, not this placeholder.
Do not auto-adopt an orphan final checkpoint. Completed models are
checked rather than retrained. Timeout/interruption may require explicit
operator investigation and stale-lock removal after verifying no live job.

## Audit without inference

    python -m eonmedimage.ai_pipeline.graz_execution status /data/graz-jobs/plan.json "$PLAN_SHA"
    python scripts/ai_graz_study.py evaluate /data/graz-study --verify-only

Status checks data/model artifact hashes; it is not an accuracy pass or
a live scheduler query. Verify-only independently rechecks all original
cohort evidence, frozen configs and paired comparison without constructing
a model registry or invoking inference. Missing/corrupt packs are failures,
not requests to regenerate predictions. It does not overwrite the stored
evaluation summary. It still needs local data, code and CPU RAM for
independent metrics. A completed failed-science result is audited rather
than silently rerun by the stage executor. Evaluation returns a nonzero
exit code when scientific gates fail; the numerical records are retained.

Dedicated CI uses synthetic/mock artifact fixtures for scheduling and
recovery, and actual local evidence packs for no-inference verification.
It is not an actual Slurm submission, GPU performance measurement or
formal 40-case scientific result. The independent 18-case CPU pilot
remains untouched.
