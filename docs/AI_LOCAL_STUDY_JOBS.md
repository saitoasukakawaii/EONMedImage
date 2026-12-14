# AI-147,149,150: local task DAG and research freeze

The local-study job planner creates bounded single-node scripts for
already frozen HPC v2 training workspaces, explicit inference requests,
and reviewed existing FSI handoffs. It does not submit or poll Slurm,
automatically approve anatomy, manufacture future checkpoint hashes,
or delete failed workspaces.

    python -m eonmedimage.ai_pipeline.local_study_jobs plan spec.json jobs
    python -m eonmedimage.ai_pipeline.local_study_jobs run jobs PLAN_SHA task
    python -m eonmedimage.ai_pipeline.local_study_jobs status jobs PLAN_SHA

Spec schema eonmedimage.ai.local-study-jobs.v1: tasks (named map).
Each task has kind (hpc2, inference or fsi), depends (task names),
resources (partition, cpus_per_rank, memory_gib, gpus,
walltime_minutes), inputs and absolute output. Cycles and overlapping
outputs are rejected. hpc2 inputs: contract_sha256 and max_epochs;
output is the existing initialized workspace. Inference inputs:
request, request_sha256. FSI inputs: evidence, evidence_sha256,
handoff, handoff_sha256, executable, solver_sha256, gates
(max_mass_m3_s, max_inlet_error_m3_s, max_residual), timeout_s.
FSI runs the existing reviewed EONMesh-prepared handoff with the
exact local EONSim executable and rechecks the native history.
It cannot infer patient-specific parameters or create a review.

Scripts run only upon operator execution/submission. Dependencies
are checked by verified artifacts, not scheduler exit codes.
Completed tasks are rechecked without retraining/inference/solve.
An incomplete successful epoch allocation can be continued. Failed
tasks are retained and block implicit retry; inspect them and use a
new explicitly approved plan. Existing inference requests must
already reference frozen model receipts; plan new inference after
training if the model receipt is not yet known. Multi-node HPC v2
uses its separate explicit torchrun launch policy, not these scripts.

    python -m eonmedimage.ai_pipeline.research_freeze freeze.json freeze-audit.json

Schema eonmedimage.ai.research-freeze.v1: candidate_spec,
candidate_archive, candidate_sha256, sources (exact EONMedImage,
EONMesh, EONSim-new keys, each checkout and commit), solver and
solver_sha256. The candidate audit is independently replayed;
source HEAD and clean checkout checks and loaded Python module
locations are required. The binary hash must match the actual
existing paired native solver runs. Missing or failed gates block
local freeze. Source revision is not authenticated build
provenance; a local freeze is not a GitHub release or clinical
certification. No patient files or paths are uploaded. Tests cover
DAG, artifact reuse contracts and local git pin checks, not a new
native clinical simulation.
