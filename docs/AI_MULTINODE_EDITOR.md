# AI-153,155: multi-node allocation and local orthogonal editor

multinode_job freezes an already initialized HPC v2 or restricted
FSDP/DDP workspace. Its spec is eonmedimage.ai.multinode-job.v1:
kind (hpc2/fsdp), workspace, contract_sha256, partition,
cpus_per_rank, memory_gib_per_node, walltime_minutes, master_port,
max_epochs. All nodes must share identical paths and a trusted
filesystem. The operator selects a free master port and approved
cluster resources. Generate with:

    python -m eonmedimage.ai_pipeline.multinode_job plan spec.json job

The submit.sh uses one Slurm task per node and torchrun ranks on
that node. Actual allocation size/CPU count, ordered host list,
node rank and workspace are checked; GPU requests match ranks.
The tool never submits sbatch. Run only inside the approved
allocation; no automatic retry/requeue. Completed exports are
rechecked, not rerun. Real multi-node Slurm/NCCL is not qualified
by script tests.

The loopback-only workbench adds AI orthogonal slice editor.
Select a pinned original evidence directory; render three native
voxel axes with explicit intensity window. The brush is entered
as JSON operations with center_lps_mm, radius_mm, from, to.
Only matching old labels within physical spheres are changed.
Original evidence stays immutable. A new unreviewed edit proposal
stores exact operations, changed counts and array hash; verification
replays the operations from the original. A separate explicit
operator review action can publish a new reviewed evidence pack
using the existing review chain. Three orthogonal slices are
not a full 3D volume renderer or an anatomical validation.
No automatic approval, patient upload, treatment recommendation
or solver run. Tests exercise reflected anisotropic grids,
guarded edits, replay and script contracts.
