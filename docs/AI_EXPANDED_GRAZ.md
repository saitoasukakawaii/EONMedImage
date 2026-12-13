# Expanded public CTA fine study — AI-64 research qualification

The previous four-training-case pilot was scientifically inadequate.
Native-grid TL Dice averaged 0.23758093 and FL 0.02738201. Exact numeric
attribution is in PR #23. Most false negatives were inside the ROI;
expanding the crop alone cannot address that problem. Do not repeat
the old 30-epoch run merely to obtain another receipt.

## Prespecified next experiment

New development-only protocol: train 1–12, validation 25–28, pilot
scoring 13–14. Prior exploratory test subjects may now be part of
development, but are not independent new pilot scoring subjects.
Final study cases 33–40 are never imported by this experiment. This is
a small nonrandom pilot, not the formal 40-case nnU-Net benchmark.
The scientific changes are not a controlled one-factor ablation:
larger training cohort, larger patch, CE+Dice baseline without a
topology penalty, full validation ROI selection and new evaluation cases.

| Setting | Value |
|---|---|
| Training / validation / pilot test | 12 / 4 / 2 |
| Fine spacing | nominal 2 mm isotropic, endpoint-preserving |
| Model | 3D U-Net, 8 initial channels, depth 2 |
| Patch | 32 x 32 x 32, nominal 64 mm physical field |
| Epochs / patches per case | 20 / 12 (2880 planned updates) |
| Loss | CE + foreground class Dice, no clDice |
| Sampling | 50% foreground, class-balanced centers |
| Optimizer / seed | AdamW, lr 0.001, seed 61 |
| Selection | epochs 5/10/15/20 + patch-loss winner |
| ROI margin candidates | 20/30/40/50/60 mm |
| Unchanged acceptance | class ROI coverage >=0.95, FOV <=0.65, class Dice >=0.8 |

The statistical prior is fitted from training groups only. Margins
are checked on all train/validation cases, without using test labels.
A failed development gate blocks training. Original-volume test
scoring retains both classes and artificial crop-face flags. Whole
derived validation volumes select an already trained checkpoint, with
worst-class mean Dice prioritized. Report exact class confusion and
ROI miss attribution in the new numeric receipt. No retrospective
threshold adjustment, output correction, or test-driven model choice.
No clinical or superiority claim.

## Persistent local workspace

    python scripts/ai_graz_expanded_fine.py --workspace study --stage prepare --out data-ready.json
    python scripts/ai_graz_expanded_fine.py --workspace study --stage train --reuse --max-epochs 5 --out block1.json
    python scripts/ai_graz_expanded_fine.py --workspace study --stage train --reuse --out trained.json
    python scripts/ai_graz_expanded_fine.py --workspace study --stage evaluate --reuse --out results.json
    python scripts/ai_graz_expanded_fine.py --workspace study --stage verify --reuse --out audited.json

For GPU, add --device cuda:0 to **every** stage and set
CUBLAS_WORKSPACE_CONFIG=:4096:8 before execution. Device and software
identity are frozen, CUDA AMP is explicitly selected on GPU, and no
silent CPU fallback or cross-device continuation occurs. This is
the existing custom patch U-Net, not the upstream nnU-Net trainer.
The original full 40-case GPU nnU-Net study remains available via
scripts/ai_graz_study.py; it is still a separate unexecuted scientific
experiment unless actual receipts are present.

The subset importer publishes one case at a time, verifies source
file and dataset hashes, rejects duplicate numeric image contents,
and resumes without downloading existing verified cases. Invalid
existing cases must be investigated rather than overwritten. The
combined manifest is published only after all expected cases are
complete. Default source-storage cap is 12 GB decimal, with per-scan
byte/voxel caps and free-space preflight. This cap excludes derived
cache, checkpoints and evidence; reserve additional space and RAM.
Do not assume hosted runners have enough space. If data cannot fit,
fail explicitly rather than dropping cases. Local workspace keeps
raw predictions, checkpoints and audit evidence. CI's ephemeral
workspace is not persistent across jobs; only sanitized numeric
receipts are published. The previous pilots did not retain raw
arrays, so the new experiment must acquire its own source data.

The dedicated CI includes actual synthetic partial/resumed fine
training with checkpoint byte preservation, data-import recovery
using a source fixture, final-case exclusion and immutable policy
tests. The public job is new, not a rerun of the prior accepted
execution. Its runtime and Dice are unknown until actual receipts
return. No real GPU/Slurm access or full 40-case training is claimed.
