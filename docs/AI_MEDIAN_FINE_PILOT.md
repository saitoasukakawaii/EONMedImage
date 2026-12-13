# AI-64 actual fine training after statistical ROI localization

## Prior actual result and decision

The prior eight-case global locator pilot (PR #15, job 151096055585)
reported 100% TL and FL coverage on both pilot held-out cases. Mean ROI
fraction was 11.1750649% for median and 11.4044836% for learned.
Both selected 20 mm on validation. The learned model showed no advantage
on this small sample. This is localization, not a segmentation Dice.
Keep the actual prior numeric receipt:
https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49119102119/job/151096055585

For a next-stage exploratory fine model, choose the statistical median
rather than rerunning the completed CNN locator experiment. Its temporary
data/model artifacts were not retained by CI. Reconstruct the prior from
the same training cases and pinned data. The separate median-only receipt
contains no neural weights. This is a new experiment, not a direct
controlled comparison with the first failed segmentation pilot.

## Frozen public pilot

Training 5–8, validation 9–10, pilot scoring 11–12. These are all within
the original full-study development pool; cases 33–40 remain untouched.
Predeclare margins 20,30,40,50 mm, selecting the smallest margin meeting
the unchanged 95% coverage and 65% maximum FOV gates on ALL training and
validation cases. Unlike the earlier locator, this expressly checks
training coverage before freezing the margin, so insufficient development
coverage can block fine training. No test data are used to select margin.
20 mm is the prior selected value, not guaranteed to satisfy this new
all-development gate. Report every candidate, including failures.

Train a 3D U-Net (8 initial channels, depth 2) for 30 epochs, 16 patches
per training case per epoch, 24^3 patch, 2 mm fine physical grid,
class-balanced foreground sampling, CE+Dice+0.1 clDice. Fixed seed 53.
This is a modest CPU pilot, not nnU-Net or full 40-case GPU training.
Score on the complete original CTA grids, using the existing 0.8 Dice
gate, per-class coverage and artificial face contact. If an evaluation
runtime error occurs, mark execution failure, not just a low Dice score.
No raw medical data or weights published. A scientific gate failure
remains visible even when the experiment executes successfully.

## Memory and exact metrics

The union of both foreground masks provides an exact evaluation-only
bounding region. Computing surface distances on this region instead of
the entire empty CT background does not omit any false-positive or
false-negative voxel. Erosion uses the same zero exterior boundary and
all surface voxels are retained. The regression tests compare exact
numeric results to the former full-grid EDT for anisotropic spacing,
disjoint masks, boundary contact, single-plane and single-voxel cases.
There is no claim of a universal memory bound if the union is very large.

## Local execution

    python scripts/ai_median_locator.py dataset.json roi-policy.json locator --reuse
    python scripts/ai_box_cascade.py train dataset.json locator fine.json fine-run --device cuda:0 --reuse
    python scripts/ai_box_cascade.py evaluate dataset.json fine-run --reuse
    python scripts/ai_box_cascade.py evaluate dataset.json fine-run --verify-only

The median-only receipt is compatible with the box-cascade median
strategy; its model_sha256 field identifies a statistical-prior asset,
not neural weights. It cannot be passed as a learned locator or used
as a matched comparison requiring a shared CNN localizer. Existing
completed CNN-localizer experiments are not re-run by this new workflow.
Changing the implementation changes code identity; continue previous
local runs using their original pinned code rather than bypassing the
receipt checks. Full clinical/physiological qualification remains open.
