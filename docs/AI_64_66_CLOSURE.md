# AI-64/66: actual training workflows and failed-pilot follow-up

The first actual four-case public CTA pilot (PR #12, job 151088596616)
executed both two-epoch models. It failed scientific accuracy expectations:
mean TL Dice 0.0242605 (CE) and 0.0245048 (topology); FL Dice
0.000177766 and 0.000178741. The results do not establish any improvement.
See https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49116731931/job/151088596616.
The final eight prospective test cases remain untouched.

## AI-64

The learned coarse-to-fine study first trains a binary lumen localization
model on development-only data, then derives the fine training regions
solely from its image predictions. Ground truth checks coverage and
supervises training; it never extends a predicted ROI. Coarse training
predictions are in-sample, not cross-fitted, a remaining limitation.
Train/validation ROI gate failures block fine training. An optional
max_roi_fraction rejects a whole-scan false-positive localization.
Fine prediction returns to original full image space before scoring.
Artificial ROI boundary contact is retained as a failed engineering gate.

    python scripts/ai_cascade_study.py train-cascade dataset.json cascade.json run --device cuda:0 --reuse
    python scripts/ai_cascade_study.py evaluate-cascade dataset.json run --reuse

cascade.json: coarse and fine (each existing model/policy patch-training
configuration; classes=2 and 3 respectively), roi (coarse_spacing_mm,
fine_spacing_mm, margin_mm, max_voxels, optional max_roi_fraction),
min_development_coverage, min_test_dice, max_host_bytes. Both models and
data identities are frozen before final held-out scoring. New optional
architecture kind="unet", channels, depth uses actual 3D encoder-decoder.
foreground_sampling="class" samples the foreground classes uniformly
instead of by voxel count. Currently incompatible with mmap sampling;
the implementation explicitly rejects that combination. Changing training
implementation invalidates older checkpoint code hashes: continue old
runs using their pinned original code, never silently migrate checkpoints.

The follow-up CPU public pilot uses cases 3/4 (training), 26 (validation),
30/31 (pilot scoring) from the full study's development patients only.
Eight epochs, 6/3 mm coarse/fine grids, U-Net, fixed foreground/background
sampling, class-balanced fine sampling, 0.95 development coverage,
0.65 maximum ROI fraction, and 0.8 final pilot Dice gate. A blocked
localization is a meaningful negative outcome, not a successful trained
cascade. It is not comparable to the initial pilot as a controlled
architecture-only ablation (data, model and training budget changed).

## AI-66

    python scripts/ai_cascade_study.py train-semi dataset.json semi.json run --device cuda:0 --reuse
    python scripts/ai_cascade_study.py evaluate-semi dataset.json run --reuse

semi.json: model (3-class existing architecture), unlabeled_train_groups,
patch_size, epochs, steps_per_epoch, learning_rate, mean, std, seed,
threshold, weight, ema, strong_noise_std, min_test_dice, max_host_bytes.
Withhold groups only from the training split. Their references are not
opened for optimization or ROI selection. Supervised zero-weight control
and EMA use identical seed, labeled batch sequence, optimizer and epoch
budget. Validation is fixed patch monitoring without early stopping.
Completed variants are immutable and reused; partially completed
variants are not epoch-resumable in this small ablation.
Final whole-image scoring and paired bootstrap use independent case
packs. No active-learning policy or external unlabeled cohort has been
scientifically qualified. The existing active-learning ranker is still
an optional prioritization primitive.

## Scope and remaining gates

Synthetic CI tests actual network forward/backward, actual two-stage
training, independent original-grid scoring and withheld-reference
training. New public follow-up CI executes only a reduced-grid
development pilot; full GPU training, real annotated expert flap/tear,
patient-specific FSI, and native coupled 0D/1D/3D qualification are still
open. Do not report clinical or release qualification from a successful
workflow execution. Native 1D tapered Y rest-state regression on PR #10
is separate: Fortran links now, but strict static equilibrium fails on
the inspected solver revision. Arterial area reconstruction and geometric
source/pressure flux cancellation need independent well-balanced analysis.
No numerical tolerance is relaxed here.
