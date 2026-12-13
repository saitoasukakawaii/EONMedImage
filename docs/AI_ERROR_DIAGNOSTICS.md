# Original-grid error attribution for TL/FL segmentation

Use this read-only diagnostic after an actual model run. It independently
checks immutable evidence and the dataset identity. It does not retrain,
infer, edit predictions, or select models on test scores.

    python scripts/ai_error_diagnostics.py dataset.json fine-run/test errors.json --require-roi --slab-mm 20

The 3x3 confusion matrix (reference rows, prediction columns; background,
TL, FL) distinguishes background false positives, missed lumen, and TL/FL
swaps. The union Dice separates localization/total-lumen errors from
class discrimination. For a verified crop, partition missing reference
voxels into those outside ROI and background misses or swaps inside ROI.
Given coverage c, the best possible whole-grid Dice if every retained
reference voxel were predicted perfectly and no other voxel predicted
is 2c/(1+c). Report this ceiling rather than silently scoring only ROI.
The optional within-ROI Dice is descriptive, not the qualification metric.
The optional physical LPS z slab profile is scan-relative, not a
centerline coordinate or an anatomical region correspondence. Oblique
volumes keep global statistics and explicitly abstain from the profile.

Compute counts in bounded blocks. Full-volume input and existing evidence
audit still require decoding and surface metrics; this is not a total
memory bound. No solver is run. Missing, corrupt or mixed-model evidence
is a failed audit; no complete-case average is published when a declared
case is missing. A complete audit of poor predictions does not indicate
a scientifically qualified model.

The previous real CTA CI uploads numeric receipts only and discards
medical images, predictions and weights. Those receipts do not contain
the joint label confusion matrix. Do not reconstruct swaps from Dice
alone or rerun accepted public calculations merely to fill this report.
Use locally retained evidence or integrate the diagnostic in a future
prospective experiment. Keep patient-level records local; export only
authorized anonymized aggregate numeric results. No test-driven tuning.


## Actual 30-epoch public fine-pilot finding

PR #19 job 151113157398 completed on pinned public Graz CTA. Both test
cases failed the prespecified scientific gate. Mean native-grid Dice:
TL 0.23758093; FL 0.02738201. Source:
https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49124527628/job/151113157398

The sanitized numeric-only excerpt is
docs/validation/ai_median_fine_pilot_numeric.json. It contains no arrays,
weights or private identifiers. Reconstruct exact integer TP/FP/FN from
voxel count, Dice and relative volume error and check the identities.
TL recall 14.78% / 17.58%; FL recall 2.74% / 0.52%. TL ROI coverage
84.88% / 93.98%, corresponding maximum attainable Dice 0.9182 / 0.9689
under an otherwise perfect ROI segmentation. FL coverage 98.66% / 100%.
Prediction volumes are only 45.16% / 29.48% of TL reference and
20.12% / 14.04% of FL reference. Both FP and FN remain important:
a larger box cannot resolve this by itself. The result does not identify
the number of TL/FL swaps; raw evidence is necessary for that.

    python scripts/ai_error_diagnostics.py --numeric-receipt docs/validation/ai_median_fine_pilot_numeric.json --numeric-output local-errors.json

This is exploratory failure diagnosis, not a new validation or proof of
a better model. Preserve both failed cases and the original scientific
thresholds. The next substantive experiment should use more training
patients and complete validation ROI checkpoint selection, with a
prospectively frozen crop policy and independent cases. Do not use the
pilot test references to repair the outputs, select the same test model,
or infer an optimal loss. The formal final eight subjects remain untouched.
