# Whole-validation-volume checkpoint selection

The patch trainer's existing default selects by loss on fixed validation
patches. That may not select the best whole-ROI true/false lumen segmentation.
This optional selection step compares explicit already-trained epochs, with
the patch-loss winner optionally included. No optimizer steps, no test
access and no threshold changes occur. It does not claim an improvement
before a prospective held-out comparison.

For each selected epoch, infer once on each complete validation volume
in the training manifest. Cache the aligned prediction and bind it to
source/reference/checkpoint/configuration hashes. Recompute class TP/FP/FN
and Dice from those masks during subsequent audit. Missing predicted
classes receive zero Dice. Each validation reference must contain both
classes. Aggregate equally across patient groups, not voxels. Select
the epoch maximizing the smaller of the two class mean Dice scores,
then the average of both class means, then the earlier epoch.

The complete *derived validation ROI* is scored, not the original CTA
when training used a cropped dataset. Independent native-grid test
evaluation, including the original ROI coverage and artificial-face
checks, remains required. This is model selection, not clinical
qualification. The candidate list is frozen before selection; no
test scores may be used to add candidate epochs. At most 16 explicit
epochs plus the existing patch-loss winner are supported.

Standalone:
    python scripts/ai_checkpoint_selection.py dataset.json training policy.json selected --device cuda:0
    python scripts/ai_checkpoint_selection.py dataset.json training policy.json selected --device cuda:0 --verify-only

Example policy for a completed 30-epoch run:
    {"candidate_epochs":[10,20,30],"include_patch_best":true}

The standalone tool expects the exact original training manifest and
training implementation. Existing checkpoints from older revisions must
be used with their pinned code; do not bypass the code identity check.
Selection can be performed on CPU or an explicitly chosen GPU. Audit
uses existing predictions and checksums without invoking inference.
It is local; do not publish validation volumes, weights or case hashes.

For box-cascade studies, add optional top-level checkpoint_selection
with the policy above to the fine configuration before training.
The fine model is published from the selected checkpoint, not from
the patch-loss winner unless that checkpoint wins. The evidence binds
the selection receipt, model asset, training contract and data.
Without this field, the existing default is unchanged. The new code
does not migrate older frozen study contracts. The real CTA pilot on
PR #19 is unchanged and still follows its original selection policy.

Dedicated CI tests actual two-epoch synthetic optimization, no test
file access, selected model export, verification without inference,
candidate and model receipt tampering, and the integrated cached
box cascade. No additional real-data training is requested by this
new workflow. Scientific accuracy, server throughput and real GPU
performance remain separately qualified.
