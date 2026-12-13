# AI-93–98: partial-label training and explicit encoder transfer

A real small 3D multiscale segmentation network has separate lumen,
flap, tear and wall/thrombus logit heads. Three directional detail
kernels and multiscale features feed the thin-structure heads. This
is an architecture baseline, not a trained specialist or an object
detector with bounding boxes. It uses mutually exclusive voxel labels
0 background, 1 TL, 2 FL, 3 flap, 4 tear, 5 wall, 6 thrombus.

At each observed positive voxel the target is exact. At a zero voxel,
the permitted set is background plus every unknown/partially annotated
class. Marginal CE is logsumexp(all logits) minus logsumexp(permitted
logits); fully unconstrained zero voxels contribute no supervision.
Dice uses known voxels and only positive-present classes, with
explicit thin-class positive CE weights. Confirmed negatives are
different from unknown. This assumes exclusive, correctly labeled
positives; it cannot establish the correctness of operator annotations.

    python -m eonmedimage.ai_pipeline.partial_training development.json declaration.json policy.json out --device cpu

The development manifest must use the existing dataset schema, with
only train and validation groups (do not put final test cases in this
manifest). declaration.json uses schema eonmedimage.ai.partial-development.v1,
class_ids exactly as above, cases keyed by case ID with reviewed=true,
image_sha256, reference_sha256 and states (each of the six semantic
classes: present, absent, partial or unknown). No implicit background
or model selection from test labels. Use the previous dissection coverage
audit on a separate complete study declaration when appropriate.

policy.json: channels, transfer, patch_size, patches_per_case, epochs,
learning_rate, mean, std, seed, foreground_fraction, max_case_voxels,
dice_weight, thin_weight, min_positive_train_groups (all six classes,
explicit nonnegative counts). Zero coverage is not qualification.
Validation patches are fixed; training uses class-balanced sampling.
Voxel budgets do not guarantee peak RAM. This baseline loads one case
at a time and does not support epoch resume or distributed training.
Use the prior production patch trainer for already-qualified full-label
jobs. Do not alter existing study implementation hashes.

transfer={"mode":"scratch"} initializes all weights. For full or frozen,
provide mode, encoder_path, encoder_sha256: a trusted compatible
DissectionNet encoder state dictionary. LoRA adds rank, alpha and
learns a low-rank residual on the frozen encoder fusion Conv3d 1x1x1;
task heads remain trainable. Zero-initialized residual preserves the
loaded encoder output initially. The best validation checkpoint is
saved as a standard merged model and encoder state dict; original
pretrained weights are not changed. An arbitrary SAM/VISTA encoder
checkpoint is not compatible. No weights are downloaded.

The receipt binds source hashes, policy, coverage and validation
history. CI runs actual synthetic forward/backward, marginal loss
gradient checks, frozen/LoRA and weight merge tests. Real public
thin-structure annotations, clinical performance, pretrained transfer
benefit and full-image held-out accuracy remain unverified.
