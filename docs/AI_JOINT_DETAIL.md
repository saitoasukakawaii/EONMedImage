# AI-126–127: joint two-scale ROI segmentation and tear instance heads

This development-only baseline trains two connected scales on the same
candidate-derived ROI. The coarse network sees a reduced grid; its
upsampled probability channels enter the fine model without detachment.
The original-grid partial-label objective supervises both outputs.
The fine shared features also predict a tear center heatmap and three
voxel-axis physical offset components in millimetres.

    python -m eonmedimage.ai_pipeline.joint_detail spec.json output

Spec schema eonmedimage.ai.joint-detail.v1: detail_root and externally
saved detail_receipt_sha256 (a READY_NOT_TRAINED derived development
dataset from detail_development), device, channels, coarse_factor
(2 or 4), epochs, learning_rate, mean, std, seed, max_case_voxels,
max_instances, sigma_mm, center_pos_weight, coarse_weight,
center_weight, offset_weight, dice_weight, thin_weight,
min_instance_train_groups. The whole candidate ROI must fit the
explicit budget; no hidden crop or reference-driven expansion occurs.

Six-connected tear components (label 4) are voxel instance proxies.
Only exhaustive untruncated annotations supervise center/offset
heads. Any tear touching the ROI boundary disables its ROI's instance
supervision; unknown/partial labels do not become negative centers.
Explicit exhaustive negative crops supervise absence. A positive
training-group gate prevents claiming instance training on lumen-only
data. Validation selects using fine marginal CE, not test labels.
This baseline is single-device and not epoch-resumable.

decode_instances uses finite center logits, physical NMS, offset-based
nearest-center assignment and explicit budgets. Unassigned voxels
remain visible; ROI-local instance IDs are not global anatomical
identities. fuse_proposals maps already aligned native ROI predictions
into a separate thin-target addition proposal. Disagreement across
overlapping ROIs or conflict with a nonzero original label abstains;
the coarse result is never overwritten. Zero local labels are not
proof of anatomical absence.

CI exercises actual joint gradients and one small synthetic
candidate-derived training epoch. No real specialist accuracy,
global whole-CTA joint locator training, or clinical detection claim.
