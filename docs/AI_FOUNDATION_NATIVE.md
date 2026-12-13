# AI-91–92: native SAM-Med3D and VISTA3D point prompts

Use separately installed trusted local model weights and code. No
downloads occur. See the original upstream SAM-Med3D repository
(https://github.com/uni-medical/SAM-Med3D) and MONAI 1.5.1 native
VISTA3D source (https://github.com/Project-MONAI/MONAI/blob/1.5.1/monai/networks/nets/vista3d.py).
The native adapters do not use a ground truth mask to synthesize prompts.

    python -m eonmedimage.ai_pipeline.foundation_native propose image.npz plan.json candidate --device cuda:0
    python -m eonmedimage.ai_pipeline.foundation_native check candidate

The plan uses the same fields and explicit physical ROI/positive and
negative LPS prompts as AI_INTERACTIVE.md. ModelSpec has a single
foreground label and backend sam-med3d-native or vista3d-native.
asset_sha256 is the actual checkpoint file hash. backend_config
contains checkpoint, state_key (null for plain state dict, or model,
model_state_dict, state_dict), mean, std, clip_range (null or explicit
finite increasing bounds). All normalization must be supplied to
match the specific weights. No arbitrary model conversion or download.

SAM adds source_root, source_sha256 (inventory of the trusted exported
source snapshot), architecture (vit_b, vit_b_ori, vit_l or vit_h).
Use a fresh isolated interpreter with upstream dependencies installed;
the source snapshot must include segment_anything and its dependencies
from the repository. No source mutation or implicit checkpoint loading.
Use the exact native cubic encoder shape, including any explicitly
declared physical inference-grid resampling. Calls image_encoder,
prompt_encoder and mask_decoder with supplied point coordinates and
labels, then trilinearly restores low-resolution logits. No automatic
iterative click generation, ground-truth prompts or guessed padding.

VISTA adds monai_version ("1.5.1"), encoder_embed_dim (48 for the
published architecture; 8/16/32 for explicitly compatible research
checkpoints), prompt_class (null or explicit supported/novel embedding
ID), special_points (boolean; special point labels 2/3 versus ordinary
0/1). CT only. Direct native single-patch point forward; all dimensions
multiples of 16 and at least 32. This is not the official bundle's
automatic crop, resampling, sliding-window or preprocessing pipeline.
Do not claim exact reproduction of bundle results or choose an
anatomical class or normalization autonomously.

The actual logits must be finite and preserve the inference grid.
The binary candidate is mapped to the explicit native ROI, outside
which zero is not a confirmed background annotation. Preserve prompt
disagreement and crop face touches, never auto-correct. Verify-only
recomputes diagnostics from the evidence pack without model inference.
Keep all data and paths local.

CI exercises the real MONAI native point forward with a small
random-weight VISTA architecture and a synthetic SAM decoder interface.
Published SAM-Med3D and VISTA3D pretrained weights and actual
independent clinical/medical accuracy have not been run or qualified.
