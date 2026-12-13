# AI-81–85: explicit interactive 3D candidates

The existing native registry already exposes nnU-Net, MONAI, NVIDIA
VISTA3D/CTMR and TotalSegmentator; their original qualification limits
remain. The new local command is a capability catalog plus a binary
point-prompt candidate interface. It does not download a foundation
model, convert its weights, or claim compatibility with arbitrary SAM
or VISTA checkpoints.

    python -m eonmedimage.ai_pipeline.interactive catalog
    python -m eonmedimage.ai_pipeline.interactive propose image.npz plan.json local-candidate --device cpu
    python -m eonmedimage.ai_pipeline.interactive check local-candidate

The plan has exactly the following fields:
model (existing ModelSpec, one foreground label), roi_start_xyz and
roi_stop_xyz (explicit half-open native voxel bounds),
positive_lps_mm and negative_lps_mm (nonempty arrays of LPS triples),
inference_spacing_mm (null or three positive mm values),
max_source_voxels, max_roi_voxels (positive budgets), backend_config.

For backend point-prototype use the implementation SHA printed by
catalog as asset_sha256 and backend_config with intensity_scale,
distance_cap_mm and spatial_weight. It estimates median intensities
from the user's positive and negative clicks and compares absolute
intensity distances plus clipped physical-distance fields. It is a
same-image few-click baseline, NOT trained few-shot transfer learning.
For point-torchscript use the actual trusted local model file SHA and
backend_config with model_path, mean, std, distance_cap_mm. The
operator must supply a compatible offline TorchScript model with a
float32 [1,3,X,Y,Z] input (normalized intensity, positive and negative
distance fields) and floating [1,2,X,Y,Z] logits (background/foreground).
This is a custom ABI, not native SAM prompt semantics. Only load
trusted executable models in an isolated environment.

Points are snapped to nearest physical-grid voxel centers; out-of-grid,
duplicate and colliding prompts are rejected. Optional inference-grid
resampling uses the existing physical-grid machinery; labels are
mapped back by nearest neighbor onto the explicit native ROI and
embedded in the original grid. The budgets constrain voxel counts,
not neural network peak allocation. An ROI is user supplied, not
derived from held-out ground truth.

The original output is preserved even if prompts are contradicted or
an artificial ROI face is touched. Independent check recomputes prompt
agreement and connected-component diagnostics without running a model.
Do not treat clicked voxels as independent evaluation evidence, zero
as confirmed annotated background, or a structural pass as anatomical
acceptance. No automatic correction or review is performed. Never
upload images, coordinates, hashes or packs. Real pretrained prompt
models, trained transfer learning and patient-specific accuracy are
still open; CI uses a real small traced TorchScript test model only.
