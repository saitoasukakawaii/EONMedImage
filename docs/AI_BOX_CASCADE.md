# AI-64 box-to-fine closure (research only)

This connects a validation-qualified whole-field locator to actual
fine TL/FL segmentation. It does not reinterpret the box as a mask.
Existing global-localizer code and public pilot remain unchanged;
the pending real CTA experiments are not rerun by the dedicated
box-cascade workflow.

## Local study

Use the same original dataset manifest and completed localizer as in
AI_GLOBAL_LOCALIZER.md. The localizer must pass its validation
coverage and size gates for the explicit strategy. Its training-only
median, cached validation boxes and chosen margin are independently
replayed before fine training. Both strategy options are deliberately
kept separate; choose the comparison prospectively, never from test
scores. For a matched comparison, create one fine policy for median
and one for learned with all other fields identical.

Example fine.json:

    {"strategy":"learned",
     "fine":{"model":{"kind":"unet","classes":3,"channels":8,"depth":2},
       "policy":{"patch_size":[32,32,32],"patches_per_case":8,"epochs":30,
         "learning_rate":0.001,"mean":0,"std":300,"seed":17,
         "foreground_fraction":0.5,"foreground_sampling":"class","amp":true,
         "loss":{"kind":"vascular","vessel_ids":[1,2],"topology_weight":0.1,"iterations":3}}},
     "fine_spacing_mm":[1.2,1.2,1.2],"min_development_coverage":0.95,
     "min_test_dice":0.8,"max_roi_voxels":64000000,
     "max_output_voxels":300000000,"max_host_bytes":4000000000}

The numerical values are research configuration examples, not clinical
thresholds. AMP requires CUDA. Class sampling is currently uncached.
Explicit spacing/patch sizes may fail on small or anisotropic cases;
do not silently pad or relax acceptance. The memory estimate applies
to fine inference, not total original-volume decoding or metrics.

    python scripts/ai_box_cascade.py train dataset.json locator fine.json learned-run --device cuda:0 --reuse
    python scripts/ai_box_cascade.py evaluate dataset.json learned-run --reuse
    python scripts/ai_box_cascade.py evaluate dataset.json learned-run --verify-only

Train only after locator validation passes. Derive training and
validation crop from frozen image-only localization; reuse cached
validation predictions. GT only checks coverage and supplies supervision.
Training ROIs are in-sample locator predictions (not cross-fitted).
No held-out images or labels are opened during training. The fine data
and localizer identity are bound to epoch-resumable Patch Trainer.
The original locator does not need to be retrained.

Return fine labels to the original source grid. Keep empty predictions,
failed ROI gates, missing classes, crop boundary contacts and below-gate
Dice as failures. Independently reconstruct physical bounds, coverage,
ROI fraction and artificial face contact. Localizer receipt and geometry
are stored inside the hash-checked evidence pack; checksum records are
not signatures or proof of model origin. Existing checked packs are
reused. Verify-only never launches inference or fills missing cases.

For matched median and learned runs:

    python scripts/ai_box_cascade.py compare dataset.json median-run learned-run

This checks matching source, locator, fine model architecture, optimizer,
sampling, epochs, device and gates. Paired group bootstrap compares the
actual full-grid evidence. No inference or model selection occurs in
comparison. Different physical crop sizes can yield different training
patch content; this is a matched-budget end-to-end method comparison,
not a pure loss-only ablation.

## Validation boundary

Dedicated CI trains both strategies and small fine models on actual
synthetic data, hides all test files during training, checks native-grid
prediction evidence, verifies a no-model-run audit and rejects tampering.
It does not download another public dataset or rerun the existing
eight-case locator pilot. The public pilot's temporary weights are
not uploaded; actual fine CTA training needs a controlled local copy of
the frozen locator and data. No true patient FSI, clinical segmentation
performance or full 40-case GPU training is claimed.
