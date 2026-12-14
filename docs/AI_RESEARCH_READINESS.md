# AI-117–120: research readiness over existing native results

The readiness checker does not run model inference, GPU training,
mesh generation, FSI or publish a release. It ties independent existing
scientific evidence to explicit prospective gates and reports missing
or failed stages. All data and receipts remain local.

    python -m eonmedimage.ai_pipeline.research_readiness spec.json audit.json
    python -m eonmedimage.ai_pipeline.research_readiness spec.json audit.json --verify-sha256 SHA

Spec schema eonmedimage.ai.research-readiness.v1 has gates and stages.
The gates are foundation_min_dice, graz_min_dice, ensemble_min_dice,
min_foundation_groups, min_ensemble_groups, min_downstream_groups,
min_calibration_coverage and max_calibrated_brier. All are explicit
(no suggested clinical values). Freeze justified research thresholds
before running experiments. This checker cannot authenticate when
they were selected or the provenance of a supplied dataset.

The exact stages are sam, vista, graz, transfer, ensemble, downstream.
Use null for any not yet available; missing never passes.

* sam/vista: spec (foundation_study spec), run, result_sha256,
  source_kind (operator-declared public_reference or
  operator_approved_patient). Recheck local weights/tensors and
  source/runtime with preflight, then verify existing original-grid
  evidence without inference. Both native backends are required.
* graz: study, result_sha256. Check data assets, frozen full study
  and independent final eight-case replay. Only operational reused
  flags may differ from the saved result.
* transfer: root, plan_sha256. Check all matched v2 full/LoRA
  ablation arms and optimizer update counts.
* ensemble: spec, run, result_sha256, source_kind. Recheck original
  evidence, six-class coverage, calibration and test gates, and
  require every transfer arm receipt in the ensemble.
* downstream: list of distinct case, spec, archive, archive_sha256
  entries. Each case must be a frozen ensemble test case, and both
  original prediction manifests must belong to its independent model
  evidence. Recompute existing reviewed geometry/mesh/native FSI
  diagnostics and verify archive identity. The two original segmentation
  gates and paired numerical history must pass. Count patient groups,
  not number of variants.

Use pinned code and the same qualified local runtimes. The Graz
verify-only implementation briefly acquires its existing evaluation
lock; never inspect a live workspace. Large weight/state verification
may need substantial CPU memory. The operator is responsible for
actual non-synthetic data, independent annotation, valid prompting,
physically appropriate boundary conditions and approval. No clinical
accuracy or causal uncertainty claim follows from the gate; even
all gates met is only declared research readiness. There is no
automatic release or clinical authorization. CI exercises missing
and forged evidence rejection and linkage contracts using fixtures,
not a new patient or GPU experiment.
