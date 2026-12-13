# AI-129–130: group-level segmentation-to-FSI sensitivity and HPC evaluation compatibility

The existing dissection ensemble loader now accepts a complete HPC final
export through the existing model entry schema. Set run to <hpc>/final,
receipt_sha256 to the externally pinned receipt hash, and
development_manifest to the exact training development manifest.
The loader verifies the frozen epoch chain and reconstructed final
tensors before accepting the model. v1/v2 receipt paths remain.
Previously completed ensemble studies use their pinned older source;
no existing inference evidence is rewritten or retrained.

    python -m eonmedimage.ai_pipeline.propagation_cohort spec.json audit.json
    python -m eonmedimage.ai_pipeline.propagation_cohort spec.json audit.json --verify-sha256 SHA

Spec schema eonmedimage.ai.propagation-cohort.v1 contains ensemble_spec,
ensemble_run, ensemble_result_sha256, baseline_model, variant_model,
pairs (exact map of ALL frozen test case IDs to null or an existing
downstream pair with spec, archive and archive_sha256), min_groups
(at least two), bootstrap_samples (100–20000), seed, association_label
(1–6). Predeclare model order, test cases and analysis policy;
a checker cannot authenticate prospective timing or patient provenance.

The ensemble is independently replayed without inference. Ordered
original prediction hashes must match the corresponding frozen model
predictions, not just any two predictions on the same scan. Existing
native downstream geometry/mesh/history is re-audited and its pinned
archive must match. Every missing, failed, incomplete or undefined case
is retained. Poor valid predictions are not silently excluded.
The report includes per-label segmentation deltas, reviewed anatomy
and mesh deltas, edit counts, FSI waveform RMSE and physical history
deltas when available. Patient groups receive equal weight. No full
cohort metric mean or bootstrap interval is reported if any case is
missing or undefined for that metric. A prespecified descriptive
Spearman association requires complete group data, at least three
groups and nonconstant values. No causal inference, error-bound or
clinical uncertainty claim follows from these statistics.

The audit does not train, infer, mesh, solve, approve or publish a
release. Code and synthetic regression are not GPU/clinical acceptance.
Real CUDA runtime and throughput, all full-study data, independent
six-class accuracy and patient-specific native receipts remain
required for actual production research readiness.
