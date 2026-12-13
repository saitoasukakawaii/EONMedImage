# AI-105–107: thin-structure local inputs, tear instances and constrained pseudo-labels

thin_instances.plan_detail_rois derives one physical-margin native
bounding box per connected component of an existing candidate mask
(not a reference). Every candidate is retained; source-face clipping
and overlapping ROI budgets are explicit. detail_input extracts a
specific planned intensity ROI and optionally resamples it using the
existing physical-grid implementation. This prepares local inputs;
it does not train or qualify a high-resolution specialist.

score_instances takes aligned predicted and independently declared
exhaustive binary reference tear masks. Six-connected components
represent instances. Assignment maximizes valid match cardinality
first and then overlap IoU subject to explicit IoU and physical
centroid-distance thresholds. Reports false positives, missed
instances, split/merge overlaps and physical volume/centroid
diagnostics. Empty cases have undefined precision/recall/F1 where
appropriate. No small-component filtering or automatic clinical
tear detection. Graz TL/FL references do not provide exhaustive tears.

partial_pseudo.pseudo_loss adds detached teacher supervision to the
existing marginal partial-label loss. It only accepts a nonbackground
teacher winner at a zero-labelled voxel if that class is nonexhaustive,
the per-class threshold and margin pass, and the winner is unambiguous.
Exact positives and exhaustively labelled negatives cannot be replaced.
Teacher confidence is not calibration. Use aligned intensity-only
views or separately verified spatial transforms, approved development
patients and explicit policies; this is a differentiable training
primitive, not an integrated EMA trainer or a new semi-supervised
study result. Tests exercise actual gradients and physical geometry.

No real thin-structure training, clinical annotation or downstream
solver computation occurs. Keep all data local.
