# AI-108–109: uncensored site audit and physical geometry proxy losses

The existing evaluate-sites command now includes poor but valid
predictions in site/scanner means and weights patient groups equally.
Missing/invalid evidence prevents a full-stratum mean; case gate
failures and per-class positive group coverage are reported separately.
No failed case is silently dropped. Unseen site/scanner comparisons
are descriptive external-domain evaluation, not trained domain adaptation.

geometry_loss.geometry_partial_loss provides a differentiable
development-time extension to partial_label loss. For exhaustive
foreground sample-class pairs only, it compares soft expected physical
voxel volume and internal adjacent-face total variation against the
binary target. Use explicitly declared per-sample xyz spacing and
nonnegative volume/interface weights. Normalization uses a positive
one-voxel/one-face floor; uncertain classes have no direct geometry
target (softmax still couples the classes). Crop boundary faces are
not counted. This proxy cannot ensure an anatomically correct surface,
topology, tear shape, or physiological response, and is not an
actual differentiable mesh or CFD/FSI optimization. Integrating and
qualifying the objective in a trained specialist requires a separate
prespecified experiment on suitable labels.

Existing geometry/mesh/FSI read-only audits remain unchanged.
Actual AI-110 patient validation requires approved full annotation,
trained weights, reviewed geometry and existing native receipts;
no patient result is manufactured. All tests are synthetic.
