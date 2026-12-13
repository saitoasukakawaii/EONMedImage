# Class-balanced bounded patch cache

The earlier fine pilot (PR #19) uses class-balanced sampling but is still
running at this implementation checkpoint. Keep its model and experiment
unchanged. This engineering change addresses the training input path,
not accuracy, and launches no additional public-data experiment.

ForegroundIndex scans contiguous labels in blocks and builds cumulative
counts. Class mode selects a present foreground class uniformly, then
a voxel uniformly in that class. Voxel mode selects a foreground voxel
uniformly. Both find the corresponding block by cumulative rank, and
only that block is scanned for offsets. Index arrays are bounded by a
configured byte limit. The block default is 1,000,000 voxels, with
a 64 MB cumulative-count array budget per case (not a whole-process RSS
bound). Temporary NumPy per-block arrays and operating system page cache
are additional costs. Class center balance does not imply equal numbers
of foreground voxels or equal losses in complete patches.

The decoded and mmap paths now share the same sampling function. The
regression compares actual sampled arrays and fixed-seed training
history with and without cache, plus a resumed run that preserves
existing checkpoint bytes. Existing model/receipt code identities
change; continue old runs with their original pinned source revision.
Do not bypass the checkpoint code check.

For standalone patch training:
    python -m eonmedimage.ai_pipeline build-volume-cache dataset.json cache --max-bytes 50000000000
Set cache_dir to the absolute cache path in the patch-training config,
and foreground_sampling="class" in its existing policy.

For a median or learned box cascade, add top-level cache_max_bytes to
the existing fine specification, for example 50000000000. The workflow
creates the local fine-cache from its derived train/validation manifest
only. The original held-out volumes are not decoded or cached during
fine training. Cache source, manifest and payload hashes are rechecked
before reuse and verify-only audit. No change to scientific thresholds.
All local caches, manifests, weights and medical arrays stay private.

Dedicated synthetic CPU CI covers rank equivalence to explicit index
sampling, rare-class balance, index budget and stale-index rejection,
cache/non-cache patch identity, actual resumed optimization, and
actual cached fine training with held-out files unavailable. It does
not benchmark server disk throughput, peak GPU memory, or CTA accuracy.


## CI scope and reuse

The existing median-fine workflow keeps its synthetic CPU regressions
for library changes. Its expensive public CTA job is automatic only
when the pilot script, pinned data importer/study or statistical locator
protocol changes relative to the PR base, or when an operator explicitly
dispatches that workflow. An implementation-only change such as this
cache refactor therefore runs the focused regression suite, not the
same public experiment again. A skipped public job is not a new model
accuracy result. If the sampling-equivalence tests fail or scientific
behavior changes, explicitly schedule a fresh prospective comparison.
