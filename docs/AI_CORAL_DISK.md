# AI-125,128: CORAL adaptation and disk-backed window inference

domain_coral trains a source-supervised, target-image-only domain
adaptation baseline from a verified complete partial_hpc export.
The exact source model, source development cache, and source and
target groups are checked. The target manifest has no label fields:

    {"schema":"eonmedimage.ai.target-images.v1","cases":[{"id":"T1","group":"TG1","image":"target.npz","image_sha256":"..."}]}

The target pool is development data; do not include final test
patients. Target patches are sampled uniformly without labels. The
source segmentation loss is combined with feature covariance and
mean alignment on bounded spatial samples. Spatial feature samples
are correlated; this is a regularizer, not an independent statistical
estimate. Source validation marginal CE selects the checkpoint.
A target-domain test on independent reference data is still required.

    python -m eonmedimage.ai_pipeline.domain_coral spec.json output

Spec keys: schema=eonmedimage.ai.coral-adaptation.v1, source_run,
source_contract_sha256, source_final_receipt_sha256, target_manifest,
source_domain, target_domain, device, epochs, patches_per_case,
learning_rate, covariance_weight, mean_weight, max_feature_voxels, seed.
No automatic domain selection, target labels, checkpoint overwrite,
epoch resume, DDP adaptation or clinical claim. Full source/target
image identity preflight is local; initial decode still requires
case-sized memory. This small adaptation runner emits a distinct
receipt, not a validated target model.

slab_inference.infer uses explicit bounded batch windows, CPU FP32
disk-backed logit accumulation and slab-wise argmax. Each voxel is
covered by the fixed window lattice; uniform averaging has the same
argmax as logit summation. No full in-memory class-by-volume logits
are needed. Symmetric normalized-zero padding is used for axes
smaller than the patch. The overlap policy is uniform, not Gaussian.
Choose scratch, max_disk_bytes, max_host_bytes, max_windows,
batch_windows, slab_depth, precision and device explicitly. The
working-array estimate does not bound OS page cache, model memory
or GPU backend allocations. Temporary local scratch is removed on
normal completion; inspect interrupted workspaces before reuse.

CI exercises actual small CPU adaptation and independent dense
accumulation checks. Real multicenter benefit, target-server peak
memory/throughput and CUDA speedups have not been measured. No data,
weights or reports are uploaded.
