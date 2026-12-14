# AI-156–160: bounded local ensemble and reviewed native chain

local_ensemble votes on existing original reference-free evidence, not
model inference. The schema eonmedimage.ai.local-ensemble.v1 contains
models (2–16 {evidence,sha256} entries), min_vote_fraction (.5–1),
max_voxels, slab_depth, scratch, max_disk_bytes. Distinct model asset
identities and common physical source/label vocabulary are required.
Class counts use a local uint8 mmap; one decoded model is processed
at a time, with slab-wise argmax. Ties and insufficient votes abstain
to zero; the separate abstention mask and max-vote array are retained.
No claim of calibration or independence from distinct weights.
Input decoding and structural audit still need case-sized host memory.

    python -m eonmedimage.ai_pipeline.local_ensemble run spec.json ensemble
    python -m eonmedimage.ai_pipeline.local_ensemble verify spec.json ensemble RECEIPT_SHA

native_chain starts only from an explicitly reviewed original-to-
corrected evidence chain. The spec schema eonmedimage.ai.native-chain.v1
contains original, original_sha256, reviewed, reviewed_sha256, mapping,
physics (existing explicit reviewed FSI JSON), physics_sha256, solver,
solver_sha256, gates (existing three native numerical limits),
timeout_s, allow_disconnected_false_lumen. All paths are local absolute.
Create an isolated workspace:

    python -m eonmedimage.ai_pipeline.native_chain init spec.json run
    python -m eonmedimage.ai_pipeline.native_chain prepare run CONTRACT_SHA
    python -m eonmedimage.ai_pipeline.native_chain status run CONTRACT_SHA
    python -m eonmedimage.ai_pipeline.native_chain solve run CONTRACT_SHA

Preparation invokes the existing actual EONMesh pipeline; solve invokes
the existing EONSim qualification on a copy, retaining native inputs
and histories. Inspect prepared geometry before explicitly invoking
solve. Status checks review chain, native mesh, physics, solver identity
and independently reconstructs native numerical gates. Completed stages
are never repeated; failed partial directories require operator review.
No automatic patient parameters, clinical review, or solver retry.
The prior cross-repository research_freeze audit remains required for
a real research release. CI exercises actual synthetic disk voting and
staged contracts; native solver calls in the staged unit test are test
doubles. Real target cluster, CUDA, INT8 calibration, external clinical
reference and patient-specific native computations remain open.
