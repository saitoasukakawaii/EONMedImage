# AI-111, 113–114: epoch-resumable partial-label training v2

The previous partial_training module and its receipts are unchanged.
This new version integrates physical volume/internal face proxy losses
and a partial-label-aware EMA teacher into actual patch optimization.
It is research development only.

    python -m eonmedimage.ai_pipeline.partial_resume init development.json declaration.json policy-v2.json run --device cuda:0
    python -m eonmedimage.ai_pipeline.partial_resume run run CONTRACT_SHA --max-epochs 2
    python -m eonmedimage.ai_pipeline.partial_resume status run CONTRACT_SHA

Use the existing development-only manifest and partial annotation
declaration from AI_PARTIAL_TRAINING.md. The policy has four keys:

* base: the complete previous partial-training policy.
* geometry: volume_weight, interface_weight, nonnegative.
* augmentation: noise_std, scale_jitter (0 <= value < 1), shift_std,
  in normalized intensity units; all nonnegative, zero disables each.
* ema: null or decay, warmup_epochs, classes (explicit eligible
  foreground IDs), thresholds (six class thresholds > 0.5),
  min_margin, consistency_weight, min_positive_groups.

EMA classes must have actual observed positive training groups.
The teacher sees the clean patch; the student sees only aligned
intensity perturbations. Unsupported teacher winners abstain;
no runner-up promotion. Pseudo-supervision starts after warmup.
Geometry terms apply only to exhaustive foreground classes. Validation
always uses the same fixed patches and marginal CE without auxiliary
terms. The best student, not teacher, is exported. This choice supports
matched development comparisons, not a held-out accuracy claim.

Init freezes policy, dataset and declaration hashes, code and runtime
identity. Save CONTRACT_SHA outside the workspace. Each complete epoch
publishes a new checkpoint (student, teacher, optimizer) and chained
receipt; interrupted epochs may need to be computed again, but complete
epochs are not repeated. A stale lock requires the operator to verify
no live process before removing it. No automatic retry or job submission.
Use the same pinned runtime, thread count, device and code to continue.
Deterministic PyTorch algorithms and epoch seeds are used; configure
CUBLAS_WORKSPACE_CONFIG for CUDA if required. Cross-machine bitwise
reproducibility is not guaranteed.

Final export is in run/final, with ordinary merged LoRA model and
encoder state dictionaries and a version-2 receipt. Status reconstructs
the best epoch's export and compares its tensors on CPU; it does not
run training or inference. Existing v1 evaluation runners must not
silently adopt v2 receipts without an explicit compatibility path.
Checkpoints and all data remain local. This implementation has no
AMP, DDP or mid-epoch resume; memory estimates are not guarantees.
CI exercises actual small CPU training, split/uninterrupted replay
including EMA and LoRA, corrupted checkpoint and lock rejection.
No full CTA GPU or real thin-structure accuracy claim.
