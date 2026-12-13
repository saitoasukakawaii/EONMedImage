# Native nnU-Net runtime closure

The pinned upstream revision 3a1662f86bc873a0ade7d4dc2c28778ad71b89bf
writes checkpoint_final.safetensors, checkpoint_latest.safetensors and
checkpoint_best.safetensors. Earlier EON wrappers assumed .pth. That
would misclassify an actual successful modern training run as missing
its final checkpoint. The upstream predictor also accepts either format
and may fall back to a different extension. For reproducible research,
bind the actual checkpoint basename and SHA256 and reject ambiguous
same-stem assets. Legacy .pth remains supported when it is the exact
trusted local file. Do not rename formats.

Upstream continuation may choose the newer completed epoch between
latest and best, rather than the newest filesystem modification time.
With multiple candidates, a lone best or a modern safetensors
checkpoint, the wrapper asks the installed upstream selector which
file it would choose, in the declared runtime interpreter. The exact
selected file must match the operator-approved SHA256. Missing,
ambiguous or mismatched files stop; no cold restart. Use the same
environment for the executable and interpreter. The pinned modern
selector is required when selection is ambiguous; older unsupported
runtimes fail closed. The final model's actual basename is carried
into the full study inference config. Older local study contracts
must remain pinned to their original code or be explicitly requalified.

Full-study raw reference comparison now retains actual empty or
missing-class predictions, scores zero Dice for missing required
reference classes, and keeps the scientific gate failed. Unknown
labels, grid mismatch and runtime exceptions still fail. Production
Registry behavior is unchanged. Full evaluation requires the frozen
interpreter. Never substitute a fake prediction or use test results
to choose models.

New focused CI executes real upstream data integrity checks, planning,
preprocessing, two native 3D trainers (default and EONTopology) with
a short one-epoch/two-iteration synthetic schedule, final safetensors
publication, actual trained-model inference and original-grid reference
comparison. It is an execution compatibility smoke, not a 40-case
training result, sufficient training schedule, or clinical benchmark.
Only numeric synthetic receipts are uploaded. No repeated public
CTA experiment is requested by this dedicated workflow. The ongoing
expanded CTA run is left unchanged.

## First native smoke execution and correction

Job 151123843686 completed native dataset integrity and fingerprint extraction,
but the planner failed before training: static_estimate_VRAM_usage passes
nnUNet_n_proc_DA to torch.set_num_threads, which rejects zero. Set the
planner environment to one positive thread, then use synchronous (zero
worker) augmentation only after native preprocessing. This repairs the
observed configuration failure without changing the scientific gate.
No native trained-model inference success is claimed until the new CI passes.
