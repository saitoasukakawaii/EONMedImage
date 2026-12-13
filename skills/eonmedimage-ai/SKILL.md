---
name: eonmedimage-ai
description: Runs explicitly configured local research segmentation and independent evidence checks; never for autonomous diagnosis or clinical deployment.
---
# EONMedImage AI
Use only with operator-provided local input, a reviewed model configuration,
trusted pinned weights and an isolated runtime. Do not select labels,
credentials, patient-specific settings or a model on the user's behalf.
Do not upload any images, masks, hashes, logs or evidence packs.
Run:
- python -m eonmedimage.ai_pipeline inventory MODEL_DIRECTORY
- python -m eonmedimage.ai_pipeline predict INPUT SPEC_JSON EVIDENCE_DIR --device cpu
- python -m eonmedimage.ai_pipeline check EVIDENCE_DIR

The predict command writes local evidence; check recomputes the metrics.
A structural pass is not model accuracy. Review is a separate operator action;
never set --approve autonomously. See docs/AI_01_15.md.
