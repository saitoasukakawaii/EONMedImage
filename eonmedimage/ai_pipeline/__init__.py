"""Opt-in research AI workflow; no implicit model selection or clinical claims."""
from .contracts import ModelSpec, Registry, fingerprint, inventory_digest, resolve_device
from .quality import audit, compare, consensus, edit_labels, review, require_review
from .evidence import write_evidence, check_evidence
