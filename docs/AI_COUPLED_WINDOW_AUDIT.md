# AI-168: reviewed 0D–1D–3D accepted-window conservation

Bind the existing reviewed multiscale geometry/neutral port map to
an operator-supplied native JSONL accepted-window ledger. The audit
does not run a solver or infer a coupled pressure waveform.

Spec schema eonmedimage.ai.coupled-window-audit.v1:
evidence, evidence_sha256, multiscale, multiscale_sha256, exchange,
exchange_sha256, ledger, ledger_sha256, pressure_reference,
pressure_policy="held_per_window", closed_nonoverlapping_domains=true,
ledger_convention ("native_signed" or "positive_into_domain"),
start_s, dt_s, windows, clock_atol_s, max_ledger_bytes,
min_domain_exchange_m3, gates. Paths must be local absolute paths.
Gates are the existing coupling_ledger tolerances abs_volume_m3,
abs_pressure_pa, abs_work_j, relative, storage_abs_m3, storage_relative.

Each raw ledger line contains t0,t1,domains. Domain records contain
volume_before_m3,volume_after_m3,ports. Port records contain id,
pressure_pa and either native_volume_m3/native_work_j or
inward_volume_m3/inward_work_j according to the declared convention.
Native work must use the same sign as native integrated volume.
The adapter converts sign exactly once using the reviewed port map.
All domains and ports must be present in every accepted time window,
including all three dimensions. Endpoints are not substituted for
stage-integrated volume. Held pressure is an explicit assumption,
not a rule for variable-pressure energy integration.

    python -m eonmedimage.ai_pipeline.coupled_window_audit spec.json audit.json
    python -m eonmedimage.ai_pipeline.coupled_window_audit spec.json audit.json --verify-sha256 SHA

Reuses the existing independent accepted-window audit for junction
volume, pressure continuity, held pressure work, domain storage and
global inventory. Reports signed cumulative residuals and max-window
residuals without allowing cancellation to hide a failed window.
An explicit nonzero exchange floor for each domain rejects a
trivial zero-flow result. Review/geometry/port bindings and hashes are
checked without native reruns. The operator declares the producer
and sign convention; these checks cannot authenticate the executable
or prove physiological or full mechanical energy conservation.
Synthetic tests exercise sign conversion and corrupted records.
A real native EONCardioCoupling execution remains separately required.
