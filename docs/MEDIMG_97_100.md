# MEDIMG-97–100: source-complete offline native evidence

97 — Preserve the original mesh, ALE configuration, native 1D inputs, fixture and crosswalk with the raw assembled ledger, journal receipt, restart marker, phase states and both derived receipts. Hash every archived file; reject missing and extra files and symbolic links. This is a local **synthetic research** workflow, not an anonymization or clinical workflow.

98 — Verify the archive without executing EONSim, PETSc, MPI or any native solver. Re-run the existing complete-cycle audit and torsion audit against the exact copied source data and raw states, writing derived receipts only in a temporary directory. Compare both reconstructed receipts to the originals; a rewritten receipt plus rewritten manifest cannot substitute for raw evidence. The existing Python audit dependencies (including NumPy, meshio and the installed matching EONMesh contract) are still required.

99 — Keep negative periodic or rotation results as first-class evidence. Verification means raw replay matches the record; qualification remains a separate flag. The optional external manifest SHA-256 must come from a trusted, separately retained record. A self-contained manifest alone is not proof of authenticity. Operate on completed, quiescent synthetic runs in controlled storage; do not archive patient data to GitHub. Existing incomplete artifacts without the original mesh or reviewed manifests cannot be upgraded to source-complete archives.

100 — Regression tests exercise missing/extra files, modified mesh bytes, forged receipts with rehashed manifests, external hash mismatches, symlinks, immutable replay and preservation of negative results. Archive unit tests use audit stand-ins and are not a new native simulation or physics result. Actual native qualification remains in MEDIMG-91–96.

## Local usage after the native run and both existing audits

    python scripts/active_evidence_review.py archive active-evidence active-evidence/rank1 active-offline
    python scripts/active_evidence_review.py verify active-offline --expected-manifest-sha256 <trusted-sha256>
    python scripts/active_evidence_review.py verify active-offline --require-stable

The archive destination must not exist and must be outside the source and results directories. Preserve the archive and returned manifest hash in separate controlled storage. Do not rerun an accepted native simulation merely to test this offline tool. Existing native workflows are unchanged; this is an opt-in postprocessing tool until the next scheduled synthetic experiment records the source-complete archive.
