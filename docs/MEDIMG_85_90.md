# MEDIMG-85–90: persistent native active-cycle continuation

Stacked on MEDIMG #25 (9a2080aa). It extends the actual native active ring driver, not a surrogate. 85: explicit segment first/last phase and same-workspace partition; 86: outer Coupler checkpoint plus immutable native generation identity; 87: single-writer SHA-256 receipt chain for raw ledger/state, executable, source fixture, partition and accepted generation; 88: independent phase coverage, source-bound state and conservation acceptance before publishing; 89: safe failed-attempt retention and restart from the last published segment; 90: assemble complete raw evidence without rerunning accepted segments.

The existing driver remains callable as before. New optional segmented invocation is managed by `scripts/active_cycle_resume.py`. On Linux, with the pinned native executable and MPI runtime:

```
python scripts/active_cycle_resume.py run FIXTURE WORKSPACE EXE --ranks 1 --end-phase 128
python scripts/active_cycle_resume.py status FIXTURE WORKSPACE
python scripts/active_cycle_resume.py run FIXTURE WORKSPACE EXE --ranks 1 --end-phase 256
python scripts/active_cycle_resume.py run FIXTURE WORKSPACE EXE --ranks 1 --end-phase 384
python scripts/active_cycle_resume.py assemble FIXTURE WORKSPACE OUTPUT
python scripts/active_cycle_audit.py FIXTURE OUTPUT
```

Each native process restores all three accepted models from the previous outer checkpoint and the exact same partition and native generation. Segment output is first written to a unique pending directory; the journal publishes only a fully validated, hashed segment by atomic rename. Existing receipt prefix is read-only. Interrupted/failed attempts and native scratch generations remain for inspection; no automatic deletion, cross-partition restore, background worker or power-loss guarantees. If the first partition generation is incomplete, use a new workspace after preserving the failed one. The reviewed case horizon and parameter set are immutable; no hidden horizon extension. The executable byte hash and rank count must remain unchanged. Full audit still distinguishes complete-cycle execution from periodic convergence.

The child CI exercises three separate process launches over the same three-cycle experiment; it does not run an extra uninterrupted full case in that child workflow. Parent #25 has its own pending qualification. New unit tests exercise committed prefix validation, tampering and incomplete phase rejection. Actual cross-process native continuation and complete active cycle acceptance require CI receipts before merge. No clinical claim.

Across segment boundaries, independently verify each domain inventory continuity and cumulative global drift against the original initial inventory. The Linux advisory lock is inherited by the MPI launcher; on shared clusters the scheduler must still ensure a previous killed/orphaned job has stopped before resubmission. Pure receipt validation and unit tests import on Windows; native journal execution explicitly requires POSIX. The wrapper never claims distributed scheduler fencing or automatic scratch cleanup.

## Failed-run correction
Run 49128319281 compiled the native segmented driver and passed seven focused Python checks, then failed before native launch: micromamba activation selected a different Python without NumPy. Capture the installed setup-python interpreter before activation and invoke it explicitly for the journal commands, while retaining the locked PETSc/MPI environment for spawned native processes. A runtime import check verifies this separation. Apply the parent #25's corrected tighter coupling solve options without changing acceptance floors. Child validation is pending.

## Adaptive periodic continuation, based on rejected-pilot evidence
The rejected three-beat pilot had phase metrics 42.31 and 8.02, not periodic. The new segmented CI reviews an immutable maximum of eight 0.8 s cycles before starting, same physical fixture and state tolerances. `run ... --next-cycle` determines the next complete phase boundary inside the writer lock, and stops without launching a native process if the already committed prefix has two consecutive phase-matched passes or the budget is exhausted. `assess FIXTURE WORKSPACE` reads hash-verified evidence only, never executes a solver. Partial beats cannot qualify. `assemble` publishes only a converged complete prefix or the exhausted budget; it records accepted versus reviewed maximum cycles, source identity, and evidence hashes. The independent full-cycle audit reconstructs the stopping decision from the assembled raw state again. Nonconvergence at the budget is still reported as such; optional `--require-periodic` fails it. This does not guarantee eight beats suffice. No parameter or phase tolerance adjustment was made to obtain convergence. No already accepted cycle is rerun by the next-cycle command.
