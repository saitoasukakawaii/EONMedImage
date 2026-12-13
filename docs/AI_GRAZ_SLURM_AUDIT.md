# Formal Graz study: Slurm accounting and artifact reconciliation

Use after the existing frozen stage plan has been created and jobs have
been submitted by the operator. This tool is read-only with respect to
the scheduler and study. It never submits, cancels, resubmits or removes
locks, and it never launches training or inference.

Save the actual numeric allocation IDs returned by the scheduler in a
local JSON file, for example (illustrative IDs only):

    {"data":"101","baseline":"102","topology":"103","evaluate":"104"}

A partially submitted prefix is allowed. Missing IDs do not prove that
a job was not submitted. IDs are operator assertions, not independently
authenticated proof of ownership, dependencies or successful submission.
Single-cluster ordinary jobs only; arrays, heterogeneous and federated
IDs are not supported. Create a new receipt for a new attempt or an
extended prefix; do not edit old receipts.

    python -m eonmedimage.ai_pipeline.graz_slurm register /data/graz-jobs/plan.json "$PLAN_SHA" jobs.json /data/jobs-receipt.json

Save the printed receipt_sha256 separately. Capture an accounting snapshot
locally, specifying the appropriate time window and cluster if required
by site policy:

    sacct -n -P -j 101,102,103,104 -o JobIDRaw,State%40,ExitCode > /data/accounting.txt
    python -m eonmedimage.ai_pipeline.graz_slurm audit /data/graz-jobs/plan.json "$PLAN_SHA" /data/jobs-receipt.json "$RECEIPT_SHA" /data/accounting.txt

The audit independently checks the plan, job receipt and study artifact
identities. A successful scheduler exit is insufficient without valid
artifacts. Evaluation requires the separate existing verify-only audit.
Job step rows are ignored, repeated allocation records are rejected,
unknown or absent accounting entries block automatic conclusions, and
active states and observed locks take precedence over successful exits.
A missing lock does not prove that no process is active. Accounting is
a snapshot, may lag, and is not authenticated or guaranteed fresh;
check live scheduler ownership, job identity, dependencies and locks
before any manual action. The audit is advisory only, not an
authorization to retry or to qualify scientific accuracy. Run when the
study is quiescent for reliable artifact checks.

Keep job receipts, paths, hashes and outputs local. Never upload
patient data or research evidence packs through the skill. No full
40-case GPU result or clinical validation is asserted by this module.
