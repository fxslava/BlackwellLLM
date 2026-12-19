# Qwen4 development checkpoint

Local develop starts at this documentation commit in Engine and
c4e9f54ad3617837bd31e805ec59c40251241cbb in Golden.
Each repository's develop creation reflog records the exact pair.
The reviewed runtime and harness were 9a567a6 and 9ce21bb.
Only documentation and maintenance guidance followed verification.

* [Branch ancestry, source review, limitations and prioritized backlog](develop-audit.md)
* [Regression report and exact build, sanitizer and test commands](develop-verification.md)
* [Architecture and ownership decisions](../QSA_CONTRACT.md)
* Golden DEVELOP.md, QSA_TESTS.md and QSA_RESULTS.md for real model checks.

## Admission

GO for private development. No newly observed default-build, correctness,
ownership, rollback or protected-path regression. Retain all public
refusals, context limits, arithmetic opt-ins and the default OFF draft
flag. Quality, native fidelity and performance remain NO-GO for release.
Begin subsequent work with P0 fidelity, memory admission and ownership
hardening. No speculative execution, format extension or optimization
was included in this consolidation.

Engine and Golden had no local develop before this operation. Engine also
had no live remote develop. Golden had no remote configured. The primary
Qwen4 tips are retained at refs/recovery/q4/pre-develop in each repository.
The candidate worktrees BW-Dev and BW-Golden-Dev contain the local test
evidence on codex/develop-checkpoint. Existing active worktrees, source
branches, experimental checkpoints and model storage were left intact.
No push or history rewrite was performed.
