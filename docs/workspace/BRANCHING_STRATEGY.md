# Paired branch governance

| Branch | Responsibility |
|---|---|
| main | Stable public history, reserved for approved releases |
| develop | Canonical accepted development integration |
| feature/task | Production-facing functionality |
| experiment/task | Research, alternate implementations and hypotheses |
| fix/task | Corrections with focused regressions |
| integration/milestone | Reviewed dependency-ordered combinations |
| release/version | Preparation after a separate release decision |
| archive/milestone/task | Rejected, unfinished and historical checkpoints |

Historical master, research, codex, claude and WIP names remain valid. The existing remote default is a research branch. No main branch or release was created. Do not infer the integration target from remote HEAD.

Create both work branches together through the [slot manager](CODEX_SESSION_SLOTS.md). A slot token disambiguates concurrent tasks. Record both immutable HEADs, including unchanged sides. Checkpoint before transfer of ownership. The coordinator reviews each branch, checks ancestry with git merge-base and compares patch equivalence with git cherry. Prefer a fast-forward when already integrated, or use a reviewed merge for an independent change. Avoid replaying an entire research line for one accepted patch. Resolve overlapping edits with their owners and retest the combined tree.

The integration owner verifies the live Engine develop head before updating, tests the paired candidate, then publishes the Engine integration ref and verifies its remote object ID. Advance develop by fast-forward only after verification. A rejected update stops at the verified integration branch pending review. Golden develop and its experiment branches remain local under the owner's Wave 5.5 decision. Its durable publication record is a full verified bundle alongside the pair manifest. Do not use the historical Golden ref on the Engine server as an upstream.

Keep experimental kernels selectable until admitted. Automatic arithmetic changes require independent held-out evidence and measured crossovers. Preserving an experiment is separate from activating it.
