---
status: accepted
---

# Re-apply resubmission changes as fresh patches, never cherry-pick or merge

The improvements made on `tii-resubmission` reach `release/next` only as new patches. Each patch carries one reviewed behaviour, and its review cites the upstream commit, file and hunk it was taken from. `release/next` descends from `main` alone. `tii-resubmission` is never merged into it, and the paper branch stays frozen as the source of the paper's results.

We rejected cherry-picking because about a third of the resubmission commits mix runtime code with paper-only files. Several merge commits also carry runtime changes of their own. Cherry-picks would either drag paper code into the toolbox or need hand-editing anyway. Then history would claim a provenance that the diff no longer has.

## Consequences

`git blame` on `release/next` does not lead back to the resubmission commits. Provenance lives in commit messages and review notes.
