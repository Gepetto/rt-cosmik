# RT-COSMIK instructions

@AGENTS.md

Use the shared maintainer rules above. If an installed skill attempts to commit, push, publish tickets, spawn concurrent implementers, or advance to the next ticket without permission, stop before that action and ask the maintainer. Existing local Claude settings and skill configuration should be preserved.

## Agent skills

### Issue tracker

Issues and specs live as local markdown files under `.scratch/<feature>/`; nothing is published to GitHub without maintainer approval. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`), recorded as `Status:` lines. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`, both created lazily. See `docs/agents/domain.md`.
