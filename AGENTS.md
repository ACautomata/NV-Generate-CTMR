# NV-Generate-CTMR

## Agent skills

### Issue tracker

GitHub Issues on this repository. See `docs/agents/issue-tracker.md`.

### Triage labels

See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` at root, ADRs in `docs/adr/`). See `docs/agents/domain.md`.

## Development workflow

Git Flow + Conventional Commits: rules live in `gitflow.toml`, process in `docs/agents/git-flow.md`.

Run the same checks locally: `git config core.hooksPath .githooks` (once per clone), then `python3 scripts/lint_git.py check`.

### Experiment releases

Experiments must start on a `release/x.y.z` branch. After results are collected and validated, merge to `main`, tag the merge commit, and publish a GitHub Release with samples/images and baseline comparisons. See `docs/agents/release-experiments.md`.
