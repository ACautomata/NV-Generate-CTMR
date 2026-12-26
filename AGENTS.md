# Repository Guidelines

## Agent skills

`skills/` holds the operation playbooks for AI coding agents — one Markdown file per workflow
(inference, fine-tuning, mask generation, model download, ...). Read the relevant skill and follow it
end to end; the `README.md` and `docs/` reference the same workflows.

### Issue tracker

GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

See `docs/agents/triage-labels.md`.

### Domain docs

`GLOSSARY.md`, ADRs in `docs/adr/`. See `docs/agents/domain.md`.

## Development workflow

Git Flow + Conventional Commits (`gitflow.toml`); process in `docs/agents/git-flow.md`.

Short-lived branches (`feature/*`, `release/*`, `hotfix/*`) are deleted **only** by GitHub Actions when their linked issues close. Never merge PRs with `--delete-branch`, and never delete them via `git push --delete` or the API. Merge feature/release/hotfix PRs with squash; merge `main` → `develop` sync PRs with a merge commit.

Every task runs through the root `Makefile` (`make help`); run `make check` before pushing.

### Experiment releases

Experiments must start on a `release/x.y.z` branch. After results are collected and validated, merge to `main`, tag the merge commit, and publish a GitHub Release with samples/images and baseline comparisons. See `docs/agents/release-experiments.md`.
