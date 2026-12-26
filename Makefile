# Ordo task runner. Every task runs through `make`; each target only invokes code in
# `.github/` and `.githooks/lib/` or the project's linters. Hooks, CI workflows and docs call these targets.

PYTHON ?= python3
LINT_GIT = $(PYTHON) .githooks/lib/lint_git.py
LINT_PYTHON = $(PYTHON) .githooks/lib/lint_python.py
LINT_ARCHITECTURE = $(PYTHON) .githooks/lib/lint_architecture.py
BOOTSTRAP = $(PYTHON) .github/bootstrap_repo.py
LIFECYCLE = $(PYTHON) .github/branch_lifecycle.py
REVIEW = $(PYTHON) .github/ai_review.py
AUTOFIX = $(PYTHON) .github/review_autofix.py
RUFF ?= ruff
MARKDOWNLINT_VERSION ?= 0.38.0
TIMEOUT ?= 3600

.PHONY: help hooks setup lint lint-git lint-python lint-python-staged lint-architecture \
	lint-ruff lint-format-check format markdownlint notebook-check notebook-execute test check \
	hook-pre-commit hook-commit-msg hook-pre-push lint-pull-request \
	bootstrap bootstrap-dry-run bootstrap-auto \
	lifecycle-pr lifecycle-issue lifecycle-deleted-ref lifecycle-sweep \
	review-prepare review-gate review-publish \
	review-autofix-tool review-autofix-session review-autofix-watch review-autofix-stop \
	review-watch review-unwatch review-wait review-threads \
	review-resolve review-dismiss review-restart

help:
	@echo "help                   - list available tasks"
	@echo "hooks                  - enable local git hooks (core.hooksPath = .githooks)"
	@echo "lint                   - run git-flow lint, Python rules lint, architecture lint, ruff and markdownlint"
	@echo "setup                  - install the package with dev/notebook tools (pip install -e '.[dev]')"
	@echo "lint-git               - check current branch, base and commit messages"
	@echo "lint-python            - check all repo Python files for OOP/composition rules"
	@echo "lint-python-staged     - check staged Python files only"
	@echo "lint-architecture      - check adapter dependency direction with AST rules (AD001)"
	@echo "lint-ruff              - run the ruff linter"
	@echo "lint-format-check      - check Python formatting with ruff format --check"
	@echo "format                 - format Python with ruff and apply lint fixes"
	@echo "markdownlint           - lint Markdown files with markdownlint-cli (requires npx)"
	@echo "notebook-check         - statically check notebook JSON, code cells, imports and Workspace paths"
	@echo "notebook-execute       - execute one notebook with nbclient (env: NOTEBOOK, optional: TIMEOUT)"
	@echo "lint-pull-request      - check PR branch, target, issue link and commits (env: HEAD_BRANCH, BASE_BRANCH, PR_BODY)"
	@echo "test                   - run the unit test suite"
	@echo "check                  - lint + test + notebook-check"
	@echo "hook-pre-commit        - run branch and staged Python checks for the pre-commit hook"
	@echo "hook-commit-msg        - check one commit message file (env: MSG)"
	@echo "hook-pre-push          - check pushed refs from stdin for the pre-push hook"
	@echo "bootstrap              - reconcile GitHub settings, labels, rulesets, secrets and local hooks"
	@echo "bootstrap-dry-run      - preview bootstrap actions"
	@echo "bootstrap-auto         - non-interactive bootstrap (SessionStart)"
	@echo "lifecycle-pr           - close issues and clean branches for merged PR (env: PR)"
	@echo "lifecycle-issue        - clean branches bound to closed issue (env: ISSUE)"
	@echo "lifecycle-deleted-ref  - restore a manually deleted short-lived branch if needed (env: REF)"
	@echo "lifecycle-sweep        - recover branches, close leftover issues and clean up"
	@echo "review-prepare         - AI review: select scope and handle maintainer commands"
	@echo "review-gate            - AI review: validate the quick review verdict"
	@echo "review-publish         - AI review: publish the single review summary"
	@echo "review-autofix-tool    - review autofix: PostToolUse hook (activate watch and listen)"
	@echo "review-autofix-session - review autofix: SessionStart hook (report active watch)"
	@echo "review-autofix-watch   - review autofix: SessionStart hook (resume listening after restart)"
	@echo "review-autofix-stop    - review autofix: Stop hook (remind about unhandled review items)"
	@echo "review-watch           - review autofix: start watching the current branch PR"
	@echo "review-unwatch         - review autofix: stop watching the current branch PR"
	@echo "review-wait            - review autofix: wait for the AI review result and print it"
	@echo "review-threads         - review autofix: list unresolved review threads"
	@echo "review-resolve         - review autofix: reply and resolve a review thread (env: THREAD, REPLY)"
	@echo "review-dismiss         - review autofix: dismiss an Ordo finding with a reason (env: FINDING, REASON)"
	@echo "review-restart         - review autofix: restart a paused AI review cycle"

hooks:
	$(BOOTSTRAP) --hooks-only

lint: lint-git lint-python lint-architecture lint-ruff lint-format-check markdownlint

lint-git:
	$(LINT_GIT) check

lint-python:
	$(LINT_PYTHON)

lint-python-staged:
	$(LINT_PYTHON) --staged

lint-architecture:
	$(LINT_ARCHITECTURE)

lint-ruff:
	$(RUFF) check .

lint-format-check:
	$(RUFF) format --check .

format:
	$(RUFF) format .
	$(RUFF) check --fix .

markdownlint:
	@command -v npx >/dev/null 2>&1 || { echo "markdownlint: npx not found; install Node.js with npx to lint Markdown" >&2; exit 1; }
	npx --yes markdownlint-cli@$(MARKDOWNLINT_VERSION) --config .markdownlint.yaml --ignore node_modules '**/*.md'

setup:
	$(PYTHON) -m pip install -e ".[dev]"

notebook-check:
	PYTHONPATH=src $(PYTHON) -m notebooks.check

notebook-execute:
	@test -n "$(NOTEBOOK)" || { echo "usage: make notebook-execute NOTEBOOK=notebooks/<name>.ipynb" >&2; exit 2; }
	PYTHONPATH=src $(PYTHON) -m notebooks.execute --timeout "$(TIMEOUT)" "$(NOTEBOOK)"

test:
	$(PYTHON) -m unittest discover -s tests

check: lint test notebook-check

hook-pre-commit:
	$(LINT_GIT) branch
	$(LINT_PYTHON) --staged

hook-commit-msg:
	$(LINT_GIT) message "$$MSG"

hook-pre-push:
	$(LINT_GIT) pre-push

# Inputs come from the environment so multi-line PR descriptions are not spliced into the shell.
lint-pull-request:
	$(LINT_GIT) pull-request "$$HEAD_BRANCH" "$$BASE_BRANCH" --body "$$PR_BODY"

bootstrap:
	$(BOOTSTRAP)

bootstrap-dry-run:
	$(BOOTSTRAP) --dry-run

bootstrap-auto:
	$(BOOTSTRAP) --auto

lifecycle-pr:
	$(LIFECYCLE) --pr "$$PR"

lifecycle-issue:
	$(LIFECYCLE) --issue "$$ISSUE"

lifecycle-deleted-ref:
	$(LIFECYCLE) --deleted-ref "$$REF"

lifecycle-sweep:
	$(LIFECYCLE) --sweep

review-prepare:
	$(REVIEW) prepare

review-gate:
	$(REVIEW) gate

review-publish:
	$(REVIEW) publish

review-autofix-tool:
	$(AUTOFIX) hook-tool

review-autofix-session:
	$(AUTOFIX) hook-session

review-autofix-watch:
	$(AUTOFIX) hook-watch

review-watch:
	$(AUTOFIX) watch

review-unwatch:
	$(AUTOFIX) unwatch

review-wait:
	$(AUTOFIX) wait

review-threads:
	$(AUTOFIX) threads

review-resolve:
	$(AUTOFIX) resolve "$$THREAD" "$$REPLY"

review-dismiss:
	$(AUTOFIX) dismiss "$$FINDING" "$$REASON"

review-restart:
	$(AUTOFIX) restart

review-autofix-stop:
	$(AUTOFIX) hook-stop
