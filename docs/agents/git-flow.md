# Git Flow 开发流程

分支模型、提交规范与 PR 规则以 `gitflow.toml` 为准，由 `.githooks/lib/lint_git.py` 执行（`make help` 列出任务）。

## 合并流程

| 分支 | 从哪来 | 合并到 | 合并方式 | 生命周期 |
| --- | --- | --- | --- | --- |
| `main` | — | — | — | 受保护，只接收 `release/*`、`hotfix/*` 的合并以及同步回 `develop` |
| `develop` | `main`（初始化） | — | — | 受保护，只接收 `feature/*` 和 `main` 的合并 |
| `feature/*` | `develop` | `develop` | squash | 短期分支，合并后跟随 issue 关闭自动删除 |
| `release/*` | `develop` | `main`（在 `main` 上打 tag） | squash | 短期分支，合并后跟随发布 issue 关闭自动删除 |
| `hotfix/*` | `main` | `main`（在 `main` 上打 tag） | squash | 短期分支，合并后跟随修复 issue 关闭自动删除 |
| `support/*` | `main` | 不合并 | — | 旧大版本维护分支，不自动删除 |

## 短期分支只能跟随 issue 删除（禁止手动删除）

`feature/*`、`release/*`、`hotfix/*` 只能由 `issue-branch-lifecycle.yml` 在所有关联 issue 关闭且无 open PR 后删除：不要合并 PR 时加 `--delete-branch`、不要 `git push --delete`、不要在网页/API 删除。本地 `pre-push` 拒绝手动删除，`delete_branch_on_merge` 由自举保持为 `false`；网页/API 误删且关联 issue 仍 OPEN 时看门狗会恢复分支。Issue 只关闭不物理删除。判定与恢复细节见 `.github/branch_lifecycle.py` 与测试。

## 典型工作流

### Feature

1. 建 issue（如 `#42`）。
2. 从 `develop` 拉分支：`git switch -c feature/login origin/develop`（或 `feature/issue-42-login`）。
3. 开 PR：`feature/login` → `develop`，描述含 `Closes #42`。
4. CI 与 AI 审查通过后 **Squash and merge**（不加 `--delete-branch`）。
5. 工作流自动关闭 `#42` 并删除远端 `feature/login` 分支；本地分支可自行 `git branch -D` 清理。

### Release（`develop` → `main`）

1. 建发布 issue（如 `#3`），从 `develop` 拉 `release/<x.y.z>` 并推送。
2. 开 PR：`release/<x.y.z>` → `main`，描述含 `Closes #3`（关联发布 issue）。
3. CI 与 AI 审查通过、所有评审线程 resolved 后 **Squash and merge**。
   - 合入默认分支 `main` 时 GitHub 会自动关闭 `#3`，`issue-branch-lifecycle` 随即自动删除远端 `release/<x.y.z>` 分支。
4. 在 `main` 的合并提交上打 tag：
   `git fetch origin main && git tag v<x.y.z> origin/main && git push origin v<x.y.z>`。
5. 回同步 `main` → `develop`：开 `main` → `develop` 同步 PR，描述用 `Refs https://github.com/<owner>/<repo>/issues/<N>`，**必须用 merge commit 合并**（`gitflow.toml` 的 `sync_prs` 跳过分支命名与 commit range 检查，仍要求 issue 链接，但不会触发关闭 issue 或分支清理）。

### Hotfix（`main` → `main`）

与 Release 相同：`hotfix/<x.y.z>` 从 `main` 拉出 → PR 到 `main`（`Closes #N`）→ squash merge → 在 `main` 打 tag → 开 `main` → `develop` 同步 PR（merge commit 合并）。`hotfix/<x.y.z>` 在 `#N` 关闭后自动删除。

## AI 检查

需要 Actions secret `ANTHROPIC_API_KEY`；工作流使用默认分支上的脚本与 `REVIEW.md`，只处理本仓库、非草稿、由用户触发的开放 PR，不检出或运行 PR 代码。每轮先 PR-Agent 快审（并更新 PR 描述），无阻塞再由 Claude Code 深审；两者共用一条持续更新的摘要评论。

- 第 1、2 轮审完整 PR；第 3 轮起只审增量（强推后历史不连续时回退完整 PR）。
- 第 3 轮或之后仍有阻塞问题时暂停（`review:rethink`）；暂停期间推送不触发审查，需作者或有写权限的维护者评论 `/review restart` 开新周期。
- 有写权限的维护者可评论 `/review dismiss F001: <原因>` 驳回误报（单行原因最长 500 字符，写入摘要）；不带原因的 `/review dismiss F001` 仍兼容。
- 两次审查都明确通过且无遗留阻塞时当前 head 才获得 `pr-agent:clean`。不要编辑或删除机器人摘要评论，其中保存轮次与发现状态。
- 轮次、发现合并与校验规则见 `REVIEW.md`、`.github/ai_review.py` 与测试。

## Review autofix

会话中执行 `gh pr create` 后，`.claude/settings.json` 的 hooks 会专门监听该 PR：状态存于 worktree 的 git 目录，Claude Code 重启后自动恢复；后台阻塞等待当前 head 的 AI 审查结果，有结果后通过 `asyncRewake` 返回给会话（含 `open`/`regressed` 发现与未解决 review 线程），`git push`、`gh pr ready`、`/review restart` 等会重新启动监听，PR 关闭/合并自动停止。

返回结果的 hook 消息与 `Stop` hook 提醒直接附带规则（不使用 skill）：先对照代码、测试和 issue 验证每项；真问题修复、补测试、`make check`、推送；误报用 `FINDING=F001 REASON='...' make review-dismiss`（记录原因）驳回；review 线程用 `THREAD=<id> REPLY='...' make review-resolve` 回复并 resolve（必须带回复）；`paused` 时推送后 `make review-restart`。未处理完就停止时 `Stop` hook 阻塞一次提醒，再次停止不重复。手动任务见 `make help`（`review-wait`、`review-threads`、`review-watch`、`review-unwatch` 等）。

## 初始化新仓库

首次 `SessionStart` 自动运行 `make bootstrap-auto`（`.github/bootstrap_repo.py --auto`，幂等）：启用本地 hooks、创建 `develop`、关闭 `delete_branch_on_merge`、补齐标签/rulesets/`ANTHROPIC_API_KEY` secret/Claude 插件。也可手动 `make bootstrap` 或 `make bootstrap-dry-run`。凭证与套餐要求见 `README.md`。

## 修改规则

改 `gitflow.toml` 即可，linter、hooks 与 CI 都读取同一份文件。ruleset 改动编辑 `.github/rulesets/*.json` 后重跑 `make bootstrap`。
