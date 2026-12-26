# Git Flow 开发流程

分支模型、提交规范与 PR 规则以 `gitflow.toml` 为准，由 `scripts/lint_git.py` 执行（`--help` 列出全部子命令）。

## 合并流程

| 分支 | 从哪来 | 合并到 | 用途 |
| --- | --- | --- | --- |
| `main` | — | — | 生产分支，只接收 `release/*`、`hotfix/*` 的合并并打 tag |
| `develop` | `main`（初始化） | — | 集成分支，只接收 `feature/*`、`release/*`、`hotfix/*` 的合并 |
| `feature/*` | `develop` | `develop` | 新功能 |
| `release/*` | `develop` | `main`（打 tag）然后回合并到 `develop` | 发布准备 |
| `hotfix/*` | `main` | `main`（打 tag）然后回合并到 `develop` | 生产紧急修复 |
| `support/*` | `main` | 不合并 | 旧大版本维护 |

- 合并一律使用 `--no-ff`。
- `main`、`develop` 是受保护分支，只通过 PR 推进；保护规则见 `.github/rulesets/`，新仓库用 `python3 scripts/setup_repo.py` 应用到 GitHub。
- PR 合入 `develop` 后，`close-linked-issues` 工作流关闭描述里用关闭关键字（如 `Closes #12`）引用的 issue。

## AI 检查

行为见 `.github/workflows/ai-review.yml`；仓库需配置 secret `ANTHROPIC_API_KEY`。

## 初始化新仓库

```sh
git config core.hooksPath .githooks
python3 scripts/setup_repo.py
```

`setup_repo.py` 依次启用 hooks、创建 `triage-labels.md` 中的标签、应用 `.github/rulesets/*.json`。

## 修改规则

改 `gitflow.toml` 即可，linter、hooks 与 CI 都读取同一份文件。

## 实验与 Release

实验启动必须使用 `release/x.y.z` 分支；实验完成、结果验收后才合并 `main`、打 tag 并发布 GitHub Release。样本、结果数据和 baseline 对比要求见 `docs/agents/release-experiments.md`。
