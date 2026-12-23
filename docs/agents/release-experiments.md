# 实验发布流程

本项目的实验使用 Git Flow 的 `release/*` 分支管理，并将实验结果作为 GitHub Release 发布。实验不是直接提交到 `main`，也不是以未验收的实验分支作为最终结果。

## 1. 启动实验

1. 创建或关联实验 Issue，明确实验假设、数据集、模型配置、训练参数、baseline 和验收指标。
2. 从最新 `develop` 创建版本化分支，例如 `release/0.2.0`；一个实验对应一个 release 分支。
3. 实验代码、配置、结果处理脚本和文档均在该分支完成。实验启动前不得直接在 `main` 上运行或提交实验变更。

```bash
git switch develop
git pull --ff-only
git switch -c release/0.2.0
```

## 2. 实验完成与结果验收

实验完成后，必须保留并核对：

- 固定版本的配置、代码提交、模型权重或 checkpoint 来源，以及数据划分说明。
- 结果数据（指标表、统计结果和必要的原始输出）及生成这些结果的命令。
- 有代表性的 samples 或图片样本，标明模型、条件、随机种子和数据来源；医学影像只使用有权发布的数据，不包含可识别患者的信息。
- 与 baseline 在相同数据划分、评价协议和统计口径下的对比，包括指标、单位、方向和必要的运行成本。

结果文件过大时，将可公开的文件作为 GitHub Release 附件发布，仓库保留可复现的脚本、摘要和链接，不把大型权重或生成数据直接提交到 Git。

## 3. 合并、打 tag 和发布

1. 从 `release/x.y.z` 向 `main` 创建 PR，PR 描述链接实验 Issue，并填写结果摘要、验收证据和样本说明。
2. CI、Git Flow 校验和人工验收通过后，以 `--no-ff` 合并到 `main`，再在合并提交上创建带注释的 `vX.Y.Z` tag。
3. 将 release 分支回合并到 `develop`，保证发布修正同步回集成分支。
4. 基于该 tag 创建 GitHub Release，并上传或链接结果文件。Release 必须包含：
   - 实验目的、配置、checkpoint/权重来源和复现命令；
   - 结果指标表及完整的 baseline 对比；
   - 可直接查看的 samples 或图片样本（图注注明对应模型和条件）；
   - 数据使用限制、评价限制、已知问题和与上一版本的差异。

```bash
git switch main
git merge --no-ff release/0.2.0
git tag -a v0.2.0 -m "Release v0.2.0: experiment results"
git push origin main --follow-tags
gh release create v0.2.0 --title "v0.2.0" --notes-file RELEASE_NOTES.md
```

`RELEASE_NOTES.md` 仅作为本地发布说明文件，发布前必须检查其中没有密钥、患者身份信息或未经授权的数据。合并和发布前必须获得用户确认；不得伪造、挑选性隐藏或用不匹配的 baseline 结果填充 Release。
