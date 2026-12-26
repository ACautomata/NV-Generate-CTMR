---
status: accepted
---

# 收窄 adapter 依赖方向，并用 AST 校验

明确并收窄 `src/nvgenerate/adapter/` 的依赖边界：依赖方向只能从业务模块指向 `adapter`，`adapter` 不得反向引用任何业务模块或其他上层包。同时把原先放在 `adapter` 内的 CLI 与桥接模块迁回各自业务模块，并新增确定性 AST 校验脚本。

## 决策

- `src/nvgenerate/adapter/**` 中的 Python 文件只允许 import 标准库、第三方库或 `nvgenerate.adapter.*`；不得 import 任何非 `adapter` 的 `nvgenerate` 包（例如 `nvgenerate.mask`、`nvgenerate.image`）。
- 业务模块（`mask/`、`image/`、`controlnet/`、`training/`、`evaluation/`）可以 import `nvgenerate.adapter.*`，也可以导入其它业务模块；依赖方向只指向内层与适配器实现。
- 判定规则不硬编码现有业务模块名：除 `adapter` 以外的任何 `nvgenerate` 顶层包都视为上层，因此未来若新增 `model`、`application` 等顶层包，`adapter` 对其的引用同样会被判为违规。
- 本仓库不引入 `application/`、`cli/` 等新的顶层概念；顶层结构保持 5 个业务模块加 `adapter/`。命令行入口作为各业务模块内部的 `cli/` 子包存在，通过 `[project.scripts]` 与 `python -m` 暴露。
- 原 `adapter/labels.py`、`adapter/evaluation.py`、`adapter/training_data.py`、`adapter/user_mask.py` 中依赖业务模块的桥接类并入各自的业务包（`mask/labels.py`、`evaluation/fid.py`、`training/encoding.py`、`mask/user_mask.py`），不保留 `adapter` 转发壳。
- 新增 `.githooks/lib/lint_architecture.py`（仅标准库 `ast` + `pathlib`）实现规则 `AD001`，可通过 `--root PATH` 扫描其它仓库根目录；`make lint-architecture` 调用该脚本，并加入 `make lint`、`make check` 与 CI 的 `git-flow-lint` 工作流。`tests/test_lint_architecture.py` 用临时目录构造合规与违规样例覆盖该规则。

## 校验语义

- 扫描 `src/nvgenerate/**/*.py`（目录不存在时视为 0 个文件并返回成功）。
- 对 `src/nvgenerate/adapter/` 下每个文件解析 AST，展开 `import X`、`import X.Y`、`from X import Y`、`from X import *` 以及相对导入（按文件所在包解析为绝对模块名）。
- 目标为 `nvgenerate` 本身或 `nvgenerate.<非 adapter>` 时报告 `path:line: AD001 ...`，退出码 1；无违规时打印 `architecture lint: OK (N files)`，退出码 0。
- `from nvgenerate.adapter...`、`from nvgenerate import adapter` 以及 `nvgenerate.adapter` 内部互相引用均允许；业务模块引用 `nvgenerate.adapter.*` 不报错。

## 与既有 ADR 的关系

本 ADR 修订 [ADR-0005](0005-ordo-template-and-package-layout.md) 中“命令行入口由 `adapter` 提供”的约定：CLI 迁入各业务模块的 `cli/` 子包，但实现仍通过 `adapter` 中的配置、模型构建、运行时、输出等能力完成。ADR-0001 的内外层分离与依赖只指向内层的原则继续有效，并在此明确 `adapter` 不得反向依赖内层。ADR-0001 与 ADR-0005 原文保留。

## 后果

`adapter` 成为只依赖标准库与第三方框架的稳定外层，业务模块可以自由组合适配器实现而不产生循环依赖；代价是原 `adapter` 中的 CLI 与桥接代码需要迁入业务包并更新 `[project.scripts]`、notebook 与文档引用，且后续新增代码必须通过 `make lint-architecture`（CI 的 `make lint`）检查。
