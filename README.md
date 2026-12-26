<div align="center">

# ForgeLM

**大模型研发中的版本管理、实验追踪与制品复用**

A local-first platform for LLM experiment tracking, lineage, and artifact reuse.

[![Platform checks](https://github.com/CloudGao/ForgeLM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CloudGao/ForgeLM/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)

[快速开始](#安装与启动) · [架构](#系统架构) · [模型接入](#接入你的模型) · [贡献](CONTRIBUTING.md) · [安全](SECURITY.md)

</div>

---

ForgeLM 把每个模型版本与生成它的那次训练关联起来。打开一个模型，可以查到当时用的语料、训练代码和参数。反过来，从一份数据出发，也可以追踪哪些模型用过它，以及这些模型后来做过哪些评测。

## 一份语料，两版算法

假设你改了训练算法，想用同一批数据比较新旧实现。语料已经清洗、分词，旧版模型也已经评测完毕。只要新版算法能读取原来的训练数据，就可以直接从训练开始，保留旧版结果作为对照。

```mermaid
flowchart LR
    D["语料 v3"] --> T["已分词的训练数据"]
    T --> A["训练 A"]
    T --> B["训练 B"]
    C1["算法代码 v1"] --> A --> M1["模型 A"] --> E1["评测结果 A"]
    C2["算法代码 v2"] --> B --> M2["模型 B"] --> E2["评测结果 B"]
    E["评测集 v1"] --> E1
    E --> E2
```

**沿着图看来源。** 两个模型共用一份训练数据和同一版评测集，各自关联不同的代码版本。如果分数有差异，可以进一步核对两次训练记录中的学习率、训练步数等参数，确认还有哪些条件发生了变化。

**沿着图看影响。** 如果后来发现语料 v3 中混入了评测样本，沿着数据的使用记录就能找到受影响的两个模型和需要重新审视的评测结果。

**沿用已有成果。** 如果只更新了评测集，可以选用已经保存的两个模型重新评测，无需再次训练。分词文件、训练检查点和模型权重都可以作为**制品**登记。平台分别记录文件由哪次执行生成、内容哈希是什么、哪些机器上还有可用副本。

这张从数据和代码延伸到模型与评测结果的关系图，就是**实验血缘**。每次执行都记录所用的具体版本。即使语料更新到 v4、代码仓库继续演进，旧实验仍然指向当时使用的版本。

[版本与复用规则](docs/DESIGN.md#版本血缘与复用) · [制品与执行记录](docs/ARCHITECTURE.md#制品与执行记录)

> ForgeLM 在本地运行。本仓库提供平台源码，模型实现、权重、训练语料和私人实验记录由使用者独立管理。

## 能力概览

| 环节 | 平台能力 |
|---|---|
| 数据准备 | 导入、预览、转换、清洗、混合，以及数据版本与消费关系追踪 |
| 训练管理 | 冻结代码、数据与配置，通过训练实例和 DAG 调度任务 |
| 运行追踪 | TaskAttempt、日志、指标、Checkpoint、制品与来源关系 |
| 模型应用 | 通过外部运行时接入推理、评测、量化与交付流程 |
| 执行环境 | 本机、WSL 与远程 Linux Worker，SSH 引导及 Agent 隧道 |
| 扩展开发 | 通用命令适配器、插件 SDK 与可安装的 `.flsuite` 套件 |

## 系统架构

```mermaid
flowchart LR
    UI[Web 界面] --> API[FastAPI 控制面]
    API --> META[(版本、任务与血缘)]
    API <--> WORKER[本机 / WSL / Linux Worker]
    CODE[模型代码版本 / 受信任套件] --> WORKER
    DATA[冻结的数据与配置] --> WORKER
    WORKER --> OUT[日志 / 指标 / Checkpoint / 制品]
    OUT --> API
```

控制面负责版本、调度和追踪；Worker 执行实际任务；模型算法由外部代码或插件提供。详见 [技术架构](docs/ARCHITECTURE.md)。

## 适用场景

- 在本机或可信计算环境管理数据和训练流程。
- 冻结代码与数据版本，追踪每次任务的运行、日志、指标和产物。
- 使用 Windows、WSL 或远程 Linux Worker 执行任务。
- 通过通用命令协议或 `.flsuite` 套件接入自己的模型与工具。

当前按可信单用户运行，没有内置登录、角色或项目权限控制。默认只监听回环地址，**不要直接暴露管理 API 到公网**。插件环境不是安全沙箱，详见 [SECURITY.md](SECURITY.md)。

## 安装与启动

需要 Python 3.11+、Node.js 22.12+、pnpm 11.9.0 和 Git。基础控制面不需要 GPU、PyTorch 或模型权重。可选引擎需要另外安装对应依赖并满足硬件条件。

先克隆仓库：

```bash
git clone https://github.com/CloudGao/ForgeLM.git
cd ForgeLM
```

### Windows

PowerShell，在仓库根目录执行：

```powershell
.\scripts\setup.ps1 -SkipDataTools
.\scripts\start.ps1
```

浏览器打开 `http://127.0.0.1:8000`。启动脚本同时运行控制面 Supervisor 和本机 Worker。去掉 `-SkipDataTools` 会额外安装经过哈希校验的 hfd/aria2 下载工具，需要 Git Bash 及相应下载网络。

### Linux / WSL

启动控制面：

```bash
bash scripts/setup-linux.sh
pnpm install --frozen-lockfile
pnpm run build:web
bash scripts/start-control-plane-linux.sh
```

另开终端启动 Worker：

```bash
export LLM_PLATFORM_WORKER_WORKSPACE_ROOT="$PWD/.llm-platform/worker"
bash scripts/start-worker-linux.sh
```

Windows 与 Linux、Python 3.11 / 3.12 的后端测试与打包已在迁移前通过 CI；新仓库的最新状态见页首徽章。CI 不代表真实 GPU 训练或所有远程部署组合已验收，详见 [发布检查](docs/RELEASE_CHECK.md)。

配置项见 [`.env.example`](.env.example)。首次安装使用新的状态目录，不要把开发机器的 `.env`、数据库或私人工作区一起复制给其他用户。默认数据状态位于 `.llm-platform/`；数据库迁移在控制面启动时执行。

## 接入你的模型

1. 在独立 Git 仓库或本地目录维护模型与训练程序。
2. 使用平台的模型代码导入入口，从 Git、本地目录、归档或上传内容创建不可变代码版本。
3. 在 Worker 准备引擎依赖，或导入并安装受信任的 `.flsuite` 套件。
4. 通过训练实例绑定代码版本、数据和配置，提交任务，查看实际状态、日志、Checkpoint 与产物。

模型代码版本负责记录“运行了哪个程序”；Checkpoint 和模型版本记录训练状态及输出，不能相互替代。平台不提供 Git 托管和代码编辑，不会自动安装任意导入代码的依赖。详细说明见 [外部模型与代码版本](docs/developer/external-model-code.md)。

本仓库没有内置 MicroLM 模型实现或专属安装配置。旧格式兼容适配器只能调用另行安装的外部运行时；看到兼容格式名称不代表该模型已包含在平台中。

## 执行环境与可选能力

执行环境页面可管理本机/WSL Worker，以及通过 SSH 引导的远程 Linux Worker。远程预设包含基础、Data-Juicer 数据处理和 Hugging Face 推理；特定模型通过外部代码或套件接入。优先使用默认 SSH Agent 隧道，不需要公开本机管理 API。

可选 Python 依赖组：

| 安装项 | 用途 |
|---|---|
| `.[data-juicer]` | Data-Juicer 清洗运行时 |
| `.[inference-hf]` | Transformers/PyTorch 推理运行时 |
| `.[benchmark-hf]` | lm-evaluation-harness HF 评测 |
| `.[benchmark-vllm]` | lm-evaluation-harness vLLM 评测 |

这些运行时安装在实际执行任务的 Worker 上。安装成功不代表所有模型都兼容；GPU、CUDA、模型许可和运行时支持需按具体模型验证。本次发布没有验证真实 GPU 训练或所有可选依赖组合。

## 开发与测试

```bash
python -m pip install -c constraints.txt -e ".[dev]"
python -m pip check
python -m pytest
pnpm install --frozen-lockfile
pnpm run test:web
pnpm run build:web
```

`constraints.txt` 记录本次基础/开发环境验证的依赖版本，不会安装模型运行时；`pnpm-lock.yaml` 固定 Web 依赖。可选引擎测试在缺少依赖时明确跳过。测试使用独立临时数据库，不能指向生产状态目录。

Windows 开发服务器使用 `.\scripts\dev.ps1`。插件开发从 [text-tools 示例](examples/plugin-suites/text-tools/README.md) 开始。协议示例 `examples/command_engine.py` 用于验证事件与制品契约，不是训练模型。

## 文档与许可

- [产品设计](docs/DESIGN.md)、[技术架构](docs/ARCHITECTURE.md)
- [发布检查](docs/RELEASE_CHECK.md)、[贡献说明](CONTRIBUTING.md)、[安全说明](SECURITY.md)
- 平台源码采用 [Apache License 2.0](LICENSE)，见 [NOTICE](NOTICE)。
- 第三方依赖保持各自许可证，特别是 Paramiko/LGPL 与 elkjs/EPL；详见 [第三方声明](THIRD_PARTY_NOTICES.md)。平台许可不授予外部模型、数据或插件的分发权。
