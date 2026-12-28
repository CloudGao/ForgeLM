<div align="center">

# ForgeLM

**本地优先的大模型研发基础设施**

Local-first infrastructure for LLM development, lineage, and resource reuse.

[![Platform checks](https://github.com/CloudGao/ForgeLM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CloudGao/ForgeLM/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)

[V2 研发流程](#v2-研发流程) · [V2 升级指南](docs/release-v2.0.0.md) · [架构](docs/ARCHITECTURE.md) · [贡献](CONTRIBUTING.md) · [安全](SECURITY.md)

</div>

## ForgeLM 2.0 重大架构升级

SQLite 管理调度，DuckLake 管理资产版本和血缘。新版需要独立数据目录和匹配的扩展，默认端口为 8100。请先阅读 [版本说明与升级指南](docs/release-v2.0.0.md) 和 [当前架构](docs/ARCHITECTURE.md)。

---

## V2 研发流程

在首页导入数据集、模型权重和代码，选择具体版本绑定到项目。通过节点或 JSON 编辑工作流，运行后从实验查看输入版本、任务和输出。跨项目复用时可绑定同一版本，解除绑定不会删除原件。

```mermaid
flowchart LR
    A[项目与工作流] --> B[V2 控制面]
    B --> C[SQLite 任务状态]
    B --> D[本机 Worker 子进程]
    D -->|提交输出| B
    B -->|发布版本与血缘| E[DuckLake]
    E -->|按绑定解析输入| B
```

[当前产品能力与限制](docs/DESIGN.md) · [架构设计目标](docs/ARCHITECTURE_V2.md)

<details>
<summary>v0.2.0 历史说明，包括旧架构、启动命令与套件接入</summary>

ForgeLM 把数据集、算法代码、计算资源和模型权重放在同一个研发流程里管理。你可以在自己的机器上部署控制面，接入已有的训练程序，把数据处理、训练和评测任务交给本机、WSL 或远程 Linux 机器执行。

每次运行，ForgeLM 都会记录任务用过的具体版本和参数，并把生成的文件与这次运行关联起来。当一个任务的输出成为下一个任务的输入，两次运行就连成了一条可追溯的**血缘**。沿着这些关系，你可以查明一个模型是怎样训练出来的，也可以判断下一轮实验从哪一步开始，避免重复计算。

## 血缘追踪

假设你用同一批语料比较两版训练算法。语料只需分词一次。两次训练读取同一份分词结果，各自产生检查点，再用同一版评测集比较两个模型。

```mermaid
flowchart TD
    D["语料 v3"] --> T["分词结果"]
    K["分词器 v2"] --> T
    T --> A["训练 A"]
    T --> B["训练 B"]
    C1["算法代码 v1"] --> A
    C2["算法代码 v2"] --> B
    A -->|检查点| M1["模型 A"]
    B -->|检查点| M2["模型 B"]
    M1 --> E1["评测结果 A"]
    Q["评测集 v1"] --> E1
    Q --> E2["评测结果 B"]
    M2 --> E2
```

**从结果追到来源。** 如果模型 B 的分数更高，可以从评测记录找到对应的模型版本，再经由检查点查到训练 B 当时使用的代码、参数和数据。对照训练 A 的记录，就能核实两次实验除了算法之外，学习率、训练步数或数据配比是否也变了。

**从来源查到影响。** 如果后来发现语料 v3 混入了评测题，沿着分词结果的使用记录，可以查到模型 A 和 B 都用过这批语料。即使问题最初只在模型 B 上暴露，两个模型的分数都值得重新审视。

### 版本、执行和制品如何关联

| 记录 | 在上例中代表什么 | 为什么要分开管理 |
|---|---|---|
| 版本 | 语料 v3、分词器 v2、算法代码 v1 或 v2 | 数据和代码各自演进。导入新版后，旧实验仍引用原来的版本 |
| 执行 | 训练 A、训练 B 以及各自的运行参数、日志和指标 | 同一版代码可以运行多次。每次尝试都有自己的记录，能查到哪一次生成了目标检查点 |
| 制品 | 分词文件、检查点、模型权重等已登记的文件 | 通过内容哈希核对文件，通过生成记录追查来源，通过存储位置找到可用副本 |

例如，训练 B 在第 8,000 步和第 10,000 步各保存了一份检查点。两者使用相同的算法代码，却包含不同的训练状态。将第 8,000 步的检查点登记为模型版本后，后续评测就能明确指向这一份权重。

## 资源复用

### 沿用已有计算结果

在同一训练实例中，选择一次历史执行和本次要运行的步骤。ForgeLM 会检查这些步骤依赖的历史输出、项目能否访问相关版本，以及对应制品是否可用。缺少依赖时，可以换一次历史执行，或把生成该结果的步骤加入本次运行。

| 下一轮实验 | 可以沿用 | 需要执行 |
|---|---|---|
| 修改训练算法，输入格式保持兼容 | 已有训练数据、旧模型和基准分数 | 用新代码训练并评测新模型 |
| 把序列长度从 2,048 改为 4,096，分词和编码配置不变 | 已分词的语料 | 按新长度重新组织训练样本，生成新的训练视图，再训练和评测 |
| 更新评测集 | 模型 A 和 B 的权重 | 用新评测集分别评测两个模型 |

### 跨项目共享数据，跨机器使用文件

两个项目可以在全局目录中绑定同一版数据集，各自保留训练配置、任务和模型。项目选用哪个数据版本，与文件存在哪台机器上，是两个独立的问题。

例如，远程机器需要一份本地已经生成的分词文件时，可以按需传输文件并登记副本。**多了一份副本，仍然是同一份分词结果。** 回收存储空间时，平台会检查任务引用和读取租约。即使血缘记录仍在，重新使用结果也需要至少一份可读的文件。

### 让不同任务共享算力

每台执行机器上的 Worker 向控制面报告可用资源和运行能力。任务按需申请 CPU、GPU 等资源，控制面通过资源租约记录占用情况，释放后的资源可以供后续任务使用。例如，可以让具备清洗环境的 CPU 机器准备语料，再由装有训练引擎的 GPU 机器读取结果并训练。

[版本与复用规则](docs/DESIGN.md#版本血缘与复用) · [制品与执行记录](docs/ARCHITECTURE.md#制品与执行记录)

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

控制面保存版本和执行记录，负责调度任务。Worker 是安装在计算机器上的执行程序，通过通用命令协议或 `.flsuite` 插件套件调用你的工具。[查看技术架构](docs/ARCHITECTURE.md)

本仓库提供平台源码。模型实现、权重、训练语料和私人实验记录由使用者独立管理。

当前按可信单用户运行，没有内置登录、角色或项目权限控制。默认只监听回环地址，**不要直接暴露管理 API 到公网**。插件环境不是安全沙箱，详见 [SECURITY.md](SECURITY.md)。

## 安装与启动（以下命令仅适用于 v0.2.0）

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

当前自动化检查结果见 [GitHub Actions](https://github.com/CloudGao/ForgeLM/actions)。实际 GPU 训练和远程部署需要在目标环境中另行验证。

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

</details>

## 开发与测试

原生集成测试需要先配置匹配的 DuckLake 运行时，再设置 `FORGE_TEST_LAKE=1` 运行 pytest。默认测试环境不包含这些二进制文件。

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
