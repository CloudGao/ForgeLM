<div align="center">

# ForgeLM

**本地优先的大模型研发基础设施**

[![Platform checks](https://github.com/CloudGao/ForgeLM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CloudGao/ForgeLM/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[研发流程](#研发流程) · [系统架构](#系统架构) · [快速开始](#快速开始) · [开发与文档](#开发与文档) · [版本说明](https://github.com/CloudGao/ForgeLM/releases/tag/v2.0.0)

</div>

ForgeLM 在本机管理从语料准备、模型训练到评测和交付的研发过程。你可以接入自己的算法代码，用工作流组织实验，从产出的模型查回具体的数据、代码和训练参数。

**拿到一个模型，能查清它是怎么训练出来的。开始下一轮实验，能看清哪些工作可以沿用。**

## 研发流程

假设你要比较两种训练序列长度对模型效果的影响。先混合语料，用指定分词器编码一次，再从同一份编码结果创建两个训练视图。两个视图分别记录序列长度，共享底层 token 文件和索引文件。训练时固定代码和其余参数，最后用同一版评测集比较结果。

```mermaid
flowchart LR
    A[原始语料] --> B[混合与编码]
    T[分词器版本] --> B
    B --> C[编码语料]
    C --> D[训练视图 A]
    C --> E[训练视图 B]
    D --> F[训练实验 A]
    E --> G[训练实验 B]
    F --> H[模型 A]
    G --> I[模型 B]
    H --> J[同一评测集]
    I --> J
```

ForgeLM 用四类记录组织这条流程。数据、模型和代码按版本管理，实验记录连接每次执行的输入与输出。

| 在平台里查看 | 可以查到什么 |
| --- | --- |
| 数据集 Dataset | 原始文件、清洗与标注结果、混合比例、编码语料和训练视图 |
| 模型 Model | 分词器、模型权重、检查点和量化版本 |
| 代码 Code | 算法源码、固定到具体提交的 Git 版本和执行入口 |
| 实验 Experiment | 输入输出版本、参数、训练指标、评测结果和报告 |

- **组织工作流**。用节点编辑器或 JSON 组合处理步骤，按项目绑定具体资产版本。其他项目可以绑定同一版本，解除绑定会保留资产。
- **追溯结果**。从量化模型回查训练模型、训练视图和原始语料。对照两次实验的输入和参数，确定差异出现在哪个环节。
- **接入自己的算法**。平台调度本机任务，受信任的代码版本提供训练、评测等算法实现。仓库不包含训练语料、模型权重或私人实验记录。

## 系统架构

ForgeLM 将任务状态与研发资产分开管理。要查看任务是否完成，查询控制库。要确认模型包含哪些权重、由哪次实验生成，直接查询数据湖。

```mermaid
flowchart TB
    UI[Web 工作台] --> API[FastAPI 控制面]
    API -->|项目、工作流、任务| S[(SQLite)]
    API -->|查询版本、发布实验结果| L[(定制 DuckLake)]
    API -->|调度并提供指定版本的输入| W[本机 Worker 子进程]
    W --> R[DuckDB 读取器与算法运行时]
    W -->|回传结果与文件| API
```

### 为大模型文件扩展 DuckLake

一份模型可以包含多个权重分片、分词器和恢复状态。ForgeLM 在 [DuckLake 的 C++ 源码](vendor/ducklake)中加入了原生文件对象管理。每个分片保留原始格式，资产表用 `FILE` 引用具体文件版本。多个资产版本可以共享同一个文件，执行时再按绑定版本解析原件。

| 引擎能力 | 在系统中的作用 |
| --- | --- |
| [文件类型与版本](vendor/ducklake/src/functions/ducklake_file_functions.cpp) | 区分文件身份与内容版本，支持按版本定位、分段读取和完整性校验。`CONTENT` 可表达文本和文件的组合，当前核心资产表使用 `FILE`。 |
| [写入时引用索引](vendor/ducklake/src/storage/ducklake_object_index.cpp) | 写入时记录文件引用，随快照提交，避免为重建引用而重新扫描 Parquet。 |
| [对象回收](vendor/ducklake/src/functions/ducklake_object_gc.cpp) | 分批处理失效引用，保护仍被其他版本或读取操作使用的文件。 |

在此基础上，ForgeLM 将一个执行阶段的产出版本、文件成员和实验记录放进[同一次湖事务](apps/api/llm_platform/v2/publication.py)。控制面无需再维护一份资产目录。

## 快速开始

### Windows x64 本机运行

准备 Git、CPython 3.11、Node.js 22 和 pnpm 11.9.0。以下命令使用 PowerShell，在新目录创建独立实例。

**运行前需要匹配的原生扩展包。** 本仓库提供源码，未附带 Windows 二进制文件。请先阅读 [MSVC 接入说明](docs/changes/2026-12-27-msvc-wheel.md)，准备与[固定摘要](apps/api/llm_platform/services/native_lake.py)匹配的 HTTPFS 和定制 DuckLake 扩展。普通 DuckLake 扩展缺少这里使用的文件接口。

```powershell
git clone https://github.com/CloudGao/ForgeLM.git
Set-Location ForgeLM
$instance = Join-Path (Split-Path -Parent $PWD.Path) 'ForgeLM-instance'
New-Item -ItemType Directory -Path $instance -ErrorAction Stop | Out-Null
New-Item -ItemType Directory -Path "$instance/lake", "$instance/runtime/windows-msvc-x64" -Force | Out-Null
py -3.11 -m venv "$instance/runtime/platform"
& "$instance/runtime/platform/Scripts/python.exe" -m pip install -c constraints.txt -e .
pnpm.cmd install --frozen-lockfile
pnpm.cmd run build:web
```

将 `httpfs.duckdb_extension`、`ducklake.duckdb_extension` 和随包的 `LICENSE*.txt` 放入 `$instance/runtime/windows-msvc-x64`，在同一终端启动：

```powershell
.\scripts\start.ps1 -InstanceRoot $instance
```

打开 [本机工作台](http://127.0.0.1:8100)。默认使用单个 API 进程。管理 API 缺少内置访问控制，请仅在可信环境中使用。旧版用户请先阅读[升级说明](docs/release-v2.0.0.md)，保留原实例和备份。

### 第一次运行

1. 准备一个 UTF-8 的 `sample.jsonl` 文件，写入一行 `{"text":"第一次实验"}`。
2. 在「数据集」中导入文件，打开生成的版本，点击「预览」核对内容。
3. 创建项目并绑定该版本。在「工作流」中选择它作为输入，运行后从「实验」查看输入版本与产出。训练和评测需要先接入对应的受信任执行程序。

## 开发与文档

| 目录 | 职责 |
| --- | --- |
| [apps/web](apps/web) | Web 工作台和工作流编辑器 |
| [apps/api/llm_platform/v2](apps/api/llm_platform/v2) | 控制库、资产查询、任务调度和实验发布 |
| [apps/worker](apps/worker) · [packages](packages) | 执行程序、公共运行时与插件 SDK |
| [lake](lake) · [vendor/ducklake](vendor/ducklake) | 湖表结构、定制引擎源码与原生测试 |

[产品能力与限制](docs/DESIGN.md) · [实际架构](docs/ARCHITECTURE.md) · [数据归属设计](docs/ARCHITECTURE_V2.md) · [工作流验证](docs/changes/2026-12-27-v2-runtime.md) · [贡献指南](CONTRIBUTING.md) · [安全说明](SECURITY.md)

<details>
<summary>运行开发测试</summary>

在独立开发环境中从仓库根目录执行。原生集成测试需要配置匹配的 DuckLake 运行时并设置 `FORGE_TEST_LAKE=1`。请勿指向生产数据目录。

```bash
python -m pip install -c constraints.txt -e ".[dev]"
python -m pip check
python -m pytest
pnpm install --frozen-lockfile
pnpm run test:web
pnpm run build:web
```

</details>

## 许可

ForgeLM 平台源码采用 [Apache License 2.0](LICENSE)。[定制 DuckLake 源码](vendor/ducklake/LICENSE)及其他依赖保留各自许可，详见 [NOTICE](NOTICE) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。
