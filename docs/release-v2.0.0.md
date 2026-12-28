# ForgeLM 2.0 · 面向大模型研发的存储架构重构

ForgeLM 2.0 引入 DuckLake，重新划分了业务控制、研发资产和物理文件的管理职责。为了让语料、权重和代码包也能由数据湖管理，我们进一步扩展了 DuckLake 的 C++ 存储引擎。

**上一代已经支持版本管理、血缘追踪和跨项目复用。此次重构改变了实现这些能力所需的系统结构。** 控制面不再维护第二份资产目录，各类业务也不必分别处理文件的物理位置、引用计数和回收。

## 1. 为什么从制品库转向数据湖

以一次训练完成后的模型发布为例。模型可能包含多个权重分片、分词器、配置和恢复状态。平台既要知道这次训练用了什么、产生了哪个模型版本，也要知道这个版本包含哪些文件、文件在哪里、是否还有其他版本在用。

在 [v0.2.0 的数据库模型](https://github.com/CloudGao/ForgeLM/blob/v0.2.0/apps/api/llm_platform/models.py)里，这些关系分布在模型版本、执行血缘、制品和制品位置等记录中。SQLite 保存业务元数据，托管文件由制品库保存，外部文件通过位置记录定位。应用层需要协调这些记录与实际文件的关系。

V2 把这组问题分给三个边界清晰的组件。

| 组件 | 管理职责 | 以训练为例 |
| --- | --- | --- |
| SQLite 控制库 | 项目、绑定、工作流、运行、任务、尝试和调度 | 哪个项目发起了训练？哪个 Worker 正在执行？ |
| DuckLake 数据湖 | 研发资产的身份、版本、文件成员、实验事实及依赖 | 训练使用了哪些输入版本？产出了哪些权重和报告？ |
| DuckDB 与下游读取器 | 按格式读取和计算 | 如何预览原始语料，或把指定版本的文件交给执行程序？ |

项目绑定只需记录资产类别和精确版本 ID。目录直接查询湖，资产是否发布以湖事务为准。任务执行状态仍由控制库管理。

## 2. 四类实体如何组织研发数据

[控制库](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/apps/api/llm_platform/v2/control.sql)使用 28 张控制表。[数据湖主模式](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/lake/schema.sql)用 11 张表组织四类实体，训练指标与评测明细按需独立存储。

| 实体 | 核心表 | 内容 |
| --- | --- | --- |
| 数据集 | `datasets`、`dataset_versions`、`dataset_files` | 原始、清洗、标注、混合、编码语料和训练视图 |
| 模型 | `models`、`model_versions`、`model_files` | 分词器、权重、检查点与量化模型 |
| 代码 | `code_sources`、`code_versions`、`code_files` | 程序来源、源码版本、插件与依赖文件 |
| 实验 | `experiments`、`experiment_files` | 执行事实、输入输出、参数、结果和报告 |

数据集、模型、代码共用“身份 → 版本 → 文件成员”这一结构。实验按实际执行尝试和阶段记录输入输出，连接各个版本。

这也把**派生关系**和**文件归属**分开了。逻辑混合可以只记录来源、顺序和权重。两种训练视图可以各自记录序列长度，同时引用相同的 token 文件和索引文件。新增加一种数据处理结果时，可以沿用现有的数据集表和文件成员机制。

## 3. 为什么还要改造 DuckLake

如果只把表迁入湖，权重分片、二进制 token 文件和训练检查点仍由独立制品系统保存，应用层仍需协调两套存储的发布与删除。

我们基于 [DuckLake 上游提交 2be153e 的源码快照](https://github.com/CloudGao/ForgeLM/tree/v2.0.0/vendor/ducklake)扩展了原生文件对象管理。以下接口由 ForgeLM 使用的定制扩展提供。

### 文件也能按版本引用

四类实体各有自己的文件成员表。每行保存一个 `payload FILE NOT NULL`，并记录角色、逻辑路径和顺序。表内的 `FILE` 值用 16 字节标识具体文件版本，湖托管原始字节。增加权重分片只需增加成员行。

[扩展源码](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/vendor/ducklake/src/functions/ducklake_file_functions.cpp)还注册了 `CONTENT` 类型，可以在一个列表中表达文本与文件片段。V2 核心资产表目前使用 `FILE`。`CONTENT` 属于引擎提供的类型能力，不代表平台已提供完整的多模态工作流。

| 原生接口 | 作用 |
| --- | --- |
| `ducklake_file_import` | 导入并托管文件 |
| `ducklake_file_replace` | 保留对象身份，为更新后的内容创建文件版本 |
| `ducklake_file_object_id`、`ducklake_file_version` | 分别取得稳定对象身份和具体版本 |
| `ducklake_file_path` | 按版本解析原件位置 |
| `ducklake_file_read_range`、`ducklake_file_verify` | 分段读取、完整校验 SHA-256 |
| `ducklake_object_gc` | 分批回收满足条件的对象 |

### 共享文件由谁负责回收

删除一个训练视图，只能说明该视图不再需要对应文件。其他视图或历史快照可能仍然需要它。

1. **写入时收集引用。** [写入器](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/vendor/ducklake/src/storage/ducklake_object_writer.cpp)从写入批次收集文件引用，避免提交时重新扫描 Parquet 来构建引用关系。
2. **与快照一起提交。** [引用索引](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/vendor/ducklake/src/storage/ducklake_object_index.cpp)记录文件版本、数据文件与对象之间的引用关系及有效计数。引用分页组织，写入过程中的临时集合可溢写到磁盘。
3. **分批回收。** [回收器](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/vendor/ducklake/src/functions/ducklake_object_gc.cpp)按页处理失效引用并保存进度。仍有读取操作时可以延迟物理删除。

平台仍负责检查项目绑定和运行依赖。引擎负责底层文件是否具备回收条件。解除项目绑定不会立即释放磁盘空间。

## 4. 一次发布如何完成

[发布模块](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/apps/api/llm_platform/v2/publication.py)以一次执行阶段为边界，在同一个湖事务中完成以下工作。

```text
开始湖事务
  ├─ 核对执行身份与输入版本
  ├─ 创建资产身份或新版本
  ├─ 导入新文件或引用已有文件版本
  ├─ 写入文件成员，更新默认版本
  └─ 记录实验输入、输出、参数、结果和报告
提交湖事务
```

写入失败时回滚本次湖事务。如果同一执行尝试的同一阶段重复提交，系统核对结果摘要。摘要相同则返回已发布结果，冲突时拒绝写入。SQLite 中的任务状态独立更新，这里没有跨库事务。

## 5. 训练程序怎样读取文件

[输入解析模块](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/apps/api/llm_platform/v2/inputs.py)按绑定版本查询成员，运行时通过 `ducklake_file_path` 解析原件。Worker 无需挂载整个湖，长时间训练也无需全程持有湖事务。

预览时，受限 DuckDB 读取器可以直接读取指定的 Parquet、CSV 或 JSONL 文件。受信任的训练程序仍可按需在工作目录暂存输入。共享来自对已有文件版本的显式引用，重复导入相同内容不保证自动去重。

## 6. 验证与升级边界

[完整链路测试](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/tests/integration/test_v2_catalog.py#L796-L984)使用小型程序验证了语料混合、编码、训练视图、训练、量化和评测。测试逐项核对两个视图与编码语料的文件版本，并从 INT8 模型反查分词器、混合方案和原始语料。这项验证覆盖版本关系与文件复用，不衡量大规模训练吞吐量。

V2 由单个 API 进程调度本机 Worker 子进程。训练默认开启自动调优，受信任的执行器须声明 `autotune` 能力并提交实测结果，未适配的入口可显式关闭调优。

### 从 v0.2.0 升级前

请先保留原实例和完整备份，再为 V2 建立独立目录。当前没有旧控制库的原地迁移工具。导入原件后，请核对版本、项目绑定和实验血缘，再切换日常工作环境。

默认入口 `llm_platform.main` 已切换到 V2，旧入口 `llm_platform.legacy` 用于历史回归。显式配置 `LLM_PLATFORM_DUCKLAKE_ROOT`，控制库 `control.db` 位于湖目录的上一级。控制面默认端口为 8100，开发前端为 5174，Web 构建输出为 `apps/web/dist-v2`。

本次发布提供源码。Windows 需要另备匹配的 MSVC HTTPFS 和定制 DuckLake 扩展。请参阅 [Windows 接入说明](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/docs/changes/2026-12-27-msvc-wheel.md) 和 [实际架构](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/docs/ARCHITECTURE.md)。管理 API 缺少内置访问控制，仅在可信环境运行。
