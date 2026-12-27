# ForgeLM 单机架构方案 · 四类研发实体

本文是 [ForgeLM 2.0 目标架构](../ARCHITECTURE_V2.md)中本次湖仓改造的详细实施依据。以下要求仅适用于本次改造。本次采用全新控制库与独立湖。第 1 至 4 节定义目标，第 5 节描述一次性迁移，第 6 至 8 节说明验收及试点升级，第 9 节细化删除。实现进度与偏差见[当前实际架构](../ARCHITECTURE.md)。

2026-12-27 · 迁移分析基线为 ForgeLM develop f8bec6f 的 [产品设计](../DESIGN.md)、[实际架构](../ARCHITECTURE.md)、[主模型](../../apps/api/llm_platform/models.py)、[套件模型](../../apps/api/llm_platform/suite_models.py)，以及本机 D:/project/ducklake/docs/ 对 feature/managed-objects 本地修改的说明。表数不含数据库内部表、视图及按内容创建的表。

## 1. 按实体划分职责

| 实体 | 身份与粒度 | 典型变化 |
|---|---|---|
| Dataset（D） | 一份可独立选择的数据，一个版本确定内容或可复现的逻辑选择 | 清洗、标注、混合、编码、训练视图、评测集 |
| Model（M） | 一种可独立复用的模型，一个版本确定参数、表示和可用能力 | Tokenizer、权重、恢复点、量化、交付版本 |
| Code（C） | 一项程序来源，一个版本确定执行内容 | 源码快照、插件、套件及依赖锁 |
| Experiment（E） | 一次实际研发活动，有直接输入、输出与结果 | 训练尝试、评测、转换、分析、生成和失败记录 |

**SQLite 28 张控制表，DuckLake 11 张固定业务表。** 每个 D、M、C 都有稳定身份和不可变版本。E 本身就是一次事实，无版本父表。所有数据集共用三张表，样本保留在原文件中。用户看见的是业务资产，不会出现通用资产登记、独立文件管理、Artifact 或文件引用计数。

    SQLite                                      DuckLake
    projects ──< bindings                       datasets ──< dataset_versions ──< dataset_files
    definitions ──< revisions ──< instances     models ────< model_versions ──< model_files
    instances ──< runs ──< node_runs            code_sources ──< code_versions ──< code_files
    runs ──< tasks ──< attempts                  experiments ──< experiment_files
                  └──< events                     inputs / outputs 引用精确 D、M、C
    workers ──< deployments ──< installations     每行一个 FILE，物理对象由 DuckLake 管理

项目绑定只引用族和版本 ID。五类全局数据沿用原全局目录入口、跨项目复用和工作流输出自动绑定。项目限定的编码语料、代码及模型保留原作用域和生产项目。原项目删除不转移来源，不级联删除资产。全局检索按类型投影只读视图。

## 2. SQLite 完整逻辑表字典

每行一个物理表，列后 ? 表示允许 NULL，其余必填。id 为主键，outbox 用递增整数，其余沿用文本 ID。UTC 时间采用同一 ISO 格式。JSON 在 SQLite 中存为经过结构验证的 TEXT，布尔 INTEGER 限 0 或 1。空集合显式写 [] 或 {}。created_at、updated_at 由服务填充，追加记录保持相同值。下列为逻辑模式，不是可直接执行的 DDL。

| 表名 | 全部列与类型 | 用途及候选键 |
|---|---|---|
| `projects` | id TEXT, name TEXT, workspace_uri TEXT, storage_policy JSON, settings JSON, created_at TEXT, updated_at TEXT | 工作区唯一，项目策略与默认值 |
| `bindings` | id TEXT, project_id TEXT, family TEXT, version_id TEXT, purpose TEXT, alias TEXT?, config JSON, created_at TEXT, updated_at TEXT | 项目、族、版本、用途唯一；精确消费 D/M/C |
| `definitions` | id TEXT, project_id TEXT?, kind TEXT, name TEXT, current_revision_id TEXT?, draft_revision_id TEXT?, enabled INTEGER, created_at TEXT, updated_at TEXT | 流程、训练计划、规格、规则、模板、量化、发布及安装配置，指针必须属于本定义 |
| `revisions` | id TEXT, definition_id TEXT, revision INTEGER, previous_id TEXT?, state TEXT, spec JSON, digest TEXT, locked INTEGER, created_at TEXT, updated_at TEXT | 定义内 revision 唯一，冻结后不得原位修改 |
| `instances` | id TEXT, project_id TEXT, revision_id TEXT, name TEXT, graph JSON, digest TEXT, state TEXT, locked INTEGER, created_at TEXT, updated_at TEXT | 独立实例图，保留编辑状态 |
| `runs` | id TEXT, project_id TEXT?, kind TEXT, instance_id TEXT?, revision_id TEXT?, parent_run_id TEXT?, run_no INTEGER, state TEXT, config JSON, progress JSON, summary JSON, error JSON?, started_at TEXT?, ended_at TEXT?, created_at TEXT, updated_at TEXT | 流程与领域运行；物化、交付、训练有不同配置契约 |
| `node_runs` | id TEXT, run_id TEXT, node_key TEXT, kind TEXT, state TEXT, decision JSON?, config JSON, inputs JSON, outputs JSON, error JSON?, started_at TEXT?, ended_at TEXT?, created_at TEXT, updated_at TEXT | 运行内 node_key 唯一，保留分支选择与复用输出 |
| `tasks` | id TEXT, project_id TEXT?, run_id TEXT?, node_run_id TEXT?, kind TEXT, title TEXT, adapter_id TEXT?, launcher_id TEXT?, desired TEXT, observed TEXT, state_version INTEGER, active_attempt_id TEXT?, progress REAL, phase TEXT?, payload JSON, result JSON?, error JSON?, started_at TEXT?, ended_at TEXT?, created_at TEXT, updated_at TEXT | 调度按 observed、kind 索引；活动尝试必须属于本任务 |
| `attempts` | id TEXT, task_id TEXT, attempt_no INTEGER, worker_id TEXT?, state TEXT, runtime_handle TEXT?, environment JSON, resources JSON, heartbeat_at TEXT?, expires_at TEXT?, started_at TEXT?, ended_at TEXT?, exit_code INTEGER?, error JSON?, created_at TEXT, updated_at TEXT | 任务内 attempt_no 唯一，重试不覆盖历史 |
| `leases` | id TEXT, kind TEXT, task_id TEXT?, attempt_id TEXT?, worker_id TEXT?, installation_id TEXT?, resource_key TEXT, allocation JSON, state TEXT, expires_at TEXT?, released_at TEXT?, created_at TEXT, updated_at TEXT | 资源、安装与读取保护，按状态和到期时间索引 |
| `events` | id TEXT, task_id TEXT, attempt_id TEXT?, seq INTEGER, kind TEXT, payload JSON, occurred_at TEXT, created_at TEXT, updated_at TEXT | 任务内 seq 唯一，保留 SSE 游标 |
| `outbox` | id INTEGER, topic TEXT, aggregate_id TEXT, payload JSON, published_at TEXT?, created_at TEXT, updated_at TEXT | 仅用于原运行事件，按未投递状态检索 |
| `workers` | id TEXT, name TEXT, hostname TEXT, state TEXT, labels JSON, resources JSON, capabilities JSON, heartbeat_at TEXT?, token_hash TEXT, created_at TEXT, updated_at TEXT | 按状态与心跳检索 |
| `environments` | id TEXT, worker_id TEXT, kind TEXT, config JSON, credential_ref TEXT?, state TEXT, created_at TEXT, updated_at TEXT | 凭据仅存本机引用 |
| `worker_cache` | id TEXT, worker_id TEXT, project_id TEXT?, family TEXT, version_id TEXT, role TEXT, part_no INTEGER, uri TEXT, digest TEXT, state TEXT, verified_at TEXT?, created_at TEXT, updated_at TEXT | 节点内 URI 唯一，只存可重建副本 |
| `maintenance` | id TEXT, kind TEXT, scope JSON, state TEXT, policy JSON, source_id TEXT?, summary JSON, created_at TEXT, updated_at TEXT | 盘点、清理、导入、套件操作计划 |
| `maintenance_items` | id TEXT, maintenance_id TEXT, kind TEXT, subject_id TEXT?, path TEXT?, size_bytes INTEGER?, state TEXT, detail JSON, created_at TEXT, updated_at TEXT | 按计划和状态检索，保留旧导入映射 |
| `sessions` | id TEXT, project_id TEXT, model_version_id TEXT, state TEXT, settings JSON, created_at TEXT, updated_at TEXT | 精确模型版本，禁止自动改绑 |
| `requests` | id TEXT, kind TEXT, session_id TEXT?, task_id TEXT?, attempt_id TEXT?, state TEXT, cancel_requested INTEGER, payload JSON, chunks JSON?, error JSON?, created_at TEXT, updated_at TEXT | 推理与套件请求，按原留存设置处理 |
| `feedback` | id TEXT, request_id TEXT, state TEXT, decision JSON, target_version_id TEXT?, created_at TEXT, updated_at TEXT | 回流审核；成功后指向 D |
| `gates` | id TEXT, project_id TEXT, subject_kind TEXT, subject_id TEXT, gate_kind TEXT, rule_version TEXT, state TEXT, issues JSON, waiver JSON?, inputs JSON, created_at TEXT, updated_at TEXT | 按精确对象与规则查询，不继承父版本结论 |
| `audit` | id TEXT, action TEXT, actor TEXT, subject_kind TEXT, subject_id TEXT, detail JSON, occurred_at TEXT, created_at TEXT, updated_at TEXT | 追加写，按对象和发生时间检索 |
| `deployments` | id TEXT, worker_id TEXT, code_version_id TEXT, kind TEXT, desired TEXT, observed TEXT, generation INTEGER, settings JSON, created_at TEXT, updated_at TEXT | 节点上的插件或套件部署 |
| `installations` | id TEXT, deployment_id TEXT, code_version_id TEXT, generation INTEGER, state TEXT, receipt JSON, created_at TEXT, updated_at TEXT | 部署内 generation 唯一 |
| `operations` | id TEXT, plan_id TEXT, idempotency_key TEXT, action TEXT, state TEXT, spec JSON, results JSON, created_at TEXT, updated_at TEXT | plan_id 引用 maintenance，幂等键唯一 |
| `operation_items` | id TEXT, operation_id TEXT, deployment_id TEXT, task_id TEXT?, generation INTEGER, state TEXT, result JSON, created_at TEXT, updated_at TEXT | 按操作与部署检索 |
| `extensions` | id TEXT, kind TEXT, external_key TEXT, code_version_id TEXT, protocol TEXT, entrypoint TEXT?, components JSON, config_schema JSON, capabilities JSON, enabled INTEGER, trusted INTEGER, created_at TEXT, updated_at TEXT | 插件及套件的本机注册；类型、外部键、代码版本唯一 |
| `annotation_edits` | id TEXT, project_id TEXT?, dataset_version_id TEXT, scheme_revision_id TEXT, sample_key TEXT, label_key TEXT, seq INTEGER, action TEXT, value JSON, actor TEXT, created_at TEXT, updated_at TEXT | 版本、方案、样本、标签、序号唯一；工作区编辑，封版后进入 D |

### 2.1 关联与约束

- project_id 引用 projects。definition_id 引用 definitions，revision_id、current_revision_id、draft_revision_id、previous_id、scheme_revision_id 引用 revisions。修订引用须校验所属定义。清理项目时先检查绑定、活跃运行和配置引用。
- instance_id 引用 instances，run_id、parent_run_id 引用 runs，node_run_id 引用 node_runs，task_id 引用 tasks，attempt_id、active_attempt_id 引用 attempts，worker_id 引用 workers。允许无 DAG 的独立任务。按 task_id、node_run_id、worker_id 建反查索引。重试新建尝试，不覆盖退出码。
- maintenance_id 和 plan_id 引用 maintenance，session_id 引用 sessions，request_id 引用 requests，deployment_id、installation_id、operation_id 各自指向对应父表。按上述关系使用本库外键，默认限制删除；历史快照中的原 ID 是来源信息。
- bindings、worker_cache 按 family 和 version_id 定位 D/M/C，模型选择及部署分别引用 M/C，反馈和标注指向 D。Gate 的 subject_kind 区分模型版本与量化运行。按族和版本建立反查索引，不跨库建外键。任务、缓存、版本号和尝试 ID 不可互换。
- definitions.kind 规定 revisions.spec 的格式。流程保存节点、边、变量和校验结果；配方保存引擎、参数和有序规则；标签保存组、定义及稳定键；混合保存可编辑配比；模板保存正文和掩码规则；评测保存数据版本、评分与执行器；训练和发布保存资源、入口、检查及交付策略。封版修订不可覆盖。历史实验另存执行时的实际值。
- runs.config 冻结执行选项，progress 保存步数、令牌数及阶段，summary 保存操作摘要和输出引用。节点 inputs、outputs 只保存直接边界和复用引用。活动状态只由控制面更新。租约的资源、环境、读取类型分别验证持有者和期限。suite 安装信任、启用、凭据均在本机。

## 3. DuckLake 完整逻辑表字典

| 表名 | 全部列与类型 | 行语义 |
|---|---|---|
| `datasets` | id VARCHAR, name VARCHAR, description VARCHAR?, origin_project_id VARCHAR?, default_version_id VARCHAR?, archived BOOLEAN, created_at TIMESTAMPTZ | 数据集身份，全局归属不随消费项目变化 |
| `dataset_versions` | id VARCHAR, dataset_id VARCHAR, version BIGINT, label VARCHAR?, kind VARCHAR, scope VARCHAR, state VARCHAR, schema_spec JSON, row_count BIGINT?, token_count BIGINT?, sources Member[], tokenizer_version_id VARCHAR?, template_revision_id VARCHAR?, encoding_key VARCHAR?, seq_len BIGINT?, seed BIGINT?, params JSON, digest VARCHAR?, producer_id VARCHAR?, created_at TIMESTAMPTZ | 一行一版，保存业务属性与派生来源 |
| `dataset_files` | id VARCHAR, dataset_version_id VARCHAR, role VARCHAR, path VARCHAR, ordinal BIGINT, split VARCHAR?, row_count BIGINT?, payload FILE | 一行一个文件引用，属于一个精确版本 |
| `models` | id VARCHAR, name VARCHAR, description VARCHAR?, origin_project_id VARCHAR?, default_version_id VARCHAR?, archived BOOLEAN, created_at TIMESTAMPTZ | 语言模型、分词器等的稳定身份 |
| `model_versions` | id VARCHAR, model_id VARCHAR, version BIGINT, label VARCHAR?, kind VARCHAR, scope VARCHAR, state VARCHAR, parent_ids VARCHAR[], tokenizer_version_id VARCHAR?, weight_version_id VARCHAR?, architecture VARCHAR?, parameter_count BIGINT?, precision VARCHAR?, step BIGINT?, capabilities VARCHAR[], config JSON, digest VARCHAR?, producer_id VARCHAR?, is_best BOOLEAN, is_candidate BOOLEAN, is_official BOOLEAN, created_at TIMESTAMPTZ | 权重、恢复点、量化及交付均是具体版本 |
| `model_files` | id VARCHAR, model_version_id VARCHAR, role VARCHAR, path VARCHAR, ordinal BIGINT, payload FILE | 权重分片、分词器、优化器、调度器、随机状态与配置，每个文件一行 |
| `code_sources` | id VARCHAR, name VARCHAR, description VARCHAR?, origin_project_id VARCHAR?, default_version_id VARCHAR?, archived BOOLEAN, created_at TIMESTAMPTZ | 独立源码、插件或套件的来源身份 |
| `code_versions` | id VARCHAR, source_id VARCHAR, version BIGINT, label VARCHAR?, kind VARCHAR, scope VARCHAR, state VARCHAR, repository VARCHAR?, commit_ref VARCHAR?, entrypoint VARCHAR?, protocol VARCHAR?, manifest JSON, digest VARCHAR?, producer_id VARCHAR?, created_at TIMESTAMPTZ | 不可变执行内容，配置与安装状态留 SQLite |
| `code_files` | id VARCHAR, code_version_id VARCHAR, role VARCHAR, path VARCHAR, ordinal BIGINT, payload FILE | 源码包、依赖锁与运行文件，每个文件一行 |
| `experiments` | id VARCHAR, kind VARCHAR, project_id VARCHAR?, run_id VARCHAR?, node_run_id VARCHAR?, task_id VARCHAR?, attempt_id VARCHAR?, parent_id VARCHAR?, outcome VARCHAR, started_at TIMESTAMPTZ?, ended_at TIMESTAMPTZ?, inputs Ref[], outputs Ref[], parameters JSON, environment JSON, snapshots Snap[], summary JSON, detail_relation VARCHAR?, identity VARCHAR, digest VARCHAR?, created_at TIMESTAMPTZ | 一次研发执行的事实，按实际尝试及阶段保留，不承担调度 |
| `experiment_files` | id VARCHAR, experiment_id VARCHAR, role VARCHAR, path VARCHAR, ordinal BIGINT, payload FILE | 报告、索引、评测证据与交付包，每个文件一行 |

### 3.1 文件成员与逻辑键

四类文件表分别关联 dataset_versions.id、model_versions.id、code_versions.id 和 experiments.id。每行只有一个非空 payload FILE。所属版本或实验内 ordinal 唯一，角色和相对路径组合唯一。禁止在版本或实验中嵌入文件数组，也不将清单转存到 JSON。评测证据通过同一实验的 experiment_files.id 定位。

迁移试点时，将原权重分片、模型附属文件和报告逐项展开，单值文件也各自占行。保留逻辑路径、角色、原有顺序及 FILE 身份，合并多个角色时按确定顺序分配序号。校验后移除原文件字段。

以下别名按实际 STRUCT 展开。嵌套列的 ? 仍表示可空。UUID 字节必须保留 FILE 的目标列类型，普通 VARCHAR 或 UUID 不产生托管引用。

| 别名 | 结构 |
|---|---|
| Member | dataset_version_id VARCHAR, ordinal BIGINT, weight DOUBLE?, selection JSON |
| Ref | family VARCHAR, version_id VARCHAR?, role VARCHAR, ordinal BIGINT, original_ref JSON?, missing BOOLEAN |
| Snap | id VARCHAR, attempt_id VARCHAR?, phase VARCHAR, digest VARCHAR, body JSON |

- 每表 id 逻辑唯一。dataset_id、model_id、source_id 分别引用各自身份表，父 ID 与 version 组合唯一。label 保留外部版本名。origin_project_id 记录来源，scope 区分全局及项目消费。producer_id 引用 experiments，外部导入无原执行时可空。湖内键、关联和版本号由单写入口在事务内校验。
- D.sources 按序保存来源 D，允许重复采样。混合冻结权重、选择范围、采样器版本与种子，独立复用时可只保存逻辑计划。编码引用精确 tokenizer_version_id，模板修订与正文一并冻结。encoding_key 包含来源、分词器、模板、处理参数及项目范围。训练视图只新增序列预算与读取映射，相同编码条件复用底层语料。禁止循环派生。
- M.parent_ids 可表达多源合并，tokenizer_version_id 指向 tokenizer 类型 M。独立权重由 weight_version_id 引用，自带权重使用 model_files 中的 weight 行，两者不重复登记。分词器可没有模型权重。恢复版本按 manifest 和引擎兼容性判断能否续训，无法恢复优化器的版本只允许加载。量化参数、步数、精度、许可证和发布清单随具体版本保存。文件角色区分运行包、分片和配置。最佳、候选、正式等可变标记不参与内容摘要。
- code_files 按角色存源码包和依赖锁，manifest 保存组件、运行协议及脱敏来源。仅有 Git 提交或外部运行时声明时按可用性显示，不能宣称内容已冻结。所有外部引用保留精确来源和校验信息，缺失版本不能提交执行。模型参数、数据与代码仍分开选择。
- E 的 identity 以业务动作、实际任务尝试、节点和阶段确定，独立分析使用请求身份。parent_id 自引用。Ref 指向实际 D/M/C 版本，按方向、角色、序号定位。直接输入与间接祖先分开。晚到结果核对原尝试，不能覆盖新尝试。快照保留原摘要，缺失记录显式标注。血缘通过展开 inputs、outputs 双向遍历，检查循环和深度。业务版本号、湖快照号和 FILE 版本各自独立。

### 3.2 数据集文件与消费

`datasets` 保存身份，`dataset_versions` 保存版本及业务属性，`dataset_files` 保存成员。所有数据集共享这三张表。没有按数据集动态建表、统一样本表或全局文件表。来源关系 sources 只描述版本血缘，不放文件。

- 每行仅一个非空 payload FILE。版本内 ordinal 唯一，(dataset_version_id, role, path) 唯一。path 为相对逻辑名。split 按原查看器命名规则识别，未知源分组为 default。文件行数未知则留空。源文件用 source，记录索引用 record_manifest，旧归档用 snapshot。分词数据与索引分别占行。
- 发布后版本和成员不可变。不同版本可以各持一行引用同一 FILE。项目解绑和任务删除不动成员。删除检查与新绑定、查看器任务提交须互斥，活跃任务使用的版本禁止删除。只有版本退役才允许在同一湖事务删除成员，物理回收由 DuckLake 处理。不另设文件 Lease。
- 读取按版本、角色、可选 split 过滤，按 ordinal 排序。消费端用逻辑名选择读取器，实际位置仅在运行时解析。训练按固定版本获取清单，批次读取无需逐次查湖。当前实现范围为本机导入和预览。

```sql
SELECT path, ducklake_file_path('lake', payload) AS location
FROM lake.dataset_files
WHERE dataset_version_id = ? AND role = 'source' AND split = ?
ORDER BY ordinal;
```

实验明细由 detail_relation 定位，可按类型共表。

| 内容模板 | 列与类型 | 键与粒度 |
|---|---|---|
| 训练指标 | experiment_id VARCHAR, seq BIGINT, step BIGINT, name VARCHAR, value DOUBLE, recorded_at TIMESTAMPTZ | 实验、事件序号、指标唯一，不按步数去重 |
| 评测明细 | experiment_id VARCHAR, ordinal BIGINT, sample_key VARCHAR, answer JSON, score DOUBLE?, evidence_file_id VARCHAR? | 实验与序号唯一，支持同样本多次回答 |

## 4. 功能如何落到实体

下表中的 E 仅在需要保存研发事实时产生。普通浏览、心跳、安装及配置编辑不创建实验。

| 现有功能 | SQLite 入口及状态 | 读取 | 持久结果 |
|---|---|---|---|
| 全局导入、版本选择、项目绑定 | runs、bindings | 外部内容或 D | D，使用方只存精确引用 |
| 转换、清洗、去重、过滤、切分 | definitions、revisions、tasks | D、可选 C | 一或多份 D，E 留规则快照 |
| 标注、回滚、封版 | annotation_edits、标签修订 | D | 草稿留本机，封版成 D，E 留修订范围 |
| 混合、监督混合 | 配方修订、runs | 多个 D | 逻辑或物化 D，E 留实际输入 |
| 分析、质量、索引 | runs、worker_cache | D | E 保存报告和可复用索引；预览检索无新增实体 |
| 生成、SFT、批量推理、反馈回流 | requests、feedback、tasks | D、M、可选 C | D 与 E，保留消息、来源与掩码 |
| Tokenizer 训练、导入、比较 | runs、revisions | 外部来源或 D、C | tokenizer 类型 M；测试比较为 E |
| 编码、Packing、视图、验证集 | instances、runs | D、分词器 M | corpus、view、validation 类型 D |
| Git、源码包、插件与套件 | extensions、deployments、installations | 外部源码或包 | C，部署代次和信任留本机 |
| 权重导入、初始化、仓库登记 | runs、bindings | 来源或 C | 权重或模型 M，仓库标记不生成副本 |
| 预训练、续训、微调、合并 | instances、node_runs、tasks、attempts | D、C、可选多个 M | M 与 E，失败尝试保留事实 |
| 保存检查点与恢复 | 运行进度、租约、保留策略 | 训练状态或恢复 M | checkpoint、recovery 类型 M，同一 E 可多次输出 |
| 模型比较、评测 | 评测修订、runs | M、D、C | E 汇总及逐样本明细 |
| 量化、格式转换 | 量化修订、runs | M、可选校准 D | 新 M，来源及前后指标归 E |
| 发布检查、构建、交付 | gates、runs、audit | 精确 M、可选 C | 单模型包为 M，交付回执归 E；纯外部交付不复制模型 |
| Playground、性能测试 | sessions、requests | M | 会话默认留 SQLite，仅按留存设置归档 E |
| 局部重跑、复现、血缘 | runs、node_runs、attempts | E 中直接版本 | 新尝试产生新 E，复用节点保留原来源 |
| Worker、存储、备份、审计 | workers、maintenance、leases、audit | 精确资产可用性 | 只更新控制状态，不产生研发实体 |

### 一条完整执行链

项目 P 从全局目录绑定 D1、D2。用户在 SQLite 编辑混合规则 R3，按原实例预检提交。E1 记录直接输入 D1、D2，输出逻辑混合 D3。E2 使用 D3、分词器 M1 生成编码 D4。D5 和 D6 从 D4 派生不同序列长度的视图。训练节点冻结 D5、模型实现 C1，若实际还加载 M1 也记为直接输入。第一次尝试失败保留失败事实，第二次 E3 产出检查点 M2 和最终 M3。评测 E4 读取 M3 与评测 D7。查询 M3 的训练来源首先看到 D5，随后沿版本与实验边追到 D1、D2。

任务领取、租约、成功确认都在 SQLite。领域服务用湖事务提交内容、版本和对应实验事实。长训练每个可用恢复点单独提交并记录所属实验的输出，不持有全程事务。若湖提交后进程退出，按执行身份、输出角色、序号及摘要复用原结果；绑定未完成可重新绑定，任务确认不决定资产是否存在。沿用原 DAG、预检与尝试核验，无双库发布或长期同步。

### 删除和复用

- 删除任务、项目和工作流只处理自身记录及绑定。最后一个项目解绑后仍能从资产目录选择版本。历史生产 ID 保留。
- 只有对应资产管理入口可退役版本。检查绑定、运行中读取、下游逻辑数据集、模型依赖、局部重跑和受保护恢复点。有强依赖时拒绝并列出原因。历史追溯只保留事实的情况在界面说明不可重放。
- 退役时处理该版本的专属行和 FILE 引用，共表只删除本版本行。DuckLake 根据有效引用、快照和旧读者回收物理对象。平台不扫描对象目录、不维护文件计数。Worker 缓存只清理可重建副本。

## 5. 旧系统迁移

### 5.1 逐表映射

第一列严格按现有 ORM 表名排列。第二列为主去向，第三列补充拆分规则。原业务 ID 与时间优先保留，旧状态按终态、在途和失效分别映射。旧表中的产物引用按第 5.2 节处理，运行中需要的配置留 SQLite，实际使用值随 E 冻结。

| 原表 | 主去向 | 转换 |
|---|---|---|
| `projects` | `projects` | 按原身份迁入，核验父级关系 |
| `project_data_bindings` | `bindings` | 重写族、版本、用途、别名 |
| `project_pipelines` | `definitions` | pipeline |
| `project_pipeline_revisions` | `revisions` | pipeline，保留图与校验摘要 |
| `project_pipeline_instances` | `instances` | 按原身份迁入，核验父级关系 |
| `project_pipeline_runs` | `runs` | pipeline，保留图快照 |
| `project_pipeline_node_runs` | `node_runs` | 按原身份迁入，核验父级关系 |
| `lineage_executions` | `experiments` | 保留旧执行 ID 和执行身份 |
| `lineage_asset_relations` | `experiments` | 按角色与方向展开为 inputs 或 outputs |
| `code_sources` | `code_sources` | 按原身份迁入，核验父级关系 |
| `code_versions` | `code_versions` | source |
| `artifacts` | 领域 FILE 列 | 按消费字段分流，见下节 |
| `artifact_locations` | `worker_cache` | 仅缓存，外部源按领域记录 |
| `storage_scans` | `maintenance` | scan |
| `storage_inventory_items` | `maintenance_items` | inventory |
| `storage_cleanup_plans` | `maintenance` | cleanup |
| `storage_cleanup_plan_items` | `maintenance_items` | cleanup |
| `history_imports` | `maintenance` | history_import |
| `history_import_entities` | `maintenance_items` | 源与新 ID 对照 |
| `datasets` | `datasets` | 按原身份迁入，核验父级关系 |
| `dataset_versions` | `dataset_versions` | raw 或 processed，原件与解析结果分别写入 dataset_files |
| `dataset_materializations` | `runs` | materialize，位置转 worker_cache |
| `dataset_analysis_revisions` | `experiments` | analysis，统计与报告 |
| `dataset_version_indexes` | `experiments` | index_build，复用索引归 experiment_files，缓存可重建 |
| `data_conversion_recipes` | `definitions` | convert |
| `data_conversion_recipe_versions` | `revisions` | convert |
| `data_conversion_runs` | `runs` | convert，输出 D |
| `data_processing_recipes` | `definitions` | process |
| `data_processing_recipe_versions` | `revisions` | process |
| `data_processing_runs` | `runs` | process，输出 D |
| `sample_annotations` | `annotation_edits` | 草稿，封版结果写入数据集文件 |
| `label_schemes` | `definitions` | labels |
| `label_scheme_versions` | `revisions` | labels |
| `label_groups` | `revisions` | spec.groups 保留组 ID |
| `label_definitions` | `revisions` | spec.labels 保留定义 ID |
| `dataset_label_operations` | `runs` | annotate，选择集与增量归实验 |
| `dataset_label_snapshots` | `dataset_versions` | labeled，保留水位及来源 |
| `data_mixtures` | `datasets` | 混合身份 |
| `data_mixture_versions` | `dataset_versions` | mixture，有序成员与种子 |
| `tokenizer_versions` | `model_versions` | tokenizer，补 models |
| `chat_templates` | `definitions` | template |
| `chat_template_versions` | `revisions` | template，保留原文与渲染约束 |
| `supervision_datasets` | `datasets` | 监督身份 |
| `supervision_dataset_versions` | `dataset_versions` | supervised，消息文件 |
| `supervision_mixtures` | `datasets` | 监督混合身份 |
| `supervision_mixture_versions` | `dataset_versions` | supervised_mix |
| `supervision_corpus_versions` | `dataset_versions` | sft_corpus，保留掩码与编码键 |
| `supervision_training_view_versions` | `dataset_versions` | sft_view |
| `tokenized_dataset_versions` | `dataset_versions` | packed，保留分片 |
| `tokenized_corpus_versions` | `dataset_versions` | corpus |
| `training_data_view_versions` | `dataset_versions` | view，保留预算与偏移 |
| `training_validation_sets` | `dataset_versions` | validation |
| `training_plans` | `definitions` | training |
| `model_specifications` | `definitions` | model_spec |
| `model_specification_revisions` | `revisions` | model_spec |
| `plan_revisions` | `revisions` | training |
| `tasks` | `tasks` | 按原身份迁入，核验父级关系 |
| `task_attempts` | `attempts` | 日志与指标原件归实验 |
| `execution_snapshots` | `experiments` | snapshots，摘要原文不变 |
| `training_state_checkpoints` | `model_versions` | recovery，核验恢复能力 |
| `resource_leases` | `leases` | resource |
| `task_events` | `events` | 按原身份迁入，核验父级关系 |
| `outbox_events` | `outbox` | 按原身份迁入，核验父级关系 |
| `training_runs` | `runs` | train，指标明细进实验 |
| `checkpoints` | `model_versions` | checkpoint，保留 step 和来源 |
| `model_weight_assets` | `models` | 独立权重身份 |
| `model_weight_versions` | `model_versions` | weights，保留远端精确提交 |
| `model_versions` | `model_versions` | model，原权重引用不复制 |
| `eval_dataset_versions` | `dataset_versions` | evaluation |
| `eval_suite_versions` | `revisions` | eval_suite，补 definitions |
| `evaluation_runs` | `runs` | evaluate，逐样本结果进实验 |
| `quantization_jobs` | `definitions` | quantize，补首版规则 |
| `quantization_runs` | `runs` | quantize，实际产出另建 M |
| `release_jobs` | `definitions` | build，补首版规则 |
| `release_build_runs` | `runs` | build，报告进实验 |
| `releases` | `model_versions` | release，交付包及许可证 |
| `release_delivery_jobs` | `definitions` | deliver，补首版规则 |
| `release_delivery_runs` | `runs` | deliver，保留回执 |
| `playground_sessions` | `sessions` | 按原身份迁入，核验父级关系 |
| `inference_records` | `requests` | 按留存策略将持久推理结果归实验 |
| `feedback_candidates` | `feedback` | 按原身份迁入，核验父级关系 |
| `worker_nodes` | `workers` | 按原身份迁入，核验父级关系 |
| `remote_worker_environments` | `environments` | 按原身份迁入，核验父级关系 |
| `remote_worker_operations` | `runs` | remote_operation，凭据不入湖 |
| `plugin_versions` | `extensions` | plugin，实现登记 C |
| `worker_plugin_installations` | `deployments` | 补 installations |
| `project_plugin_bindings` | `bindings` | plugin，引用 C |
| `gate_results` | `gates` | 保留精确 subject 和 waiver |
| `audit_events` | `audit` | 按原身份迁入，核验父级关系 |
| `suites` | `code_sources` | suite |
| `suite_package_imports` | `maintenance` | suite_import |
| `suite_versions` | `code_versions` | suite，注册状态进 extensions |
| `suite_components` | `extensions` | components 保留 ID，冻结规范进 C |
| `worker_suite_deployments` | `deployments` | 按原身份迁入，核验父级关系 |
| `suite_installations` | `installations` | 按原身份迁入，核验父级关系 |
| `suite_operation_plans` | `maintenance` | suite_plan |
| `suite_operations` | `operations` | 按原身份迁入，核验父级关系 |
| `suite_operation_items` | `operation_items` | 按原身份迁入，核验父级关系 |
| `suite_config_revisions` | `revisions` | suite_config，补 definitions |
| `suite_environment_leases` | `leases` | installation |
| `suite_service_requests` | `requests` | suite_service |

### 5.2 跨表转换规则

1. 用离线迁移清单记录旧表、旧 ID、目标表、目标 ID、字段角色、序号及摘要。键碰撞按旧表和 ID 确定性改号，重写活动引用。快照正文不改，旧引用通过 E 的 original_ref、角色和版本映射解析。没有可靠映射的原可重跑输入阻止切换。清单不作为运行时资产表。
2. 原模型、Tokenizer、评测集、训练派生物等只有版本记录时，先依据明确来源建立父身份。无法证明属于同一实体时独立补父，绝不因同名合并。旧当前版本指针若不同于最高版本，按原值填入同一实体的 default_version_id，不自动升级历史选择。原规则只有定义时生成首个 revisions，只有版本则补 definitions。
3. 从业务字段反查 artifacts 与 artifact_locations。原件核对长度和 SHA-256，按消费者写入 dataset_files.payload、model_files.payload、code_files.payload、experiment_files.payload 等实际 FILE 列。支持目录角色和确定顺序，拒绝越界与重复路径。旧归档保持原字节。同湖复用已导入的类型化 FILE 值；不按哈希合并业务对象。盘点覆盖无消费者制品，归属不明时保留原件并列为阻塞，不能擅自删除。
4. 原本外部引用的内容按源授权物化或在 D.params、M.config、C.manifest 明确记录脱敏来源、固定修订及可用性。仅在远端的唯一原件必须先取回或确认外部来源语义。已缺失历史记录标明缺失，不能伪造空内容。可重建缓存按新版本重新登记或重建。
5. 原工作流、计划、模板、配方、方案和插件绑定按类型还原到 revisions.spec、extensions 或 bindings。重建混合成员顺序与配比，监督语料保留模板、掩码及配对。已编码分片直接导入，禁止重新分词替代迁移。
6. 原检查点、完整恢复包、模型登记、独立权重、量化输出和发布包分别保留版本身份与明确依赖。无产出的失败运行仅迁运行及已有实验事实。量化 Gate 保留旧 subject_id 对应运行，不套用基础模型结论。多模型交付若只是封装，E 引用各 M，包放 experiment_files，安装程序归 C，无需伪造单个模型。
7. 优先沿原 lineage_executions 合并实际执行、尝试、输入输出和冻结阶段。一次尝试无法定位时保留原边界与缺失原因；旧事实不足不虚构成功。相同任务多个尝试不能合并。日志、评测和指标保留事件顺序及摘要。凭据、会话令牌和不允许保存的内容禁止入湖。

### 5.3 一次性停机操作

| 次序 | 操作 | 退出条件 |
|---|---|---|
| 1 演练 | 在现有维护入口规划离线导入。拿一致副本预演，盘点字段、类型、引用、缺失、容量和最大分片 | 每个旧字段有去向、派生规则或明确处置，报告不存在未解释损失 |
| 2 停写 | 维护互斥，停止领取和新写入，等在途工作结束，暂停清理，关闭写连接 | 原 SQLite、配置、原件和必要外部来源已备份，可恢复 |
| 3 新建 | 原库不动，另建目标 SQLite 与独立新湖，生成 ID 映射 | 主键无冲突，旧对象归属可追 |
| 4 装载 | 先导项目、规则、D/M/C 身份；再导版本、内容、实验；最后导运行、绑定和配置指针 | 循环引用按预分配键或延迟约束处理，导入后外键检查通过 |
| 5 检查 | 重启后回读全部受管原件，逐类比较 ID 集合、文件摘要、样本顺序、版本、绑定、直接血缘、快照和 Gate | 新增缺失、错绑、未解释重复和摘要差异均为零 |
| 6 切换 | 一次切换程序和配置，先只读验证，再开放写入 | 项目选版、训练输入物化、历史模型定位、局部重跑预检均通过 |

开放写入前任一步失败，恢复旧配置与应用，保留失败目标供诊断，在空目标重试。开放写入后旧备份不含新数据，不能直接回切。优先从新环境成套备份恢复，若需降级先导出增量。日常停机备份同时复制 SQLite、湖 Catalog、Parquet、对象目录、配置和兼容扩展。旧原件不自动删除。

## 6. 实施顺序与验收

- 验证自编译 DuckLake 和平台 DuckDB 1.5.6 的加载兼容性。已验证范围是 WSL Linux x86_64、单进程多连接、本地元数据。若 Windows 无法内嵌，则由已有 Supervisor 管理唯一兼容宿主。Worker 不各自挂载湖。可直接访问时解析 FILE 路径读取原件，只有消费环境确实需要时才物化缓存。
- 隔离湖实测 FILE、多行分片、CONTENT 类型往返、最大模型分片、区间读、回滚、压实、旧读者和重启。数据集文件只能通过授权的领域查询访问。原用户 SQL 不得直接使用可写宿主权限。
- 用真实副本跑 D1 到 M3 的完整例子，检查项目 A 冻结旧版、B 使用新版、删除项目后资产仍可用、共享内容在退役一个版本后仍可读。注入湖已提交但任务未确认、磁盘满、迁移中断和远端原件不可达。
- 复用全局目录、分层血缘、上游追踪、Checkpoint 兼容性和发布检查测试。增加真实恢复训练、精确量化 Gate、备份异机恢复、完整迁移回退测试。验收后才同步当前状态文档。
## 7. P0 本地接入范围

独立开发分支先固定自定义 DuckLake 的源码、构建依赖版本与受管对象测试，运行时文件本地隔离。用独立临时湖验证四实体的 FILE 字段、版本复用、快照和 GC，不改变现有控制面默认连接。后续业务接入前必须确认宿主 ABI 与单实例约束。

## 8. 本地数据集文件行迁移

停用旧写入端，在独占湖目录上首次打开时检查表结构。空湖直接建新表。旧湖在一个事务中展开旧 files，逐项保留 FILE、角色、逻辑名和顺序。校验成员数量、键和 FILE 身份后移除旧列。无法映射的旧内容表和混合结构阻止升级。失败回滚，重启按结构识别，禁止双写。不复制对象，不重建版本、SQLite 绑定或实验。迁移后重启核对预览、版本、文件身份与项目绑定。

新导入按冻结清单核验原始字节，版本、文件行和导入事实原子写入。读取时检查任务、版本与摘要，仅将实际路径交给本机 Worker 的受限 DuckDB。保留查询校验、超时、分页和标注。验证空湖、旧湖升级、失败回滚、重复提交、多文件 Parquet 和没有本地缓存时的直接读取。

## 9. 数据集和版本删除

仅从全局数据目录发起。DELETE /api/dataset-versions/{version_id} 只处理目标版本。DELETE /api/datasets/{dataset_id} 先检查全部版本，任一占用则整次拒绝。单独删除最后一版时提示改用删除数据集，以免连带删除身份。删除当前版本时回退到剩余最高版本，同步恢复来源和状态。湖内默认指针只指向仍存在的湖版本。保留其他版本号和绑定。

- 项目绑定、活跃导入与读取、训练、工作流、混合、下游派生、监督数据、Tokenizer、编码语料和训练计划等强引用返回 409，列出阻塞原因。已结束的预览、导入任务和实验事实只作追溯。任务删除与项目解绑不触发资产删除。
- 控制面串行化依赖检查与新的绑定、任务提交。SQLite 只查询运行依赖，不删除资产行。DuckLake 检查版本归属、下游 sources 等资产依赖，在同一湖事务中按精确 ID 删除 dataset_files、dataset_versions，按范围更新默认版本或删除 datasets。依赖存在或事务失败时不产生部分删除。
- 资产删除以湖事务提交为准。SQLite 可独立记录审计事件，审计不决定资产是否存在。任务和实验保留历史引用，历史引用不作为有效 FILE 引用。不得依赖 SQLite 中的资产 ORM、Artifact 登记或第二次提交来完成删除。
- 不按路径、摘要或 FILE 值删除，不主动过期快照，不触发 GC，不清理源文件或其他版本的同一引用。物理回收仅由 DuckLake 管理。
- 隔离湖覆盖共享 FILE、下游引用、项目占用、活跃任务、已完成查询、默认版本回退和整集删除。用临时 SQLite、临时湖和独立 Worker 验证，不在现有样例上做删除测试。
