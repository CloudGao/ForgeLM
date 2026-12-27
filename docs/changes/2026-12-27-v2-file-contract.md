# 2.0 文件行契约与架构核对

依据 [2.0 目标](../ARCHITECTURE_V2.md) 和 [详细字典](2026-12-26-ducklake-assets.md) 第 2 至 5 节。只针对独立试点工作区和运行目录。

## 先定数据契约

从字典核对 11 表及列、可空性、类型、文件归属。每个领域只有成员表的 payload 是非空 FILE。版本来源、实验输入输出与快照是关系或执行信息，不放文件。模型、代码、实验的文件按所属版本或实验、角色、相对路径、顺序写入。在提交前校验身份、重名、顺序和有效引用，读取按领域及精确 ID 过滤，实际地址不入业务字段。

## 迁移与验收计划

支持数据集仍含 files 的旧七表湖和已拆出 dataset_files 的八表湖。停写，按结构判定。一个湖事务内创建成员表，将每个数组元素和非空单值列转为一行，以来源组和原序号确定顺序。原单值列缺少逻辑名时使用列名，保留角色及 FILE 身份。不重导、不复制、不运行 GC。逐成员核验后才移除旧列。混合结构或无法无损映射时停止，重启可重复检查。先测试临时湖，再核对 2.0 实例迁移前后版本、引用和预览。

## 现状审计基线

修改前旧湖 DDL 只有 8 表。除了数据集之外，模型、代码及实验仍把文件嵌入所属行。数据集导入直接写 experiments.reports 空数组。模型及代码的旧业务入口查询 SQLite ORM。控制面是否完成重构、现有入口是否接入、湖层迁移是否通过分别验收，不将表存在当作业务覆盖。

## 验收结论

**实际的 2.0 试点尚未整体符合目标。** 本次验收将湖表结构、具体业务路径和控制库分开判断。没有为适配旧功能改动目标字典。

| 检查项 | 实际情况 | 判断 |
|---|---|---|
| 湖目录 | 通过 duckdb_columns() 核对 11 表、125 列的名称、类型和可空性。只有四张成员表各有一列 payload FILE NOT NULL | 与第 3 节一致 |
| 旧湖升级 | 七表、八表临时湖覆盖数组、标量、同一对象多次引用和错误回滚。实际 2.0 八表湖有一个数据版本、两条成员、一条实验，没有旧模型和代码记录。迁移后两次打开核对原 FILE 版本、内容、版本号和实验数 | 实际数据及临时构造的旧数据分别验证 |
| 数据集 D | 原文件与记录索引各一行，预览由 DuckDB 直读。routers/data.py、routers/catalog.py、services/dataset_lake.py 仍以 SQLite Dataset、DatasetVersion 和 Artifact 作为导入、目录或删除的前提 | 文件布局通过，资产归属未通过 |
| 模型 M | 新本地权重上传向 models、model_versions、model_files 和实验表写入。模型页按精确版本列出、下载。HF 下载、训练产物、Checkpoint、Tokenizer、模型发布与项目消费仍使用旧模型 | 本地上传与读取通过，未覆盖全部业务 |
| 代码 C | 上传代码包和独立依赖锁写入 code_files，代码源和版本可从湖中列出。Git、本地目录的任务导入和旧训练入口仍依赖 CodeVersion ORM | 上传链路通过，训练消费未切换 |
| 实验 E | 新上传按一次操作写实验，导入报告单独占行；数据集导入也写实验。训练、评测与旧血缘服务仍使用 TrainingRun、EvaluationRun、LineageExecution 等旧表 | 未统一 |
| SQLite | 只读检查试点 demo.db，排除 sqlite_* 和 alembic_version 后为 101 张表。表名集合与第 5.1 节的 101 张迁移源表完全相同。与第 2 节目标 28 表仅 projects 和 tasks 同名，两者字段均不相同 | 未通过，仍是迁移源结构 |
| 发布与删除 | 湖原生上传在单个湖事务内提交且不创建 SQLite 资产副本。数据集删除仍先刷新 SQLite 再提交湖，最后提交 SQLite | 数据集仍有跨库提交窗口 |
| 文件生命周期 | 新上传使用受控暂存目录，成功或失败后清理暂存。已提交的对象由 DuckLake 管理。旧 Artifact、位置、独立缓存仍存在 | 未切换全部生命周期 |

### 对照证据与复验

- [详细表字典](2026-12-26-ducklake-assets.md)、[建表 SQL](../../lake/schema.sql)、[结构与迁移测试](../../tests/integration/test_v2_schema_contract.py)。测试直接解析设计稿的列定义，对照 DDL，并用真实引擎验证迁移后的表结构。旧布局仅保存在测试夹具和只读迁移输入中。
- [迁移实现](../../apps/api/llm_platform/services/lake_migration.py)和[领域文件服务](../../apps/api/llm_platform/services/lake_assets.py)。原数组按来源分组、原 ordinal 排序。标量没有逻辑名时以原列名作为角色和路径。迁移不重新导入对象；重复键、非法路径或结构冲突中止迁移。未验证旧快照过期后的实际空间回收。
- [SQLite 初始化](../../apps/api/llm_platform/database.py)仍运行原 Alembic；[ORM](../../apps/api/llm_platform/models.py)仍有资产表。projects 缺少 settings；tasks 缺少 run_id、node_run_id、desired、observed、phase，不能只按同名表判断合规。
- 启用 FORGE_TEST_LAKE=1，配置兼容 CLI 后运行 pytest 的 test_v2_schema_contract.py、test_dataset_lake.py 及 test_v2_dataset_lake.py。旧湖升级须使用支持新结构的程序，旧二进制不可重新挂载升级后的库继续写入。

### 剩余工作按数据库边界验收

1. 依据第 2 节独立建控制库，对照第 5 节迁移系统运行数据和绑定。不要在现有 101 表上继续扩展同义表，也不能在消费方切换前删除旧表。
2. 使数据目录和绑定直接解析湖版本，移除 SQLite 资产镜像及以 Artifact 为发布条件的路径。验证目录、重试、删除和项目复用无需第二份资产记录。
3. 按第 4 节迁移其余生产者和消费者。训练和评测必须从精确输入版本解析文件，以真实执行链验证每一步的实验、产物、依赖和恢复能力。
