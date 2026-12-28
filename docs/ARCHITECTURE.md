# ForgeLM 技术架构

## 2.0 分支当前状态

默认入口为 llm_platform.main，使用 v2.app.create_app。启动需要显式配置独立的 LLM_PLATFORM_DUCKLAKE_ROOT，Windows 通过 LLM_PLATFORM_DUCKLAKE_EXTENSIONS 指定 MSVC Release 扩展目录。控制库固定为湖目录同级 control.db，独立运行单个 API 进程，默认端口 8100。开发前端端口 5174，构建输出 apps/web/dist-v2。旧入口移至 llm_platform.legacy，独立用于历史回归。

Windows 独立实例的 scripts/start.ps1 调用 scripts/start-control-plane.ps1，仅启动 V2 Supervisor。默认源码位于实例根目录的 source 子目录，可显式指定 InstanceRoot。Python 环境位于 runtime/platform，扩展位于 runtime/windows-msvc-x64。启动时指定本实例的 Python 搜索路径，禁用用户包，检查前端 dist-v2 和湖目录。

自动调优时 Worker 使用平台训练运行时启动 Python 入口。子解释器通过请求中的 runtime 字段接收同一份引导模块，实际计算环境返回模块摘要与可选依赖探测记录。只缓存进程内依赖可用性，设备与输入检查仍逐次调用。

训练程序从请求的 performance 字段读取模式、工作目录内的公共性能模块文件名和 SHA-256。该模块提供候选探测、显存和数值校验及吞吐选择。受信任入口负责提供等价候选、还原探测状态并采用选定配置。自动模式在预检和启动时检查扩展能力，检查点和最终提交前校验 performance_result。失败提示仅附加可识别的异常类型和入口行号。

v2/control.sql 定义 28 张控制表。v2/runtime.py 调度独立本机子进程，v2/publication.py 串行提交湖事务，主模式使用 lake/schema.sql 的 11 张表。训练和评测明细按需使用 details 模式。运行时读取器通过版本解析成员。控制库不保存资产清单。旧控制面未迁移。

启动时按控制表字典检查 SQLite，并用原生引擎比对湖主模式的表、列、类型和可空性。D、M、C、E 各自拥有文件成员表，每行一个非空 payload FILE。Windows 的 Python 读取器固定为 DuckDB 2.0.0，PRAGMA version 返回的 source_id 为 d54cbbe3df，与定制 DuckLake 使用的 DuckDB 子模块一致。Windows API 使用同一官方 Python wheel，在独立的管理实例上校验平台、版本、源码标识和两个文件的 SHA256，再按绝对路径依次加载 HTTPFS、DuckLake。只有管理实例允许未签名扩展，自动安装和自动加载关闭。一个实例共享四个读连接和一个写连接。写事务内读取沿用写连接。版本详情和血缘在独立读快照中查询，备份与关闭等待在途读取结束。部署及验收见[Windows MSVC 接入](changes/2026-12-27-msvc-wheel.md)。Worker 不挂载湖，按精确输入解析 ducklake_file_path，预览由受限 DuckDB 读取器解析原件。受信程序可在任务目录按逻辑文件名暂存输入。

资产目录 GET /api/catalog/{family} 在湖内按创建时间和版本 ID 倒序分页。limit 默认 50、上限 100，q 按名称做字面子串匹配。使用 next_cursor 作为下一次请求的 cursor，保持类别、项目和筛选条件一致。items 只返回本页相关身份。工作流通过项目绑定的 include_asset=true 按需查询版本摘要。

Windows 上每个 V2 API 实例拥有独立的 Job Object。进程池 Worker 在执行任务前加入该组，启动的子进程默认继承归属。正常退出先停止调度并等待进程池关闭。API 被强制终止时，系统关闭最后一个作业句柄，回收该实例的 Worker 进程树。Supervisor 重启仍会拒绝存在运行中或排队任务的请求。

工作流冻结修订与输入，按节点输出定位下游版本。湖事务提交后，确认失败按执行身份和输出摘要核验。检查点按阶段独立提交。控制面串行检查绑定、运行占用和删除，物理回收由 DuckLake 执行。备份在没有活动任务时创建。

下文记录原系统实现，不能用于推导 V2 数据结构。实现范围见[当前开发记录](changes/2026-12-27-v2-runtime.md)。

---

## 模块

| 路径 | 职责 |
|---|---|
| `apps/web` | React/TypeScript 界面，Vite 构建 |
| `apps/api/llm_platform` | FastAPI 控制面、领域服务、数据库模型 |
| `apps/api/alembic` | 数据库迁移 |
| `apps/worker/llm_platform_worker` | 独立 Agent、适配器、进程执行与事件回传 |
| `packages/llm_platform_core` | 协议、状态、校验与共享数据逻辑 |
| `packages/forgelm_plugin_sdk` | 套件开发、打包、任务和服务协议 |
| `examples/plugin-suites/text-tools` | 无模型依赖的插件示例 |
| `scripts` | 安装、启动、Worker 引导与既有迁移入口 |
| `tests` | 平台单元、契约、集成与进程级端到端验证 |

公开源码不包含 `model_sources`、MicroLM 套件、模型权重或私人工作流配置。

## 制品与执行记录

| 层次 | 主要对象 | 记录内容 |
|---|---|---|
| 业务版本 | `DatasetVersion`、`CodeVersion`、`ModelVersion` | 数据、可执行代码和模型各有独立身份。代码版本关联源码快照和入口，模型版本可关联来源 Checkpoint、父模型与权重版本 |
| 执行 | `ExecutionSnapshot`、`LineageExecution`、`LineageAssetRelation` | 快照按任务、尝试和阶段记录内容与摘要。血缘关系用资产类型、ID 和角色连接执行与输入输出 |
| 文件内容 | `Artifact` | 保存内容哈希、大小、类型、可用状态，以及已知的生产任务尝试 ID |
| 存储位置 | `ArtifactLocation` | 关联制品 ID，分别记录存储类型、URI、Worker、可用状态和最近验证时间 |

例如，项目通过 `ProjectDataBinding` 绑定全局数据版本，远端物化可以为其制品增加存储位置。增加副本不会产生新数据版本。清理副本时还需检查引用和读取租约，不能仅凭内容哈希判断能否删除。

上游查询优先采用实际生产记录，缺少记录时按领域对象的显式引用补充来源。局部重跑由 `training_execution_scope.py` 检查执行范围外的直接依赖，读取历史节点的输出快照并校验所引用的版本和制品。通过检查的边界节点记入 `reused_node_ids`，与本轮实际执行的节点分开记录。

## 控制与执行

浏览器通过 REST/SSE 访问 FastAPI；SQLite 保存元数据，制品库保存受管理文件，外部制品位置记录保存 Worker 可访问的来源。Supervisor 持有控制面进程并提供单实例启动保护。

任务使用 Task/TaskAttempt、租约、期望状态与观察状态协议。Worker 注册能力、领取任务、回传事件并提交完成结果。模型代码、参数、数据和产物通过领域对象关联，而非直接操作业务数据库。

控制面启动时在调度前通过 `consolidate_catalog` 将五类存量数据资产转归全局目录，按原项目逐版本补齐 `ProjectDataBinding`，并记录审计事件。同名资产用原项目标识区分。版本 ID、文件位置、历史任务和项目训练索引保持不变。项目工作流通过绑定校验输入，全局目录管理数据输出。编码语料和读取索引按项目及分词器配置冻结。

训练实例使用现有 DAG 和 Node Execution；新模型通过项目代码导入与通用命令适配器，或现有套件节点接入。不为模型另建调度器。

模型下游页面通过 `model` 查询参数传递精确身份，并在当前项目模型列表中校验；模型仓库与 Playground 复用前端 Worker 声明匹配逻辑。发布路由提供项目内只读 `release-gates` 候选查询，复用发布源解析。候选查询及发布配置校验共同要求 Gate 类型为 `release`，且对象匹配精确模型版本或量化运行；量化产物不继承基础模型的检查结论。提交、预检及运行继续使用原发布流程，无新增数据表。

## 模型源码与外部运行时

主 wheel 只包含 API、Worker、core 与 SDK。模型仓库独立维护，通过现有导入入口冻结为 CodeVersion；平台不会将临近磁盘目录中的私有模型代码自动补进 Python 导入路径。

基础 Worker 的 release 标识由平台 wheel、引导脚本、监督脚本与部署选项决定，不读取模型仓库的 requirements。远程引导配置为 `base`、`data`、`inference`；WSL 基础安装不携带特定模型实现。

历史 MicroLM 格式的推理、评测及导出兼容桥仍保留，运行时必须由管理员另行提供；它们不包含模型结构、优化器或 Trainer 实现。公共目录不登记内置 MicroLM 套件及量化实现。训练性能协议中保留的引擎身份检查不是模型实现。

Python 训练启动桥保留可选 FLA 依赖探测缓存。单阶段 SFT 显式启用自动调优时，Core 枚举保持累积和重算设置的合包候选，Worker 按 Transformers Trainer 循环、单卡 BF16 和打包字段判断兼容性。优先复用可调用的融合线性交叉熵模块，缺少兼容模块时用公开 logits 分包计算移位交叉熵，保留逻辑槽位和文档边界，无模型名称或私有模块依赖。完整合包没有通过的提速候选时，在同一预算内测试仅合并前四分之三或前一半逻辑包，其余包独立计算。候选按显存和数值检查筛选，具备独立数据包及足够主存时额外验证并回滚 AdamW 更新。本机 WSL 优先从同机 Windows 控制面回环接口 `/api/local/host-memory` 读取物理可用内存，失败时回退到 PowerShell。与 Linux 有效可用量取较小值。宿主容量未知时保留严格梯度门槛，记录探测来源及跳过回滚验证的原因。报告写入运行目录 `runtime/sft-autotune-step-*.json`。融合反向显存不足时在提交前按原包重算该步。其他引擎沿用自身优化机制。

## 套件边界

API 静态检查包清单、Schema、依赖锁、哈希与组件元数据，不在控制面导入套件代码。Worker 在独立环境安装、校验并调用固定 entry point；任务冻结包版本、输入与配置。

套件服务通过 Worker 的回环端口和本次令牌提供请求、流事件与取消。依赖隔离和进程树回收不构成安全沙箱，安装前必须信任来源。

## 部署与存储

默认监听 `127.0.0.1:8000`，开发 Web 服务监听回环地址。远程 Linux Worker 使用 SSH 部署及 Agent 反向隧道；此通道不等于开放普通管理 API 的鉴权。

默认控制面状态位于 `.llm-platform`；Worker 项目工作区、运行目录和外部数据有各自归属。新安装和测试不得复用私人生产数据库或数据目录。

存储治理复用 StorageScan、StorageInventoryItem、StorageCleanupPlan/Item 和 `builtin.storage-maintenance`。全量盘点在项目根之外分区统计统一根目录，共享项不归属任意项目；备份候选使用可空 project_id，复用数据清理执行器的指纹及执行前策略/引用校验。目录遍历不跟随链接，Windows 使用扩展路径处理长路径和 WSL 文件名。

项目保留参数存于现有 Project.storage_policy；平台共享缓存/备份策略通过 `/storage/maintenance-policy` 写入平台 `config/storage-policy.json`，原子替换并登记审计。副本消费者通过冻结任务输入、版本依赖、活动流程快照及位置引用解析，宽限期基于相关消费者。维护仍由既有协调循环调度并使用同主机租约互斥；回收任务领取时刷新策略和引用，要求 Worker 能力 `storage.retention.v1`。旧 Worker 不执行普通缓存/副本回收；模型删除保留其独立协议。上传异常会清除本次暂存文件，不扫描删除未知历史文件。

租约、训练尝试和存储维护的后台协调周期在工作线程中使用独立 Session 顺序运行，避免大规模盘点准备或 SQLite 等待阻塞 HTTP 事件循环；应用退出仍等待当前周期结束。

运行时迁移路径视图按迁移日志的版本建立前缀索引，每个任务只读取一次索引，优先匹配最长完整路径前缀。存储维护允许历史保护路径已不存在，仍转换路径参与保护；普通任务继续检查迁移目标存在，维护删除仍执行指纹和引用复检。

项目换盘扩展现有 `/storage/relocations/preview` 的 `workspace` 范围，使用同一迁移计划、执行器、内容校验及审计，不新增数据库表。仅搬迁统一根下独占的项目目录或已有迁移记录确认的项目目录；预览及执行检查归属、目录重叠、位置登记与安全暂停状态。路径日志的项目标记让统一根外的项目继续使用平铺布局，控制面制品、运行目录及盘点共用该解析。任务领取向本机 Worker 发送已迁移目录，Worker 核对共享日志并处理 Windows/WSL 盘符；远端仍使用原项目存储键和自身根目录。迁移项目任务要求 `storage.project-relocation.v1`，旧 Worker 等待升级；本机调度改查目标盘的可用空间。

全局维护入口与 Worker 分配锁互斥，等待已接收的业务写请求完成后登记迁移锁；维护及中断期间 HTTP 中间件拒绝新的业务写入（包括制品上传），保留读取、Worker 心跳/注册/领取、卸载推理及迁移继续入口。领取仍由迁移锁返回空任务。该机制面向单控制面，不能阻止平台外进程直接写磁盘；复制和删除阶段继续以指纹及内容校验检测变化。

SQLite 只支持当前单控制面部署模型。没有内置用户权限、强沙箱、S3 制品后端或通用分布式 Launcher。公网或不可信共享网络不能直接访问管理 API。

生产 Web 静态文件由控制面提供。源码安装须执行前端构建；Python wheel 单独安装不等于完整 Web 应用部署。

母知识整组对话在知识生成节点上冻结关系 JSONL 与母知识 CSV 两个数据版本，Worker 按母知识 ID 对齐后经 vLLM 生成。逐节点保存可恢复批次，最终 JSONL 每行仅含 parent_id、subknowledge_ids 和 messages。

36组模式在同一原生生成任务内先保存模型写出的独立台词，再以完整对话及来源表逐组核对。事实审查记录保存在生成报告；遇到受质疑的事实可单组修订并重审。平台重试同一冻结任务时可从该任务已有的完整初稿恢复审核。

parent-dialogue-v5 将每组的目标轮数和事实登记结构冻结到解码约束中。台词和事实登记同次返回，Worker 只解析、查重并登记候选数据，不发出二次审核或修订请求。
parent-dialogue-v5 在异步 vLLM 入口按剩余输入数限制并发，通过 bounded_map_unordered 持续补充请求。Worker 统一请求仅解码阶段捕获 CUDA Graph，预填充预算为 512 tokens。报告记录调度窗口、请求的图捕获尺寸与本次返回的生成 token 数，实际捕获以引擎日志为准。
单次长对话将冻结的 single_pass_kv_dtype 传给 vLLM，报告记录引擎的缓存类型及容量。单次解码用共享正则限制每句 1 至 160 字符，首轮重复惩罚最低为 1.08，bad_words 拦截已知循环片段，并使用 RepetitionDetectionParams 检测连续重复 5 次的 1 至 32 token 片段。命中时保留原文、上报 repetition_stops 并走校验重试限制。零重试且长度策略为 skip 时，循环、截断和对话校验失败记录写入跳过日志。零重试恢复时，对已验证断点所对应尝试中落盘但未登记的原始输出直接复核，避免重复请求。
Worker 初始化后读取 kv_cache_size_tokens，以首批最长提示词和每轮 45 个输出 token 的经验估算限制提交窗口。缓存信息缺失时最多两路。该估算不削减冻结的最大输出长度。重复检测触发后，仅在本条重试中将可识别的重复后缀通过 bad_words 约束。

## 2.0 分支的湖存储试点

源码部署可在独立测试实例配置 LLM_PLATFORM_DUCKLAKE_ROOT，指向空的专用目录或同一实例已初始化的湖。不要指向旧测试湖、旧制品目录或生产环境。当前分支的 Windows 存储适配器使用官方 Python wheel 和本地 MSVC 扩展，运行单控制面进程。SQLite、Worker 工作区及制品根同样应独立配置。

services/dataset_lake.py 在首次访问时启动一个串行的常驻 CLI，挂载 forge-v2.db，空湖按 lake/schema.sql 初始化。使用固定 SQL 模板，用户 SQL 只传给现有隔离查询 Worker。导入任务冻结 ducklake_import 选项，本机 Worker 通过统一存储冻结原文件目录。控制面核对文件路径、长度、SHA-256 和整份清单摘要，逐文件插入 dataset_files，每行一个非空 payload FILE，由 dataset_version_id 关联不可变版本，role 为 source，path 保留相对名称。记录索引沿用单独的 records.jsonl.gz，role 为 record_manifest。完成处理在同一湖事务提交 datasets、dataset_versions、dataset_files、experiments，按业务版本 ID 和摘要判断重复。目录与项目绑定通过 SQLite 引用精确版本，并检查湖中的 ID、版本和摘要。旧 snapshot 归档缺失时仍支持从湖恢复缓存。

旧 2.0 试点需停掉旧进程后再打开。首次访问检测到 dataset_versions 的旧 files 列时，在湖事务中将成员按原 ordinal 展开、核验数量、唯一键及 FILE 版本，再移除 files 和未使用的 relation_name。非空 relation_name、重复路径或新旧布局混用会阻止升级。迁移复用已有对象，不改 SQLite 版本和绑定。旧程序不能直接读取升级后的布局。

新版本分页查询由同机具备 ducklake.local-reader 能力的 Worker 执行。控制面校验回环请求、Worker、运行中尝试与版本摘要，按版本和角色查询文件行。显式指定 split 时只解析对应源文件和记录索引，未指定时由 Worker 按既有优先级选组。通过 ducklake_file_path 解析的路径仅在本次请求中返回。Worker 根据逻辑名选择格式，在独立 DuckDB 连接中仅放行精确输入文件和查询临时目录。查询不再占用湖事务等待 Worker，也不维护文件租约。依赖本机固定存储、已发布版本不可变及活跃任务阻止删除，运行中不能从外部删除或搬迁对象。训练消费尚未接入此接口。

当前 SQLite 仍保留原业务模型、任务、分析、制品和位置记录。两库没有原子提交。完成回调内的同步文件校验和导入可能延长 SQLite 写锁时间。统一存储的冻结目录仍供其他制品消费者使用，预览不依赖该目录。预览来自版本参数，未将全部样本展开成湖表。大规模吞吐、跨进程并发、异常停机恢复与旧库迁移尚未验证。关闭配置不能把已入湖的版本转换回旧格式。

在本分支根目录执行隔离回归。测试使用临时库、随机回环端口和合成语料，显式设置测试开关才运行原生湖用例。

```powershell
$env:FORGE_TEST_LAKE = '1'
python -m pytest tests/integration/test_dataset_lake.py tests/e2e/test_v2_dataset_lake.py
```

数据集删除沿用 DELETE /api/datasets/{dataset_id}，单版本使用 DELETE /api/dataset-versions/{version_id}。SQLite 通过 BEGIN IMMEDIATE 串行化删除、项目绑定和查看器任务提交。控制面检查依赖、记录审计并 flush 验证外键。湖事务校验当前数据集和版本摘要、检查其他版本的 sources，删除精确成员及版本，更新默认版本或删除最后一个湖版本对应的湖身份。导入和手动创建版本时使用审计记录避免重用已删版本号。历史实验保留原始版本 ID。不会调用对象删除、快照过期或 GC 接口。

依赖检查或湖事务失败时回滚 SQLite。在湖提交成功到 SQLite 提交之间异常停机仍可能造成不一致，版本集合或摘要不匹配时停止删除，需核对目录后再处理。该机制仅用于单控制面，不能保护外部绕过平台的并发操作。

当前 DuckLake 的 11 张表中，只有 dataset_files、model_files、code_files 和 experiment_files 含 FILE，每行一个非空 payload。旧版模型、代码、实验的数组和单值文件由 services/lake_migration.py 在首次打开时迁移。数据集版本来源和实验的输入输出仍是业务关系。湖原生本地权重、代码包和实验报告按领域读取与发布，列表仍兼容旧 ORM 记录。现有 SQLite 是旧系统的 101 表结构，完整差距见[逐项审计](changes/2026-12-27-v2-file-contract.md)。
