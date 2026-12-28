# ForgeLM v2.0.0 · 重大架构升级

ForgeLM 2.0 将研发资产与任务调度分开存储。现在可以从一次实验追溯到具体的数据集、模型和代码版本，再由其他项目绑定这些版本。删除任务或解除项目绑定会保留资产。

## 架构变化

- **控制面与数据湖分离**。SQLite control.db 管理项目、工作流和任务状态。DuckLake 管理资产版本、文件成员与血缘，控制面串行发布湖事务，详情查询使用独立读快照。
- **执行边界变化**。V2 由单个 API 进程调度本机子进程。Worker 按工作流绑定解析输入文件，无需挂载整个湖。
- **训练与实验**。工作流可通过节点或 JSON 编辑。训练默认开启自动调优，受信任的执行器须声明 autotune 能力并提交实测结果。未适配的入口可显式关闭调优。

## 从 v0.2.0 升级前

这是独立系统，未提供旧控制库的原地迁移。请保留旧版环境和完整备份，为 V2 新建独立目录，避免复用旧数据库。先导入原件并验证版本、项目绑定和实验血缘，再切换日常工作。需要回退时使用原环境和原数据。

默认入口 llm_platform.main 已切换到 V2，旧入口 llm_platform.legacy 用于回归。显式配置 LLM_PLATFORM_DUCKLAKE_ROOT，control.db 位于湖目录的上一级。Web 构建输出为 apps/web/dist-v2，控制面默认端口为 8100，开发前端为 5174。

本次发布提供源码。Windows 需要另备匹配的 MSVC HTTPFS 和 DuckLake 扩展并设置 LLM_PLATFORM_DUCKLAKE_EXTENSIONS。请参阅 [Windows 接入说明](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/docs/changes/2026-12-27-msvc-wheel.md) 和 [实际架构](https://github.com/CloudGao/ForgeLM/blob/v2.0.0/docs/ARCHITECTURE.md)。仅在可信环境运行，管理 API 缺少内置访问控制。
