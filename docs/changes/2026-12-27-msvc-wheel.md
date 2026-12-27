# V2 官方 Python wheel 直接接入

Windows 将 MinGW 动态库替换为 MSVC Release 交付的本地 HTTPFS 和 DuckLake 扩展。沿用一写四读、管理连接与 Worker 隔离、同一目录及原有表结构。核验受信二进制、源码版本和平台，禁止回退到同名网络扩展。备份包含配套扩展和许可。先在临时湖和原湖副本验证读写、备份、快照与并发，再重启 8100 验证加载路径。Linux 原有动态库入口独立保留。

## 启动配置

使用 Windows x64 CPython 3.11 和官方 duckdb==2.0.0，平台 windows_amd64，source_id 为 d54cbbe3df。将 MSVC 交付包中的 httpfs.duckdb_extension、ducklake.duckdb_extension 和 LICENSE*.txt 放在可信目录。运行二进制不进入 Git。独立启动示例需在 V2 仓库根目录执行，已有实例运行时勿重复启动。

```powershell
$env:LLM_PLATFORM_API_HOST = '127.0.0.1'
$env:LLM_PLATFORM_API_PORT = '8100'
$env:LLM_PLATFORM_STORAGE_ROOT = 'F:/ForgeLM-v2/storage'
$env:LLM_PLATFORM_CONTROL_PLANE_SUPERVISOR_DIR = 'F:/ForgeLM-v2/supervisor'
$env:LLM_PLATFORM_DUCKLAKE_ROOT = 'F:/ForgeLM-v2/lake'
$env:LLM_PLATFORM_DUCKLAKE_EXTENSIONS = 'F:/ForgeLM-v2/runtime/windows-msvc-x64'
$env:PYTHONPATH = "$PWD/apps/api;$PWD/apps/worker;$PWD/packages"
& F:/ForgeLM-v2/runtime/venv/Scripts/python.exe -m llm_platform.supervisor
```

旧 Supervisor 可通过旧 CLI 或 DLL 配置推导同级 windows-msvc-x64 目录。无显式配置时默认在 vendor/ducklake/runtime/windows-msvc-x64 查找。控制面从 services/native_lake.py 的 EXTENSIONS 读取受信摘要，在加载任一模块之前核对两个文件。更换构建需先复核交付包和功能，再更新固定摘要。无效包会阻止启动，不回退到其他引擎。受限 Worker 不继承管理连接的扩展权限。

备份将两个已校验扩展和许可放在 runtime 目录。恢复时根据 configuration.json 中的 lake 和 extensions 设置两个绝对路径。恢复旧备份时单独提供已校验的 MSVC 包。不要让两个进程同时以可写方式挂载同一湖。

## 验收

- 在空湖和既有 2.0 湖的临时副本验证。后者追加版本并重启，旧版 12 行、新版 1 行，成员验证无损坏。
- 测试覆盖扩展哈希拒绝、管理连接与普通 Python 连接隔离、四连接并发读及写事务可见性、失败回滚、备份恢复、进程重启和业务链路。运行 lake/acceptance.py，FORGE_TEST_SHARD_BYTES 设为 4294967296，验证共享 FILE、CONTENT、压实、历史快照、GC 和大偏移读取。
- 在 8100 进程模块中核对 _duckdb、HTTPFS 和 DuckLake 的实际路径，无 MinGW libduckdb.dll。八路并发共 40 次目录和详情读取均通过。现有 12 行可预览。未对远程 S3 或生产吞吐做验收。
