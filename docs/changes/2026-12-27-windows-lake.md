# V2 Windows 原生湖接入

此前的 CLI 依赖 WSL、标准输入输出与单连接互斥。交付的 MinGW 扩展和官方 Windows Python wheel 的平台标识不同。使用交付物内置 DuckLake 的 libduckdb.dll，通过 C API 打开独立内存实例并挂载原有 catalog。保持 Python DuckDB 2.0.0 作为 Worker 文件读取器。保持原表、控制库和发布边界。

同一实例分配一个事务写连接、四个独立读连接。写事务内的查询继续走该写连接。关闭与备份等待在途读者，不能让请求接触已释放的句柄。以原生绝对路径定位根目录和 objects，不改进程工作目录。先验证隔离目录、并发读写、失败回滚、备份恢复和现有湖副本。确认后仅重启 8100 服务，核实原件预览及后台进程。

> 本文记录早期 MinGW 方案。当前 Windows 部署请使用 [MSVC 扩展与官方 Python wheel](2026-12-27-msvc-wheel.md)。

## 部署

将定制 Windows x64 交付目录内的全部 DLL 和 licenses 放入独立运行目录。核对 [DLL 摘要清单](../../vendor/ducklake/windows-x64.sha256)。运行二进制保留在 F 盘，不随 Git 提交。PowerShell 示例使用本机 2.0 配置，在仓库根目录执行，已有实例运行时勿重复启动。

```powershell
$env:LLM_PLATFORM_API_HOST = '127.0.0.1'
$env:LLM_PLATFORM_API_PORT = '8100'
$env:LLM_PLATFORM_CONTROL_PLANE_SUPERVISOR_DIR = 'F:/ForgeLM-v2/supervisor'
$env:LLM_PLATFORM_STORAGE_ROOT = 'F:/ForgeLM-v2/storage'
$env:LLM_PLATFORM_DUCKLAKE_ROOT = 'F:/ForgeLM-v2/lake'
$env:LLM_PLATFORM_DUCKLAKE_LIBRARY = 'F:/ForgeLM-v2/runtime/windows-x64/libduckdb.dll'
$env:PYTHONPATH = "$PWD/apps/api;$PWD/apps/worker;$PWD/packages"
& F:/ForgeLM-v2/runtime/venv/Scripts/python.exe -m llm_platform.supervisor
```

旧 Supervisor 仍可从配置的 CLI 路径取父目录，在其 windows-x64 子目录查找库。不会调用 CLI、WSL 或下载扩展。官方 Python wheel 拒绝直接加载 windows_amd64_mingw 扩展。宿主库内置定制扩展，无需禁用签名检查。当前交付为 -O0 开发构建。

备份会等待读连接归还，关闭数据库，再复制控制库、湖、原生库和配套 DLL。恢复时依照 configuration.json 调整根目录和动态库配置，DATA_PATH 指向恢复目录中的 objects。当前只验证了原系统使用相对对象路径的 2.0 本地湖，不保证任意外部绝对路径可重定位。新旧宿主不得同时挂载同一个可写湖。

## 实测

- 旧湖副本在带中文和空格的临时目录打开。两份 FILE 均通过校验。通过导入接口在临时副本追加新版并重启，旧版 12 行和新版 1 行都能正常预览。切换后由 8100 的 Worker 读取原有 12 行，原数据集版本 ID 不变。
- 同一写事务能读取自己的未提交行，四个并行读连接看不到该行，提交后可见。对 8100 发起 8 路并发共 40 次目录和版本详情请求，全部成功。此测试未测定吞吐上限。
- lake/acceptance.py 通过 Windows DLL 验证共享 FILE、CONTENT、压实、历史读者、GC 和 4 GiB 偏移处区间读取。
- C API 返回多语句最后一条结果，结构检查先取差异再回滚。UUID 等复杂类型显式投影成文本或 JSON，避免旧式标量取值接口返回空值。Worker SQL 仍在独立受限读取器内执行。
