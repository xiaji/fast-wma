# Fast-WMA MCP Server (MVP) 设计文档

- **状态**：MVP 方案已确认（含 8 个核心 Tool 与 CI 协议集成测试）；2026-12-02 按设计-代码核对结果修订（事件循环阻塞、`stdio` fd 级隔离、远程鉴权 fail-closed、同目标作业冲突、进程生命周期等）
- **目标仓库**：`whitematteranalysis` (`fast-wma`)
- **适用版本**：`>= 0.4.x`（整个包要求 Python `>= 3.10`，2026-12-03 起；核心模块保持无 `torch` / 无 `mcp` 可导入）
- **SDK 行为核对基线**：`mcp==1.30.0`（FastMCP 同步工具调度、`stdio_server` 流绑定、DNS rebinding 默认值均以该版本源码为准；2026-12-03 在 fan93 端到端 GPU 验证与 GitHub CI 中使用该版本。下限 `1.27.1` 的源码同样核对过）

---

## 1. 背景与目标

`fast-wma` 已具备无 GUI 的纯 Python SDK（`whitematteranalysis.pipelines`）、结构化 CLI 诊断（`wma doctor --json`）与标准化质控输出（`qc_summary.json`）。本设计旨在在当前仓库内以**可选扩展（`[mcp]`）**形式提供最小可用版本（MVP）的 **Model Context Protocol (MCP) Server**，使本地与远程 AI 客户端（Claude Desktop、Cursor、Antigravity、Web Agent 等）能够安全、结构化地调用白质纤维束分割能力。

### 1.1 MVP 目标
1. **双传输支持**：同时支持本地 `stdio` 模式与远程 GPU `streamable-http` 模式。
2. **核心闭环工具集**：覆盖「环境探查 → 图谱校验 → 目录发现与数据检查 → 单被试分割（默认异步，支持同步）→ 作业列表与进度/日志查询 → QC 结果读取」完整闭环（**8 个 MCP Tools**）。
3. **长任务友好**：针对数十秒至数十分钟的配准/聚类耗时，提供默认异步提交（`async_mode=True`）+ 作业列表/轮询查询机制，避免客户端请求超时。客户端断连后找回作业句柄仅在 `streamable-http` 模式成立；`stdio` 模式下服务进程随客户端退出，运行中作业随之终止（见 §5.5）。
4. **常驻性能复用**：利用 MCP Server 长驻进程复用 `ORGParcellationPipeline`（保留已加载的 spectral atlas 与 GPU tensors）。
5. **零侵入与易拆离**：业务层与 MCP 协议层解耦、依赖完全隔离；不安装 `[mcp]` 时对现有 CLI、SDK、无 `torch` 环境零影响；未来如需独立成跨工具神经影像 MCP 仓库，可直接抽离。

### 1.2 明确非目标（留待 Phase 2）
- 批量被试工具（`wma_parcellate_batch`）与独立变换固化工具（`wma_harden_transform`）。
- 作业取消（`wma_cancel_job`）、主动清理图谱显存缓存（`wma_clear_pipeline_cache`）与跨进程重启的数据库持久化（MVP 使用内存作业表 + 落盘的 `qc_summary.json`）。
- OAuth 2.0 / 多租户用户体系（MVP 远程 HTTP 仅提供静态 Bearer Token + 绑定地址/目录白名单保护；非回环地址监听时 Token 为必选项，见 §6.2）。
- Slurm / Kubernetes 等外部作业调度集成。

---

## 2. 总体架构与模块边界

### 2.1 分层架构

```mermaid
flowchart LR
    ClientLocal["Local MCP Client (stdio)"] -->|JSON-RPC stdio| Server["whitematteranalysis.mcp.server (FastMCP)"]
    ClientRemote["Remote MCP Client (HTTP)"] -->|Streamable HTTP + Bearer Token| Server

    Server --> PathPolicy["PathPolicy (路径白名单校验)"]
    Server --> Core["whitematteranalysis.mcp.core (同步查询与封装)"]
    Server --> Jobs["whitematteranalysis.mcp.jobs (单线程队列 + Pipeline LRU 缓存)"]

    Core --> CLI["wma.cli.collect_doctor_info"]
    Core --> Atlases["wma.atlases.resolve_atlas"]
    Core --> IO["wma.io.read_polydata & wma.transform.has_tensor_arrays"]
    Jobs --> Pipeline["wma.pipelines.ORGParcellationPipeline"]
```

### 2.2 模块划分与仓库改动

仅新增 `whitematteranalysis/mcp/` 子包，并对现有文件做极小改动：

| 路径 | 变更类型 | 职责说明 |
|---|---|---|
| `whitematteranalysis/mcp/__init__.py` | 新增 | 包导出；不强制导入 `mcp` SDK，确保基础环境可导入 `core` / `jobs` |
| `whitematteranalysis/mcp/core.py` | 新增 | **纯 Python 业务逻辑**（零 `mcp` SDK 依赖）：`PathPolicy`、`doctor`、`detect_atlas`、`list_tractograms`、`inspect_tractogram`、`read_qc` |
| `whitematteranalysis/mcp/jobs.py` | 新增 | **纯 Python 作业与缓存管理器**（零 `mcp` SDK 依赖）：单线程计算队列、作业状态机、输出目标占用表、`stdout/stderr` 捕获、`ORGParcellationPipeline` LRU 缓存与资源回收、残留 staging 目录清理 |
| `whitematteranalysis/mcp/server.py` | 新增 | `FastMCP` 协议适配层：以 `async def` 注册 8 个 Tool（阻塞调用一律经 `anyio.to_thread.run_sync` 下放线程）、参数解析、HTTP Bearer Token 中间件、`stdio` fd 级隔离启动 / `streamable-http`（自行运行 `uvicorn`）启动与优雅退出 |
| `whitematteranalysis/cli.py` | 修改 | 新增内置子命令 `wma mcp`；在 `collect_list_info()`、`collect_doctor_info()`（`optional.mcp`）与 `_print_help()` 中体现 |
| `whitematteranalysis/__init__.py` | 修改 | `__all__` 增加 `'mcp'`（维持按需懒加载） |
| `pyproject.toml` | 修改 | 新增 `[project.optional-dependencies].mcp` 与 `[project.scripts].wma-mcp` |
| `doc/mcp.md` | 新增 | 面向用户的安装、配置（`stdio` / 远程 HTTP / SSH 转发）与使用指南 |
| `tests/test_mcp_server.py` | 新增 | `core` / `jobs` 单元测试（无需 `mcp`） |
| `tests/test_mcp_protocol.py` | 新增 | `wma mcp` CLI 与启动检查（无需 `mcp`），以及协议集成测试（需 `[mcp]`，缺失时跳过） |

> **核心解耦原则**：`core.py` 与 `jobs.py` 仅调用 `whitematteranalysis` 的公开接口，不依赖 `mcp` 第三方库，也不修改任何算法模块。这样在未安装 `mcp` 的常规 CI 环境下，核心逻辑、路径安全与作业状态机依然可以被完整测试。
>
> **Python 版本**：包的最低版本已于 2026-12-03 提升到 Python `3.10`（3.8/3.9 已停止维护，且 CI 只测 3.10–3.12）。`server.py` 只在函数内惰性导入 `mcp`：这样 `wma mcp --help` 与启动检查在未装 `mcp` 时也可用，并给出安装提示（退出码 `1`）。

---

## 3. 打包、依赖与入口规范

### 3.1 `pyproject.toml` 扩展
```toml
[project.optional-dependencies]
mcp = [
    "mcp>=1.27.1,<2",
]

[project.scripts]
wma = "whitematteranalysis.cli:main"
wma-mcp = "whitematteranalysis.mcp.server:main"
```

- **不覆盖 CUDA PyTorch**：`mcp` extra 不引入 `torch` 或 `triton`，用户在现有 GPU Conda 环境中可执行：
  ```shell
  pip install --no-build-isolation "whitematteranalysis[mcp]"
  ```
- **版本下限依据**：本设计依赖的 FastMCP 内部行为（同步工具在事件循环线程直接执行、`stdio_server(stdin=, stdout=)` 显式流参数、`TransportSecuritySettings`）均在 `mcp==1.27.1` 与 `mcp==1.30.0` 上核对。上限 `<2` 防止主版本 API 变动；升级下限前需重跑 §8 第 3 类（协议集成测试）。
- **缺失依赖友好降级**：若在未安装 `mcp` 的环境中运行 `wma mcp` 或 `wma-mcp`，向 `stderr` 输出清晰提示（要求 Python `>=3.10` 及安装命令）并以退出码 `1` 退出，不打印冗长 traceback。
- **医生诊断集成**：`wma doctor --json` 在 `optional` 字段下新增 `"mcp": "<version>" | null`，方便客户端或运维脚本探测当前环境是否已装 MCP 支持。

---

## 4. MCP Tools 接口契约

**统一返回原则**：
- 所有 Tool 返回结构化 JSON 字典，**绝不**将 `.vtp` 原始点云或大体积二进制内容写入响应。
- 所有路径字段返回服务端规范化后的绝对路径字符串。
- 输入校验失败或路径越权时抛出清晰异常（由 MCP 框架转为标准 `isError=true` 工具错误响应）。

**统一执行原则（防止阻塞事件循环）**：
- FastMCP 对普通（非 `async`）函数工具直接在事件循环线程内调用（`mcp==1.30.0` `func_metadata.py` 中 `fn_is_async` 为假时直接 `fn(...)`），任何耗时同步调用都会冻结整个服务器——包括 `wma_job_status` 与 HTTP 模式下的所有其他客户端。
- 因此 **8 个 Tool 一律定义为 `async def`**，其中涉及磁盘 I/O、VTK 读取、`torch`/CUDA 探测的部分，统一经 `await anyio.to_thread.run_sync(...)` 下放到工作线程执行；等待作业完成则用 `await anyio.sleep()` 轮询（见 Tool 5「同步模式语义」），不占用线程；事件循环线程只做参数校验与结果组装。
- 下文各 Tool 的「模式：同步」指调用后直接返回结果、不入计算队列，与上述 `async def` 实现方式不冲突。

**统一工具注解**：
- 只读工具（`wma_doctor`、`wma_detect_atlas`、`wma_list_tractograms`、`wma_inspect_tractogram`、`wma_job_status`、`wma_list_jobs`、`wma_read_qc`）注册时附带 `ToolAnnotations(readOnlyHint=True, openWorldHint=False)`。
- `wma_parcellate_subject` 附带 `ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)`（原子发布且不覆盖已有输出，故非破坏性）。

### Tool 1: `wma_doctor`
- **模式**：同步（只读）
- **用途**：检查当前运行环境的 Python、VTK、PyTorch/CUDA/MPS、Triton、h5py、3D Slicer、atlas 缓存与有效计算后端。
- **入参**：无
- **返回**：与 `wma doctor --json`（`whitematteranalysis.cli.collect_doctor_info()`）保持同构，外加 `mcp_server` 轻量元信息（如已配置 `allowed_roots` 数量、`max_cached_pipelines`）。

### Tool 2: `wma_detect_atlas`
- **模式**：同步（只读）
- **用途**：校验本地图谱目录完整性并识别图谱家族（`org` / `east-west` / `naba`）。
- **入参**：
  - `atlas_dir: str`（必填）
  - `atlas_family: Literal["auto", "org", "east-west", "naba"] = "auto"`
  - `validate_mrml: bool = True`
- **实现**：经 `PathPolicy` 校验后调用 `whitematteranalysis.atlases.resolve_atlas()`。
- **返回**：
  ```json
  {
    "valid": true,
    "atlas_family": "org",
    "base_dir": "/atlas/ORG-Atlases",
    "reg_dir": "/atlas/ORG-Atlases/ORG-RegAtlas-100HCP",
    "reg_atlas_path": "/atlas/ORG-Atlases/ORG-RegAtlas-100HCP/registration_atlas.vtk",
    "fc_dir": "/atlas/ORG-Atlases/ORG-800FC-100HCP",
    "cluster_count": 800,
    "hemispheric_tract_groups": 33,
    "commissural_tracts": 8,
    "expected_anatomical_tracts": 74,
    "expected_tract_files": 76
  }
  ```
  *(注：`expected_anatomical_tracts = 2 * len(hemispheric_tracts) + len(commissural_tracts)`，实际数量随图谱 `ATLAS.json` 与家族定义自动计算。按当前 `whitematteranalysis/atlases.py` 内置定义，`org` 为 2×33+8 = **74** 条命名束。实际输出时 `AnatomicalTracts/` 另含左右两个 `T_FalsePositive` 文件，因此 ORG 的 `anatomical_tracts_written` 为 **76**（见 `doc/acceleration.md` 基准记录）。返回字段应同时给出 `expected_anatomical_tracts`（命名束数）与 `expected_tract_files`（含 `T_FalsePositive` 的文件数），二者都从图谱定义与实际输出规则计算，不写死。)*

### Tool 3: `wma_list_tractograms`
- **模式**：同步（只读）
- **用途**：扫描白名单允许目录下的 `.vtp`/`.vtk` 纤维束文件，返回路径、文件大小与推断的 `case_id`。特别适用于远程 GPU `streamable-http` 或无 Shell 权限的桌面客户端，使 AI 无需 `ls` 即可发现待处理被试数据。
- **入参**：
  - `directory: str`（必填，待扫描目录，受 `PathPolicy` 约束）
  - `recursive: bool = False`（默认仅扫描当前目录；设为 `True` 时递归子目录，跳过隐藏目录及 `.staging_*` 临时目录，并严格校验符号链接目标不越出白名单）
  - `pattern: str | None = None`（可选 glob 文件名过滤，如 `"sub-*.vtp"`）
  - `limit: int = 200`（上限 `1000`，按路径字典序排序，防止超大目录撑爆上下文）
- **返回**：
  ```json
  {
    "directory": "/data/subjects",
    "recursive": false,
    "total_matched": 2,
    "truncated": false,
    "files": [
      {
        "path": "/data/subjects/sub-01.vtp",
        "filename": "sub-01.vtp",
        "format": ".vtp",
        "inferred_case_id": "sub-01",
        "file_size_bytes": 128450912
      }
    ]
  }
  ```

### Tool 4: `wma_inspect_tractogram`
- **模式**：同步（只读）
- **用途**：在提交分割前检查 `.vtp`/`.vtk` 文件的有效性、规模、坐标范围以及是否含张量/向量数组（决定是否可走无 Slicer 纯 Python 路径）。
- **入参**：
  - `path: str`（必填，`.vtp` 或 `.vtk` 文件路径）
  - `full_read: bool = False`（`True` 时完整读取文件并计算 `bounds_ras`；大文件可能需要数 GB 内存与数十秒）
- **实现**（整体经 `anyio.to_thread.run_sync` 在工作线程执行）：
  - 校验扩展名与 `PathPolicy`；
  - **轻量模式（默认）**：
    - `.vtp`：只读取文件开头到 `<AppendedData` 标记之前的 XML 头（纯文本解析，不解码二进制数据），取得 `NumberOfPoints` / `NumberOfLines`、各 `DataArray` 的 `Name` / `NumberOfComponents` / `type`，以及 `<PointData>` / `<CellData>` 上的 `Vectors` / `Normals` / `Tensors` 活动属性；按与 `has_tensor_arrays()` 相同的规则（活动向量/法向/张量或 9 分量数值数组）判定 `has_tensor_arrays`。若文件不是 appended 格式（数据内联在 XML 中、头部无法廉价截取）或解析失败，自动回退到完整读取；
    - BINARY legacy `.vtk`：逐行读取文本段头（`POINTS`、`LINES` 及其 `OFFSETS`/`CONNECTIVITY`、`POINT_DATA`/`CELL_DATA`、`SCALARS`/`VECTORS`/`NORMALS`/`TENSORS`、`FIELD` 数组、`METADATA` 等），按计数与值类型算出每个二进制块的字节数并 `seek` 跳过，只读几 KB（fan93 上 2.37 GB 的 UKF 文件完整读取需 10.5 s、2.5 GB 内存）。字符串数组按 VTK 的长度前缀逐个跳过。ASCII 文件、未知关键字或类型、块越过文件末尾时，自动回退到完整读取；
  - **完整模式（`full_read=True`，或轻量模式回退）**：调用 `whitematteranalysis.io.read_polydata(path, geometry_only=False)`，复用 `whitematteranalysis.transform.has_tensor_arrays(polydata)`，并计算 `bounds_ras`。
- **语义说明**：`slicer_required_for_arrays` 只反映**数组内容**是否需要 3D Slicer。提交分割时若另带不受纯 Python 路径支持的 `transform`，仍可能需要 Slicer；该判定由 `wma_parcellate_subject` 的提交前校验负责。
- **返回**（`bounds_ras` 仅在完整模式下非 `null`）：
  ```json
  {
    "path": "/data/sub-01.vtp",
    "format": ".vtp",
    "inspection_mode": "header",
    "file_size_bytes": 128450912,
    "num_fibers": 150000,
    "num_points": 6120400,
    "bounds_ras": null,
    "point_arrays": [
      {"name": "FA1", "components": 1, "dtype": "Float32"}
    ],
    "cell_arrays": [],
    "field_arrays": ["SPACE"],
    "has_tensor_arrays": false,
    "slicer_required_for_arrays": false
  }
  ```

### Tool 5: `wma_parcellate_subject`
- **模式**：默认异步（`async_mode=True`），支持同步（`async_mode=False`）
- **用途**：对单个被试全脑纤维束执行配准、谱聚类、离群纤维剔除、半球分离与解剖束输出。
- **入参**：
  - `input_file: str`（必填）
  - `output_dir: str`（必填）
  - `atlas_dir: str`（必填）
  - `atlas_family: Literal["auto", "org", "east-west", "naba"] = "auto"`
  - `reg_mode: Literal["rig", "nonrig"] = "rig"`
  - `case_id: str | None = None`（单目录名，禁止路径分隔符与 `..`）
  - `transform: str | None = None`（可选初始 ITK `.tfm`/`.h5`）
  - `fiber_length: float = 40.0`
  - `fiber_length_max: float = 260.0`
  - `jobs: int = 1`（取值 `1..os.cpu_count()`；不接受 `0` 或负数的「自动」语义，避免远程调用方占满主机）
  - `keep_intermediates: Literal[0, 1, 2] = 0`
  - `outlier_std: float = 2.0`
  - `outlier_sigma: float = 20.0`
  - `gpu: bool | None = None`（`None` 表示遵循环境变量自动判断）
  - `gpu_float32: bool | None = None`
  - `gpu_devices: str | None = None`（如 `"0"` 或 `"0,1"`）
  - `nonrigid_analytic_grad: bool | None = None`（为 `True` 时在本次任务执行期间设置 `WMA_NONRIGID_ANALYTIC_GRAD=1` 并在结束后恢复；`None` 保留环境配置）
  - `async_mode: bool = True`
  - `wait_timeout_s: float = 50.0`（仅 `async_mode=False` 时生效，上限 `600`；见下方「同步模式语义」）
- **不对 MCP 暴露的 SDK 参数**：
  - `atomic_publish` 固定为 `True`。`atomic_publish=False` 会在已有输出目录内删除 `AnatomicalTracts/`、`FiberClustering/*` 等子目录后原地重跑（`pipelines/org.py` `_clean_stale_outputs`），不适合交给远程/AI 调用方。重跑同一被试须换 `output_dir` 或 `case_id`，或由运维在服务端手工清理。
  - `slicer` / `no_xvfb` 只能由服务端启动配置决定（任意可执行文件路径不得由客户端传入）。
- **提交前快速校验（在返回 `job_id` 之前完成，失败立即报错；涉及文件系统的检查同样经 `anyio.to_thread.run_sync` 执行，不在事件循环线程上做磁盘 I/O）**：
  - 校验 `input_file`、`atlas_dir`、`output_dir`、可选 `transform` 均符合 `PathPolicy`；
  - 校验 `input_file` 存在、`atlas_dir` 目录存在、`case_id` 合法、参数取值范围合法；
  - 若 `<output_dir>/<resolved_case_id>` 已存在且非空，尽早报错（避免入队等待后才失败）；
  - **同目标冲突检查**：若已有 `queued` 或 `running` 作业的输出目标（规范化后的 `<output_dir>/<resolved_case_id>`）与本次相同，立即报错并返回占用该目标的 `job_id`。磁盘检查无法发现此冲突，因为排队中的作业尚未创建目录（见 §5.1 输出目标占用表）。
- **同步模式语义（`async_mode=False`）**：
  - 作业照常入队；工具协程以 `await anyio.sleep(0.5)` 循环检查作业的完成标志（`threading.Event`），最长 `wait_timeout_s` 秒。等待期间既不阻塞事件循环，也不占用线程池线程（避免多个同步请求耗尽 `anyio` 默认线程池）。
  - 若超时仍未结束，**不取消作业**，直接返回当前状态对象（`status` 为 `queued` / `running`，含 `job_id`），由客户端改用 `wma_job_status` 轮询。
  - 默认 `50` 秒低于多数 MCP 客户端的单次请求超时；客户端超时上限较长时可调大。
- **返回（`async_mode=True`）**：
  ```json
  {
    "job_id": "wma-20261202-a1b2c3d4",
    "status": "queued",
    "case_id": "sub-01",
    "input_file": "/data/sub-01.vtp",
    "output_dir": "/out/sub-01",
    "reg_mode": "rig",
    "submitted_at": "2026-12-02T18:50:00+08:00"
  }
  ```
- **返回（`async_mode=False`）**：作业在 `wait_timeout_s` 内结束时返回最终状态对象，否则返回当前状态对象；两者均与 `wma_job_status(..., include_tracts=False)` 同构。

### Tool 6: `wma_job_status`
- **模式**：同步（非阻塞，不进入计算队列）
- **用途**：查询已提交作业的状态、耗时、尾部运行日志与完成后的结果摘要。
- **入参**：
  - `job_id: str`（必填）
  - `include_tracts: bool = False`（默认隐藏 70+ 条 tract 明细以节省上下文 token）
  - 返回中的 `queue_position` 只对 `queued` 作业有值：`1` 表示下一个运行；其他状态为 `null`。
  - `tail_log_lines: int = 40`（上限 `200`，`0` 表示不返回日志）
- **返回**：
  ```json
  {
    "job_id": "wma-20261202-a1b2c3d4",
    "status": "succeeded",
    "case_id": "sub-01",
    "queue_position": null,
    "created_at": "2026-12-02T18:50:00+08:00",
    "started_at": "2026-12-02T18:50:01+08:00",
    "finished_at": "2026-12-02T18:50:49+08:00",
    "elapsed_seconds": 48.12,
    "log_tail": ["..."],
    "result": {
      "output_dir": "/out/sub-01",
      "tracts_dir": "/out/sub-01/AnatomicalTracts",
      "qc_summary_path": "/out/sub-01/qc_summary.json",
      "qc_summary": { "...": "省略 tracts 字段，除非 include_tracts=True" }
    },
    "error": null
  }
  ```
  失败时 `status="failed"`，`result=null`，`error={"type": "FileExistsError", "message": "..."}`。

### Tool 7: `wma_list_jobs`
- **模式**：同步（只读，不进入计算队列）
- **用途**：列出当前服务进程中正在排队、运行中与最近完成的作业，便于客户端断连重连后找回 `job_id` 或查看队列堆积情况。
- **入参**：
  - `status: Literal["all", "queued", "running", "succeeded", "failed"] = "all"`
  - `limit: int = 20`（上限 `100`，按提交时间倒序返回）
- **返回**：
  ```json
  {
    "total_tracked": 3,
    "active_count": 1,
    "queued_count": 1,
    "jobs": [
      {
        "job_id": "wma-20261202-a1b2c3d4",
        "status": "running",
        "case_id": "sub-01",
        "reg_mode": "rig",
        "queue_position": null,
        "created_at": "2026-12-02T18:50:00+08:00",
        "started_at": "2026-12-02T18:50:01+08:00",
        "finished_at": null,
        "elapsed_seconds": 12.4,
        "output_dir": "/out/sub-01"
      }
    ]
  }
  ```

### Tool 8: `wma_read_qc`
- **模式**：同步（只读）
- **用途**：读取历史或刚完成的被试 `qc_summary.json`（也兼容直接传入 `batch_qc_summary.json`），并支持按纤维束名称筛选，减少无效 token 占用。
- **入参**：
  - `path: str`（必填：被试输出目录、或 `qc_summary.json` / `batch_qc_summary.json` 文件路径）
  - `tract_filter: str | None = None`（大小写不敏感子串匹配，如 `"T_AF"`、`"left"`）
  - `nonempty_only: bool = False`（仅返回 `fibers > 0` 的纤维束）
  - `include_tracts: bool = True`
- **返回**：包含 `qc_summary_path`、顶层质控计数、`stage_timings_s`、`matched_tracts_count`、以及过滤后的 `tracts` 字典。

---

## 5. 关键工程设计

### 5.1 串行计算队列（`max_workers=1`）
通过审查 [whitematteranalysis/pipelines/org.py](file:///Volumes/WorkShop/Codes/whitematteranalysis_gpu/whitematteranalysis/pipelines/org.py) 可确认两点关键约束：
1. `_scoped_sdk_gpu_config` 会在单次 `run()` 期间修改全局状态 `wma.gpu.config`（并在 `finally` 中恢复），**不具备多线程并发安全性**。
2. 多个全脑配准/聚类任务并发占用同一块 GPU 极易引发显存 OOM 或线程过度订阅。

因此 `JobManager` 采用 **单后台工作线程 + FIFO 队列** 串行执行所有计算作业：
- `wma_parcellate_subject` 提交任务后立即入队；
- 只读查询工具（`wma_doctor`、`wma_detect_atlas`、`wma_list_tractograms`、`wma_inspect_tractogram`、`wma_job_status`、`wma_list_jobs`、`wma_read_qc`）不进入计算队列。它们是 `async def` 工具：纯内存查询（作业表）直接在事件循环返回，磁盘/VTK/CUDA 探测经 `anyio.to_thread.run_sync` 在线程池执行（见 §4「统一执行原则」）。仅靠「不进队列」不足以避免阻塞，因为 FastMCP 会在事件循环线程上直接调用同步函数；
- 内存作业表通过 `max_jobs`（默认 `100`）限制上限，超出后按 FIFO 淘汰最早的已结束作业（不淘汰 `queued` / `running` 作业）。

**输出目标占用表**：
- `JobManager` 维护 `active_targets: dict[Path, job_id]`，键为规范化后的 `<output_dir>/<case_id>`，与作业表共用同一把锁。
- 提交时若键已存在即拒绝（见 Tool 5 同目标冲突检查）；作业进入 `succeeded` / `failed` 后释放该键。

**工作线程异常隔离**：
- 工作线程对单个作业捕获 `BaseException`（而非仅 `Exception`）：`SystemExit`（legacy 模块中的 `exit()` / `sys.exit()`）、`KeyboardInterrupt` 等一律记为该作业 `failed`（保留异常类型与消息），然后继续处理下一个作业。否则此类异常会终止唯一的工作线程，导致队列永久卡在 `queued`。
- 工作线程主循环外层再加一层守护：若线程意外退出，`JobManager` 在下次提交或查询时检测到并重建工作线程，同时把遗留的 `running` 作业标为 `failed`。

### 5.2 `ORGParcellationPipeline` 常驻复用（LRU 缓存）
- **不修改 SDK**：MVP 只在 MCP 层确定缓存键，不改 `pipelines/org.py`，保持 §1.1 第 5 条「零侵入」原则。
- **缓存键**：`(resolved_atlas_base_dir, resolved_atlas_family)` 加上本次请求的逐次运行字段 `reg_mode`、`fiber_length`、`fiber_length_max`、`jobs`、`keep_intermediates`、`outlier_std`、`outlier_sigma`、`gpu`、`gpu_float32`、`gpu_devices`、`verbose`。
  - `ORGParcellationPipeline` 构造后配置固定（`run()` 使用 `self.config` 与构造时算出的 `self._workers`），因此这些字段必须入键，否则会用错配置运行。
  - `atomic_publish`（MCP 固定为 `True`）、`slicer`、`no_xvfb`、`gpu_strict`（均由服务端启动参数决定）是进程内常量，不入键。
  - 图谱目录使用 `resolve_atlas()` 解析后的绝对路径，避免同一图谱的不同写法（相对路径、符号链接）造成重复加载。
- **已知代价**：默认容量 `1` 时，只改 `jobs`、`verbose`、`keep_intermediates` 这类与图谱无关的参数也会淘汰并重新加载整套图谱。依据 `_AtlasSession`，会话常驻状态本身只依赖图谱目录与家族；GPU 预处理张量（`get_prepared_gpu`）与离群参考缓存（`_load_cluster_reference`）已各自按相关参数键控。多数 MCP 调用使用默认参数，MVP 接受此代价；若实测重载频繁，按 §9.2「SDK 逐次运行覆盖参数」处理。
- **服务端固定项**：`slicer`、`no_xvfb` 由 `wma mcp` 启动参数决定，构造缓存实例时传入，不随请求变化。
- **容量**：通过 `--max-cached-pipelines` / `WMA_MCP_MAX_CACHED_PIPELINES` 配置，默认 `1`（避免多套图谱同时驻留显存导致 OOM；多图谱高频切换场景可按需调大）。设为 `0` 时每次运行后立即关闭。
- **释放策略**：
  - 缓存键未命中触发淘汰时，先调用旧 `ORGParcellationPipeline.close()` 释放 GPU/CPU 内存，再构造新实例；
  - 若构造或 `run()` 抛出 `torch.cuda.OutOfMemoryError` 或致命错误，清理并关闭对应缓存实例。致命错误指：异常类型名为 `OutOfMemoryError`、`MemoryError`、消息含 `out of memory`，或非 `Exception` 的 `BaseException`（如 `SystemExit`）。`FileExistsError`、`ValueError` 等普通错误不淘汰缓存实例；
  - 服务关闭（`atexit` 与 MCP server shutdown hook）时关闭所有缓存实例。

### 5.3 `stdout` 协议帧隔离与日志捕获（`stdio` 关键保障）
`whitematteranalysis` 内部及部分 VTK/数值路径会直接 `print(...)` 到 `stdout`。在 MCP `stdio` 模式下，`stdout` 是 JSON-RPC 帧通道，任何非协议文本写入都会直接导致客户端断连或解析失败。

**为什么不能只替换 `sys.stdout`**：
- `mcp==1.30.0` 的 `stdio_server()` 在被调用的那一刻才包装 `sys.stdout.buffer`，而 `FastMCP.run_stdio_async()` 调用它时不传流参数。若先把 `sys.stdout` 指向 `stderr` 再走 `mcp.run(transport="stdio")`，JSON-RPC 帧本身会被写到 `stderr`，协议直接失效。
- Python 层的 `sys.stdout` 替换拦不住直接写文件描述符 1 的输出：VTK/C 扩展的 `printf`，以及 `subprocess.run` 启动的子进程（如 `pipelines/org.py` 中调用 3D Slicer 的固化步骤，子进程继承 fd 1）。

**双层防护方案**：
1. **fd 级隔离（`stdio` 模式，在导入任何计算模块与启动传输之前完成）**：
   ```python
   proto_in = os.dup(0)          # 保存真实 stdin，专供 JSON-RPC 使用（dup 出的 fd 不被子进程继承）
   proto_fd = os.dup(1)          # 保存真实 stdout，专供 JSON-RPC 使用
   devnull = os.open(os.devnull, os.O_RDONLY)
   os.dup2(devnull, 0)           # fd 0 改指 /dev/null：读 stdin 的子进程（Slicer、xvfb-run）得到 EOF，不会吞掉客户端请求
   os.close(devnull)
   os.dup2(2, 1)                 # fd 1 从此指向 stderr：C 代码、子进程、print 都不会进协议通道
   sys.stdout = sys.stderr       # Python 层同步指向 stderr
   proto_stdin = anyio.wrap_file(io.TextIOWrapper(os.fdopen(proto_in, "rb"), encoding="utf-8", errors="replace"))
   proto_out = anyio.wrap_file(io.TextIOWrapper(os.fdopen(proto_fd, "wb"), encoding="utf-8"))
   # 带缓冲写入：SDK 每帧后 flush，原始短写不会截断帧
   async with stdio_server(stdin=proto_stdin, stdout=proto_out) as (read_stream, write_stream):
       await mcp._mcp_server.run(read_stream, write_stream,
                                 mcp._mcp_server.create_initialization_options())
   ```
   - 不使用 `mcp.run(transport="stdio")`，而是如上显式把保存的 `proto_fd` 传给 `stdio_server(stdout=...)`。
   - `streamable-http` 模式不需要 fd 隔离（协议走 socket），但同样执行 `sys.stdout = sys.stderr` 以统一日志去向。
2. **作业级日志捕获（常驻 stdout 代理，而非 `redirect_stdout`）**：
   - `contextlib.redirect_stdout` 替换的是**进程全局**的 `sys.stdout`，加锁也无法让它只作用于某个线程：作业运行期间，其他线程（如并发执行的只读工具）的 `print` 也会被收进作业日志。
   - 改为启动时安装一次常驻代理：`sys.stdout = sys.stderr = _LogTee(real_stderr)`。代理把每行写到真实 `stderr`（运维排障），并在 `JobManager.current_job` 非空时追加到该作业的有界环形缓冲区（`collections.deque(maxlen=500)`）。
   - 由于计算队列只有一个作业在跑，「当前作业」是唯一的；作业内部 `ThreadPoolExecutor` 线程的输出也会正确归属。已知局限：作业运行期间其他线程的少量输出仍可能混入该作业日志，只影响日志可读性，不影响结果。
   - C 层与子进程写 fd 1/2 的输出只进入服务端 `stderr`，不进入作业日志。
   - `wma_job_status(job_id, tail_log_lines=40)` 直接从环形缓冲区读取最新日志片段，客户端可观察当前跑到哪一阶段。

### 5.4 `nonrig` 环境变量作用域隔离
当 `wma_parcellate_subject(..., nonrigid_analytic_grad=True/False)` 显式传值时，仅在单线程作业执行期间临时覆盖 `os.environ["WMA_NONRIGID_ANALYTIC_GRAD"]`，并在 `finally` 中恢复原值（由于计算队列为单线程串行，不存在线程间环境变量竞争）。

该方案有效的前提已核对：`register_two_subjects_nonrigid_bsplines.py` 在每次优化时（`_use_analytic_grad()`）读取该环境变量，而不是在模块导入时缓存。若将来改为导入期读取，本节方案需改为显式参数传递。

### 5.5 进程生命周期与残留 staging 目录
- **`stdio` 模式**：服务进程由客户端（Claude Desktop、Cursor 等）拉起，客户端退出或重启服务时进程随之结束，运行中的作业被中断，内存作业表丢失。已写盘的 `qc_summary.json` 不受影响。需要「提交后断开、稍后再查」的场景应使用 `streamable-http` 模式。
- **中断作业的残留**：原子发布会在 `<output_dir>/.staging_<case_id>_<pid>` 下工作。`pid` 随进程变化，下次运行不会命中同名目录，因此 SDK 不会自动清理旧残留。
- **清理策略**：
  - 服务正常关闭（`atexit` 与 shutdown hook）时，`JobManager` 让排队作业失败并关闭所有缓存的 pipeline；**不删除**运行中作业的 staging 目录，因为删除会与工作线程的 `os.replace()` 竞争，可能删掉刚发布的被试输出中的文件。进程退出后遗留的目录由下一次同 `case_id` 作业的残留清理删除。
  - 每个作业开始执行前，`JobManager` 扫描该作业 `output_dir` 下的 `.staging_<case_id>_<pid>` 目录：仅当 `case_id` 与本作业相同、且 `<pid>` 对应进程已不存在（`os.kill(pid, 0)` 抛出 `ProcessLookupError`）时才删除。不扫描其他目录，不删除存活进程的 staging 目录。本进程 pid 的目录由 SDK 自己处理（`_ACTIVE_STAGING`），也不删。Windows 上不做此清理，因为 `os.kill(pid, 0)` 在 Windows 上会终止目标进程。
  - 已知局限：pid 存活判断只对本机有效。若 `output_dir` 位于多台主机共享的网络文件系统，另一台主机上运行中的作业可能被误判为残留。此类部署应在启动参数中关闭自动清理（`--no-staging-cleanup`），改由运维手工清理。

---

## 6. 传输模式、CLI 参数与安全模型

### 6.1 启动命令与参数

```shell
# 本地 stdio（默认）
wma mcp --transport stdio --allowed-root /data --allowed-root /out --allowed-root /atlas

# 远程 GPU Streamable HTTP（Token 只从环境变量读取）
export WMA_MCP_AUTH_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
wma mcp --transport streamable-http \
  --host 127.0.0.1 --port 8765 --path /mcp \
  --allowed-root /data --allowed-root /out --allowed-root /atlas
```

| CLI 参数 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `--transport` | `WMA_MCP_TRANSPORT` | `stdio` | `stdio` 或 `streamable-http` |
| `--host` | `WMA_MCP_HOST` | `127.0.0.1` | HTTP 监听地址 |
| `--port` | `WMA_MCP_PORT` | `8765` | HTTP 监听端口 |
| `--path` | `WMA_MCP_PATH` | `/mcp` | Streamable HTTP 挂载路径 |
| `--allowed-root`（可重复） | `WMA_MCP_ALLOWED_ROOTS`（`os.pathsep` 分隔） | 空 | 允许访问的根目录白名单 |
| `--allow-any-path` | — | `false` | 显式放开非回环 HTTP 下的路径限制（不推荐） |
| — | `WMA_MCP_AUTH_TOKEN` | 空 | HTTP 模式的 `Authorization: Bearer <token>`。**只接受环境变量**，不提供 `--auth-token` 命令行参数，避免 Token 出现在 `ps` / `/proc/<pid>/cmdline` 与 shell 历史中 |
| `--allowed-host`（可重复） | `WMA_MCP_ALLOWED_HOSTS`（逗号分隔） | 空 | 非回环监听时允许的 `Host` 头（如 `gpu-server:8765`、`127.0.0.1:*`），用于 DNS rebinding 防护（见 §6.2） |
| `--allowed-origin`（可重复） | `WMA_MCP_ALLOWED_ORIGINS`（逗号分隔） | 空 | 非回环监听时允许的 `Origin` 头（如 `https://agent.example.org`）。仅浏览器类客户端需要；桌面与 CLI 客户端不发送 `Origin` |
| `--slicer` | `WMA_MCP_SLICER` | 空 | 3D Slicer 可执行文件路径；仅服务端配置，客户端不可传入 |
| `--no-xvfb` | — | `false` | 调用 Slicer 时不使用 Xvfb；仅服务端配置 |
| `--max-cached-pipelines` | `WMA_MCP_MAX_CACHED_PIPELINES` | `1` | 常驻 `ORGParcellationPipeline` 最大缓存数 |
| `--max-jobs` | `WMA_MCP_MAX_JOBS` | `100` | 内存中保留的作业记录上限 |
| `--no-staging-cleanup` | — | `false` | 关闭 §5.5 的残留 staging 目录自动清理（输出目录在多主机共享文件系统上时使用） |

### 6.2 路径安全策略（`PathPolicy`）与启动检查
1. 所有白名单根目录启动时经 `Path(root).expanduser().resolve()` 规范化。
2. 所有工具入参路径（含尚未创建的输出目录或 `<output_dir>/<case_id>`）经 `expanduser().resolve()` 规范化后，校验必须落在任一白名单目录内（使用 `Path.relative_to()` 判定），阻断 `..` 穿越与符号链接逃逸。
3. **Fail-Closed 默认安全策略**：
   - `stdio` 模式未配置 `--allowed-root` 时：允许本机当前用户权限内的路径（与本地运行 `wma` CLI 语义一致）。
   - `streamable-http` 模式监听回环地址（`127.0.0.1` / `localhost` / `::1`）时：
     - 建议配置 `--allowed-root`；若未配置则向 `stderr` 打印警告；
     - 未设置 `WMA_MCP_AUTH_TOKEN` 时打印警告（同机其他用户可访问回环端口）。
   - `streamable-http` 模式监听**非回环地址**（如 `0.0.0.0`）时，以下任一条件不满足即**拒绝启动（退出码 `2`）**：
     - 已设置非空 `WMA_MCP_AUTH_TOKEN`（无「仅警告」选项）；
     - 已配置 `--allowed-root`，或显式传入 `--allow-any-path`。
4. **DNS rebinding 防护**：
   - `mcp==1.30.0` 的 FastMCP 只在 `host` 为 `127.0.0.1` / `localhost` / `::1` 时自动启用 `TransportSecuritySettings`（Host / Origin 校验）。
   - 非回环监听时，服务端必须显式构造 `TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=<--allowed-host 列表>, allowed_origins=<--allowed-origin 列表>)` 传给 FastMCP。
   - `mcp==1.30.0` 中不带 `Origin` 头的请求直接放行；带 `Origin` 头但不在列表内的请求被拒绝。因此 `--allowed-origin` 为空时，桌面/CLI 客户端正常工作，浏览器中运行的 Web Agent 会被拒绝，需显式添加其来源。
   - 非回环监听且未配置 `--allowed-host` 时，默认只允许 `127.0.0.1:*`、`localhost:*`、`[::1]:*`（覆盖 SSH 转发与 `docker -p 127.0.0.1:...` 场景），并在 `stderr` 提示如何添加主机名。

### 6.3 HTTP 鉴权
- 不使用 `mcp.run(transport="streamable-http")`。服务端取 `mcp.streamable_http_app()` 得到 Starlette 应用，外包鉴权中间件后自行用 `uvicorn` 启动（`host` / `port` 来自 §6.1）。
- 鉴权中间件为纯 ASGI 中间件：
  - **只拦截 `scope["type"] == "http"` 的请求**；`lifespan` 等其他 scope 原样透传。否则 Streamable HTTP 会话管理器的 lifespan 启动不了，所有请求都会失败；
  - 校验请求头 `Authorization: Bearer <token>`，使用 `hmac.compare_digest` 做恒定时间比对；
  - 缺失或不匹配时返回 `401 Unauthorized`（JSON 错误体 + `WWW-Authenticate: Bearer`）。

---

## 7. 客户端接入与部署示例

### 7.1 本地 `stdio`（Claude Desktop / Cursor / Antigravity）
```json
{
  "mcpServers": {
    "fast-wma": {
      "command": "/path/to/conda/envs/wma/bin/wma-mcp",
      "args": [
        "--transport", "stdio",
        "--allowed-root", "/data",
        "--allowed-root", "/out",
        "--allowed-root", "/atlas"
      ]
    }
  }
}
```

### 7.2 远程 GPU 服务器 `Streamable HTTP`（推荐配合 SSH 转发）
1. GPU 服务器端启动（仅监听回环地址，最安全）：
   ```shell
   export WMA_MCP_AUTH_TOKEN="replace-with-random-secret"
   wma mcp --transport streamable-http \
     --host 127.0.0.1 --port 8765 \
     --allowed-root /data --allowed-root /out --allowed-root /atlas
   ```
2. 本地建立 SSH 端口转发：
   ```shell
   ssh -N -L 8765:127.0.0.1:8765 user@gpu-server
   ```
3. 本地 AI 客户端配置：
   ```json
   {
     "mcpServers": {
       "fast-wma-gpu": {
         "url": "http://127.0.0.1:8765/mcp",
         "headers": {
           "Authorization": "Bearer replace-with-random-secret"
         }
       }
     }
   }
   ```

### 7.3 容器化部署说明
现有发布镜像**不含** `[mcp]` extra，需自行构建。[Dockerfile](file:///Volumes/WorkShop/Codes/whitematteranalysis_gpu/Dockerfile) 已有 `WMA_EXTRAS` 构建参数（默认 `h5`），并分 `cpu` / `gpu` 两个构建阶段。CPU 基础镜像为 `python:3.11-slim-bookworm`；GPU 基础镜像（`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`）的 Python 版本需在构建时确认 `>= 3.10`（构建后执行 `python -c "import mcp"` 验证）：

```shell
docker build --target gpu --build-arg WMA_EXTRAS=h5,mcp -t fast-wma-mcp:cu124 .
```

运行时注意两点：
- **容器内必须监听 `0.0.0.0`**。容器内的 `127.0.0.1` 是容器自己的回环接口，`docker -p` 的端口转发到不了。对外暴露范围由宿主机端的 `-p 127.0.0.1:8765:8765` 限制为宿主机回环。
- 容器内监听属于非回环地址，按 §6.2 **必须**提供 `WMA_MCP_AUTH_TOKEN` 与 `--allowed-root`，否则拒绝启动。

```shell
docker run --rm --gpus all \
  -p 127.0.0.1:8765:8765 \
  -e WMA_MCP_AUTH_TOKEN \
  -e WMA_ATLAS_CACHE=/tmp/wma-cache -e TRITON_CACHE_DIR=/tmp/wma-cache/triton \
  -v /data:/data:ro -v /out:/out -v /atlas:/atlas:ro -v wma-cache:/tmp/wma-cache \
  fast-wma-mcp:cu124 mcp --transport streamable-http \
    --host 0.0.0.0 --port 8765 \
    --allowed-root /data --allowed-root /out --allowed-root /atlas \
    --allowed-host '127.0.0.1:*' --allowed-host 'localhost:*'
```

MVP 阶段不改动官方发布镜像，保持其体积不变；是否发布 `:mcp` 标签留待 Phase 2 决定。

---

## 8. 测试与验收计划

新增 `tests/test_mcp_server.py`，并在 [.github/workflows/ci.yml](file:///Volumes/WorkShop/Codes/whitematteranalysis_gpu/.github/workflows/ci.yml) 中同时覆盖「无 `mcp` 降级兼容」与「安装 `[mcp]` 后的协议集成测试」：

1. **核心逻辑单测（无需安装 `mcp`，所有 CI 环境必跑）**：
   - `PathPolicy`：合法路径放行、`..` 穿越拦截、符号链接逃逸拦截、相对路径规范化；
   - `list_tractograms`：非递归与递归扫描、`pattern` 过滤、`limit` 截断、跳过隐藏目录/`.staging_*` 及阻断白名单外符号链接；
   - `inspect_tractogram`：构造小型合成 `.vtp`（分别测试纯标量 vs 含 9 分量张量数组），分别在轻量（XML 头）模式与 `full_read=True` 模式下验证 `num_fibers`、`has_tensor_arrays`、`slicer_required_for_arrays`，以及 `bounds_ras` 仅在完整模式非 `null`；两种模式对同一文件的 `has_tensor_arrays` 判定必须一致；非 appended 格式 `.vtp` 自动回退完整读取；BINARY legacy `.vtk`（4.2 与 5.1 两种文件版本，含字符串字段数组）轻量模式与完整模式结果一致，ASCII `.vtk` 回退完整读取；
   - `detect_atlas`：复用合成最小图谱目录验证家族识别与缺文件报错；
   - `read_qc`：支持目录路径与文件路径、`tract_filter`、`nonempty_only`、`include_tracts=False`；
   - `JobManager`（使用 Mock Pipeline）：
     - 异步提交 → 串行排队 → `queued -> running -> succeeded` 状态流转；
     - `list_jobs` 按状态筛选、倒序排序与 `limit` 截断；
     - 同步模式在 `wait_timeout_s` 内返回最终结果；超时时返回 `queued`/`running` 状态与 `job_id`，且作业继续执行、不被取消；
     - 同目标冲突：已有 `queued`/`running` 作业占用同一 `<output_dir>/<case_id>` 时，第二次提交立即报错并给出占用者 `job_id`；作业结束后可再次提交；
     - 异常任务进入 `failed` 且保留错误类型与消息，不影响后续作业；
     - Mock Pipeline 抛出 `SystemExit` 时作业记为 `failed`，工作线程存活，后续作业正常执行；
     - `stdout` 输出被捕获进 `log_tail` 且不泄露到真实 `stdout`；
     - Pipeline 缓存：同一图谱、相同逐次运行字段的两次运行复用同一实例（构造次数为 1）；同一图谱以相对路径与绝对路径两种写法提交时也命中同一实例；任一逐次运行字段变化或切换图谱时淘汰并调用旧实例 `close()`，新实例使用新配置；
     - staging 清理：只删除同 `case_id` 且 pid 已不存在的 `.staging_<case_id>_<pid>`，保留存活 pid 与其他 `case_id` 的目录；
     - `nonrigid_analytic_grad` 执行后恢复原环境变量。
2. **CLI 与兼容性测试**：
   - `wma mcp --help`、`wma list --json`（包含 `mcp` builtin）、`wma doctor --json`（包含 `optional.mcp`）；
   - 模拟 `sys.modules['mcp'] = None` 时运行 `wma mcp` 返回退出码 `1` 并给出清晰安装提示；
   - 模拟 `sys.modules['torch'] = None` 时导入 `whitematteranalysis.mcp.core` 与 `jobs` 正常通过；
   - 非回环 HTTP 未设 `--allowed-root`（且未传 `--allow-any-path`）时拒绝启动（退出码 `2`）；
   - 非回环 HTTP 未设 `WMA_MCP_AUTH_TOKEN` 时拒绝启动（退出码 `2`），即使已配置 `--allowed-root`；
   - `wma mcp --help` 中不存在 `--auth-token` 参数；
3. **协议集成测试（CI 必跑）**：
   - 在每个 CI 任务中，完成无 `mcp` 降级检查后执行 `pip install -e ".[mcp]"`，运行协议级集成测试：
     - 校验 `FastMCP` 实例已注册全部 8 个 Tool、JSON Schema 完整，且 8 个 Tool 均为协程函数、只读工具带 `readOnlyHint=True`；
     - 端到端通过 MCP 协议调用 `wma_doctor`、`wma_detect_atlas`、`wma_list_tractograms`、`wma_inspect_tractogram`、`wma_parcellate_subject`（mock）、`wma_list_jobs`、`wma_job_status`、`wma_read_qc`；
     - **事件循环不被阻塞**：一个 Mock 作业在 `async_mode=False` 下等待期间（或一个慢速 `inspect` 执行期间），并发调用 `wma_job_status` 应在 1 秒内返回；
     - **`stdio` fd 级隔离**：以子进程方式启动 `wma mcp --transport stdio`，Mock 作业内分别执行 `print(...)`、`os.write(1, b"...")` 与 `subprocess.run(["echo", "..."])`；客户端读取的 stdout 只能包含合法 JSON-RPC 帧，三种输出都出现在子进程 stderr 中；
     - 验证 Streamable HTTP ASGI 应用与 Bearer Token 中间件（无 Token / 错误 Token 返回 `401`，合法 Token 放行），且带中间件后 lifespan 正常启动（合法 Token 能完成 `initialize` 握手）；
     - 非回环配置下，`Host` 头不在 `--allowed-host` 列表中的请求被 DNS rebinding 防护拒绝。

---

## 9. 可扩展工具清单与后续演进路线

在当前 8 个 MVP Tool 跑通闭环后，可根据实际使用频率分阶段扩展以下工具：

### 9.1 高价值只读工具候选（Phase 1.5，低风险）
| 候选 Tool | 用途与价值 | 复用底层接口 |
|---|---|---|
| `wma_inspect_transform` | 检查 ITK `.tfm` / `.h5` 变换文件的变换类型（Rigid/Affine/BSpline/Composite）以及是否支持纯 Python 固化，方便提交 `-t` 参数前预检。 | `whitematteranalysis.transform.read_itk_transform_ras` |
| `wma_compare_qc` | 批量读取多个被试目录或 `batch_qc_summary.json`，横向对比留存纤维数、空束列表、耗时并自动标出异常被试（如留存率过低或关键束纤维数为 0）。 | 读取多个 `qc_summary.json` |
| `wma_list_atlas_tracts` | 列出指定图谱家族（`org` / `east-west` / `naba`）的全部标准解剖束名称与半球/联合纤维分类，方便 AI 准确构造 `tract_filter`。 | `whitematteranalysis.atlases.ATLAS_SPECS` |

### 9.2 计算与运维工具候选（Phase 2）
| 候选 Tool | 用途与价值 |
|---|---|
| `wma_parcellate_batch` | 封装 `ORGParcellationPipeline.run_batch()`，支持整目录或清单多被试异步批量分割，全程复用常驻图谱与 GPU tensors。 |
| `wma_harden_transform` | 封装纯 Python `wma harden --pure-python`，独立执行 `.tfm`/`.h5` 正/逆变换固化。 |
| `wma_cancel_job` | 取消尚未开始执行（`queued`）的排队作业。 |
| `wma_clear_pipeline_cache` | 主动调用已缓存 `ORGParcellationPipeline.close()` 释放 GPU 显存，适合多人共享 GPU 服务器场景。 |
| SDK 逐次运行覆盖参数 | 给 `ORGParcellationPipeline.run()` 增加仅限关键字的覆盖参数（`jobs`、`verbose`、`keep_intermediates` 等），使 MCP 缓存键只需图谱身份，消除 §5.2 的重载代价。会修改公开 SDK 与 `pipelines/org.py`，需单独评审。 |
| `wma_diffusion_measures` | 封装纤维束 FA/MD 等弥散标量统计提取，衔接下游组间分析。 |
| **MCP 协议增强** | 接入 MCP Progress Notifications 实时推送阶段进度（配准 → 聚类 → 去离群 → 出力），并暴露 `wma://qc/<case_id>` Resource URI。 |
