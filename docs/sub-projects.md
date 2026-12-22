# 子项目按模块拆分编译（Sub-project modular ingest）

面向「单个源仓库里塞了上千篇文档」的场景。把大仓库按目录拆成多个**子项目**，
每个子项目只编译自己目录范围、拥有独立的 wiki / cache / 向量库 / 编译队列，
因此**可以并发编译**；父项目自动持有一个**聚合 Agent**，Chat / 搜索 / 知识 API
都会跨全部子项目检索。

## 1. 为什么是「子项目」而不是「多个独立项目」

- `Project.disk_path = projects_dir/<project.id>`（`app/projects/models.py`），
  源仓库克隆在 `disk_path/.llm-wiki/source-repos/<repo.key>`。
- 若为每个模块建一个独立项目并各自配置同一个仓库，就要**重复克隆 N 份仓库**
  （实测 1.9 GB × 72 ≈ 137 GB）。
- 子项目模型：**父项目克隆一次仓库**，子项目声明自己负责的目录前缀
  （`source_scope`），复用父项目的 checkout。

关键点：`stage_sources_for_ingest` 以传入的 `source_root` 为基准算相对路径，
所以只要把 `source_root` 换成「父 checkout + scope」，子项目的文件身份
（identity）、`raw/sources/<repo.key>/<rel>`、cache key 自然落在模块内，
**staging 逻辑无需改动**。

## 2. 数据模型

`projects` 表新增三列（`app/database.py` 的 `_auto_migrate` 自动 ALTER）：

| 列 | 含义 |
|---|---|
| `parent_project_id` | 父项目 id；NULL 表示顶层项目 |
| `source_scope` | 相对源仓库根的目录前缀，如 `Dept3/Linux`；空串 = 整库 |
| `aggregate_agent_id` | 父项目的聚合 Agent |

约定：

- 子项目**不持有** `project_source_repositories` 行，继承父项目的仓库配置。
- 子项目 wiki 落在自己的 `disk_path`，与父项目完全隔离。
- 不支持三层嵌套（子项目的子项目会被拒绝）。

## 3. 拆分规则

实现：`app/projects/module_split.py`。**自动计算候选 + 人工确认**（UI 可勾选/改名/
调参数并实时重算）。

### 算法（确定性、可复算）

```
walk(d):
    n = d 下（递归）的 .md 数量
    if n == 0:            stop                # 空目录不切
    if n <= threshold:    one bucket          # 够小了
    children = d 的子目录
    if no children:       one bucket          # 无法再分
    else:                 递归 children
```

再叠加**下限过滤**：桶内文档数 `< floor` 时**不建子项目**，这些文件留给父项目编译，
UI 以「未覆盖的零散目录」列出。

参数来自配置 `ingest`：

| 配置项 | 默认 | 环境变量 |
|---|---|---|
| `module_split_threshold` | 100 | `INGEST_MODULE_SPLIT_THRESHOLD` |
| `module_split_floor` | 5 | `INGEST_MODULE_SPLIT_FLOOR` |
| `max_concurrent_jobs` | 4 | `INGEST_MAX_CONCURRENT_JOBS` |

### 实测（`RKInternal` 的 internal 仓库，72 个顶层目录 / 1739 篇 md）

| 参数 | 子项目数 | 最大桶 | 中位桶 | 覆盖 | 留给父项目 |
|---|---|---|---|---|---|
| 阈值100 / 下限1 | 134 | 77 | 7 | 1739 | 0 |
| **阈值100 / 下限5（默认）** | **86** | **77** | **14** | **1624** | **115 篇 / 28 个目录** |
| 阈值100 / 下限10 | 55 | 77 | 19 | 1415 | 324 篇 |
| 固定顶层目录（未采用） | 71 | **496**（Dept3） | 7 | 1739 | 0 |

固定顶层不可行的原因：Dept3 独占 496 篇（其内 `Dept3/Linux/SoCs` 就 219 篇），
且会产生 25 个只有 1–4 篇的碎片项目。

## 4. 使用模型

### 父项目 = 容器 / 控制台

- **文档 / 浏览**：保留。
- **编译**：只编译未被任何子项目覆盖的文件（兜底）。
- **子项目页签**：子项目列表、批量编译 / 暂停 / 恢复、拆分入口、聚合 Agent 状态。
- **Chat / 搜索 / 知识 API**：自动跨全部子项目聚合（见下）。
- **Wiki / 图谱**：拆出子项目后从侧边栏隐藏（父项目自身 wiki 为空，避免点到空页）。
- **设置**：源仓库（唯一克隆）、成员（子项目继承）、发布配置。

### 子项目 = 完整单项目

浏览（限 scope）、入队、编译、Wiki、图谱、搜索、Chat、反馈、设置，与普通项目一致。
源仓库配置为只读继承（不能自行改仓库，避免分叉）；发布配置独立
（**每个子项目一个发布仓库**）。

### 跨模块问答：父项目的聚合 Agent

建子项目时（`POST /api/projects/{id}/sub-projects/bulk`）自动创建并维护：

- `aggregate_agent_id` 指向一个 `Agent`，通过 `agent_projects` 绑定**全部子项目**。
- 新增子项目 → 自动追加绑定；删除子项目 → 自动移除（`sync_aggregate_agent` 幂等）。
- 访问控制：该 Agent 允许**父项目成员**访问（不只是创建者），并出现在其 Agent 列表里。
- 手动重建：`POST /api/projects/{id}/aggregate-agent?recreate=true`。

聚合检索接线：

| 入口 | 行为 |
|---|---|
| `POST /api/projects/{id}/chat` | 用 `query_projects` 得到的全部子项目检索，system prompt 取聚合 Agent 的 |
| `POST /api/projects/{id}/search` | 逐子项目 BM25 + 向量，合并后 RRF 重排；每条结果附 `project_id` / `project_name` |
| `/v1/chat/completions`（知识 API） | `knowledge_lookup` 走 `extra_projects`，跨子项目 |

### 多项目检索的两个修复

1. `search_wiki` 在多项目下会给每条结果附 `project_id` / `project_name`，
   返回里另带 `projects`（命中的项目清单）。
2. `read_wiki_page` 增加可选 `project` 参数；未传且多个模块存在同名页时返回
   `{"error": "ambiguous", "candidates": [...]}`，让模型指定模块后重试，而不是猜。

### 其余归属

| 功能 | 归属 | 说明 |
|---|---|---|
| 源仓库同步 / 定时 | 父项目唯一 | 子项目无仓库行，`register_sync_jobs` 不会为子项目注册 |
| 自动编译分发 | 父 → 子 | 按 `source_scope` 最长前缀匹配分发到子项目；未命中由父项目编译 |
| 暂停 / 恢复 | 各自 + 批量 | `POST .../sub-projects/pause` / `resume` |
| 成员 / 权限 | 子项目继承父项目 | `check_membership` 回退父项目成员行 |
| 删除 | 父删子 | SQLite 未启用 `PRAGMA foreign_keys`，`delete_project` 显式级联删除子项目及磁盘 |
| Runtime 打包 | 单项目 | 一次打包一个子项目 |

## 5. 并发

- 每个项目仍有自己的 `asyncio.Lock`（避免 `wiki/index.md` 写冲突）→ 满足
  **同一项目内串行**。
- 新增全局 `asyncio.Semaphore(max_concurrent_jobs)`（默认 4）→ 限制**同时编译的
  项目数**，保护 LLM 端点。子项目天然各自成锁，因此模块之间并行。

效果：1739 篇 × 约 180s ≈ 87h 串行，拆成 86 个子项目后并发 4 → 约 22h；
最大桶 77 篇 → 单个模块最快约 3.85h 即可交付（按 180s/篇估算）。

## 6. API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/projects/{id}/module-candidates?threshold=&floor=` | 拆分候选 + 未覆盖目录 |
| POST | `/api/projects/{id}/sub-projects/bulk` | 批量建子项目（同 scope 幂等跳过） |
| GET | `/api/projects/{id}/sub-projects` | 列出子项目 |
| POST | `/api/projects/{id}/sub-projects/pause` | 暂停全部子项目 |
| POST | `/api/projects/{id}/sub-projects/resume` | 恢复全部子项目 |
| POST | `/api/projects/{id}/sub-projects/compile-all` | 各子项目入队未编译文件 |
| POST | `/api/projects/{id}/aggregate-agent` | 创建 / 重建聚合 Agent |

`ProjectResponse` 增加 `parent_project_id`、`source_scope`、`aggregate_agent_id`、
`sub_project_count`。

## 7. 未包含（后续）

- 超长文档切分：`app/ingest/pipeline.py` 的 `max_content_chars = 100_000` 截断与此无关。
- 项目内并发：`wiki/index.md` 与 `overview.md` 目前仍由 LLM 每个文档重写，
  若单个大桶仍嫌慢，需要把它们改成程序生成后再放开项目内并发。
- 同步时自动创建子项目：只在 UI 提示可拆模块，不自动建项目。
