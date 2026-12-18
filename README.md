# Group Agent — 群聊 AI 助手服务

Group Agent 是面向即时通讯系统（[LinkChat](https://github.com/ZoranYuan/LinkChat)）构建的群聊 AI 助手服务，基于 **Python + LangGraph + FastAPI + Milvus + MySQL** 实现，重点解决**群聊历史消息检索难、长对话上下文膨胀、Agent 工具调用越权与成本不可控**三大工程问题。

---

## 核心功能与架构亮点

### 1. 双模式 LangGraph 状态流编排
基于 `LangGraph StateGraph` 按任务类型动态路由，并通过 **SSE（Server-Sent Events）** 实时流式输出事件（`connected`、`compress`、`token` 等）：
- **未读摘要模式（`SUMMARY`）**：通过 gRPC 拉取群聊未读消息快照，结合主题聚类与摘要生成，一键梳理群聊重点。
- **群聊问答模式（`CHAT`）**：按 `START -> prepare_memory -> chat -> END` 执行，支持多轮对话记忆、自主按需同步/检索群消息，并输出结构化结果（`ChatAgentOutput`）。

```mermaid
flowchart LR
    A["POST /api/v1/groups/{group_id}/agent"] --> B["gRPC VerifyGroupAccess 鉴权"]
    B --> C["注入 AgentRuntimeContext (group_id, token)"]
    C --> D{"route_task"}
    D -->|SUMMARY| E["summarize_node (未读聚类摘要)"]
    D -->|CHAT| F["prepare_memory (双层上下文压缩)"]
    F --> G["chat_node (ReAct + 混合检索 RAG)"]
    E --> H["SSE 流式输出"]
    G --> H
```

### 2. 混合检索 RAG + 时间维度重排
针对群聊消息“口语化、强时间意图、语义相近的旧消息易干扰近期问题”的特点，构建了完整的父子块混合检索链路：
- **父子分块存储**：按会话窗口切分为父块（最多 50 条 / 2000 字符）与子块（500 字符），元数据与原文落库 MySQL，子块向量索引写入 Milvus。
- **双路召回 + RRF 融合**：Milvus 稀疏/稠密混合检索（`Qwen3-Embedding-0.6B` 向量 + BM25 关键词），经 RRF（`k=60`）融合。
- **时间意图感知重排 + Cross-Encoder 精排**：根据查询中的时间提示（`latest` 最新优先 / `range` 时间区间重叠与距离排序）融合排序，并注入时间范围上下文交由 `Qwen3-Reranker-0.6B` 精排（Top-10 -> Top-3）。
- **评测指标**：在自建 1 万条群聊消息、200 道评测集（`eval_data/`）上，**Recall@3 由 62.08% 提升至 75.58%**，**时间类查询召回由 56% 提升至 83%**。

### 3. 分层上下文记忆压缩（控制长对话 Token 预算）
在 `memory_node` 中实现增量双层压缩，使多轮对话 Token 始终稳定在预算内：
- **触发与保留策略**：默认总估算 Token 超过 `8000` 触发压缩，保留近期完整对话（`3000` Token），仅将早期对话合并增量摘要（上限 `800` Token）并通过 `Overwrite(recent)` 更新状态。
- **容错回退**：模型摘要失败时自动捕获异常并回退保留原始状态，由聊天节点临时裁剪输入，保证服务高可用。

### 4. 工具防越权与中间件成本控制
- **运行时上下文注入防越权**：`group_id` 与鉴权凭证在 FastAPI 路由校验通过后，以 `AgentRuntimeContext(AuthScope)` 注入运行时，**不暴露给 LLM Prompt 与工具入参**，从架构上杜绝 Prompt Injection 导致的跨群越权访问。
- **三类执行中间件**：
  - `ToolCallLimitMiddleware`：全局单轮工具调用上限（`run_limit=3`），单工具独立限流（`search_messages=1`、`sync_group_messages=1`），防止 Agent 死循环。
  - `AgentRetryMiddleware`：模型调用指数退避重试与异常兜底。
  - `ToolResultCacheMiddleware`：同一会话内重复工具调用结果缓存，降低推理耗时与成本。

### 5. 可观测性与系统化评测
- **监控指标**：接入 Prometheus，采集首字延迟（`AGENT_FIRST_TOKEN_DURATION` / TTFT）等关键指标。
- **离线评测集**：仓库内置 `eval_data/room_chat_v1 ~ v5` 完整数据生成脚本、检索消融实验与端到端 FastAPI 评测结果。

---

## 命名与历史数据兼容

HTTP 路径统一使用 `/groups/`，应用层、AuthScope 和 gRPC 统一使用 `group_id`。LangGraph 图名为 `group_agent`，同步工具与 SSE 名称均为 `sync_group_messages`，Prometheus 指标前缀为 `group_agent_`。升级时请同步部署前端和服务端，并更新引用旧指标的外部查询。

MySQL 使用 `group_ai_agent` 库。父块表 `group_message_parent_chunks` 仅保存 `id`、`group_id`、`seq_start`、`seq_end`。Milvus 过滤键和 Kafka 消息字段均为 `group_id`，索引主题为 `group.index.pending`，消费组为 `group-agent-indexer`。

## 目录结构

```text
room-agent/
├── src/
│   ├── agent/                      # LangGraph 核心编排层
│   │   ├── graph.py                # 状态图定义与任务路由（SUMMARY / CHAT）
│   │   ├── state.py                # GroupAgentState 状态定义
│   │   ├── context.py              # AgentRuntimeContext 运行时鉴权上下文
│   │   ├── nodes/                  # 图节点（memory / chat / summarize / interrupt）
│   │   ├── tools/                  # Agent 工具（search / sync / get_unread）
│   │   ├── prompts/                # 聊天、摘要、聚类、记忆压缩 Prompt
│   │   ├── schemas/                # Pydantic 结构化输出定义
│   │   └── utils/                  # Token 估算与对话轮次切分
│   ├── domain/                     # 领域对象（AuthScope / ChatMessage / TimeHint）
│   ├── harness/                    # 执行胶水层（解耦 Agent 与底层传输/模型）
│   │   ├── runner.py               # 流式事件运行器
│   │   ├── llm/                    # chat_agent / summary_agent / cluster / summarize_memory
│   │   ├── middleware/             # 模型重试、工具结果缓存中间件
│   │   └── grpc/                   # 面向 LinkChat 的 gRPC 业务封装
│   ├── infra/                      # 基础设施层
│   │   ├── rag/                    # 索引构建、混合检索、时间重排与 Milvus 封装
│   │   ├── model/                  # LLM / Embedding / Reranker 模型工厂
│   │   ├── mysql/                  # SQLAlchemy 异步连接与分块仓储
│   │   ├── checkpoint/             # LangGraph Checkpointer 工厂
│   │   └── monitoring.py           # Prometheus 指标定义
│   ├── transport/                  # 传输层
│   │   ├── http/                   # FastAPI 应用、SSE 路由、统一异常处理
│   │   └── grpc/                   # LinkChat gRPC Client 与 Protobuf 定义
│   └── config/config.py            # Pydantic 环境变量配置与预算校验
├── eval_data/                      # 5 个版本的 RAG 检索与端到端评测数据集及脚本
├── tests/                          # 单元测试（聚类、检索、同步工具、LLM Harness 等）
├── langgraph.json                  # LangGraph CLI 本地调试配置
├── pyproject.toml                  # 依赖管理与 Ruff / Mypy / Pytest 配置
└── Makefile                        # 测试、格式化与静态检查命令
```

---

## 完整接口清单

### 1. HTTP / SSE 接口（前缀：`/api/v1`）

| 方法 | 路径 | 鉴权 | 响应类型 | 功能说明 |
| :--- | :--- | :---: | :--- | :--- |
| `POST` | `/api/v1/groups/{group_id}/agent` | Cookie (`access_token`) | `text/event-stream` (SSE) | 校验群聊访问权限后执行 Agent 任务（未读摘要 / 群聊问答），实时流式推送结果 |
| `GET` | `/metrics` | 否 | Prometheus Text | 暴露 Prometheus 监控指标（含 `AGENT_FIRST_TOKEN_DURATION` 首字延迟等） |

#### 请求体（`AgentTaskRequest`，按 `task` 字段区分）
- **群聊未读摘要模式**：
  ```json
  {
    "task": "summary"
  }
  ```
- **群聊历史问答模式**：
  ```json
  {
    "task": "chat",
    "question": "昨天大家讨论的上线时间定在几点？"
  }
  ```

#### SSE 下行事件流（`event: <name>\ndata: <json>\n\n`）
| 事件名 (`event`) | 数据结构示例 (`data`) | 触发时机与说明 |
| :--- | :--- | :--- |
| `connected` | `{"task": "chat", "thread_id": "..."}` | 鉴权通过、SSE 连接建立成功时立即推送 |
| `compress` | `{}` | 触发分层上下文记忆压缩并成功沉淀历史摘要时推送 |
| `tool_start` | `{"tool": "search_messages", ...}` | Agent 开始调用内部工具（同步/检索群消息）时推送 |
| `tool_end` | `{"tool": "search_messages", ...}` | 工具执行完成返回结果时推送 |
| `token` | `{"content": "..."}` | LLM 流式生成的文本分片（首包自动记录 TTFT 指标） |
| `completed` | `{"task": "chat"}` | 本轮 Agent 任务执行完毕、正常结束流 |
| `error` | `{"message": "..."}` | 触发递归上限、模型执行失败或未预期异常时推送错误提示 |

---

### 2. Agent 内部工具（LLM Tool Calling，绑定运行时 `AuthScope`）

所有工具均通过 `AgentRuntimeContext` 隐式注入已校验的 `group_id` 与 `token`，**不向模型暴露群聊 ID 入参**，杜绝跨群越权：

| 工具名 | 所在模块 | 单轮调用上限 | 功能说明 |
| :--- | :--- | :---: | :--- |
| `search_messages` | `src/agent/tools/search_group_messages.py` | 1 次 | 结合时间意图与混合检索（向量 + BM25 + RRF + 时间重排 + Cross-Encoder）检索群聊历史片段，并经 gRPC 回查权威消息正文 |
| `sync_group_messages` | `src/agent/tools/sync_group_messages.py` | 1 次 | 经 gRPC 从 LinkChat 增量同步群聊最新消息，完成父子分块落库 MySQL 并写入 Milvus 混合索引 |
| `get_unread_messages` | `src/agent/tools/get_unread_messages.py` | 摘要节点按需调用 | 经 gRPC 拉取当前用户在群内的未读消息快照，用于 `SUMMARY` 模式主题聚类与摘要生成 |

---

### 3. 下游依赖的 gRPC 接口（调用 LinkChat `GroupAgentContextService`）

| RPC 方法 | 调用封装位置 | 用途 |
| :--- | :--- | :--- |
| `VerifyGroupAccess` | `src/harness/grpc/verify_group_access.py` | HTTP 入口校验 Cookie Token 及群成员权限，获取隔离的 `thread_id` |
| `GetGroupUnreadMessages` | `src/harness/grpc/get_group_unread_messages.py` | 流式拉取群聊未读消息快照 |
| `SyncGroupMessages` | `src/harness/grpc/sync_group_messages.py` | 按 `after_seq` 流式增量拉取群消息用于 RAG 建索引 |
| `SearchGroupMessages` | `src/harness/grpc/search_group_messages.py` | 按检索命中的 `seq` 区间流式回查群聊权威原文 |

---

## 技术栈

| 分类 | 技术选型 |
| :--- | :--- |
| **Agent 编排** | Python 3.10+、LangGraph、LangChain、OpenAI-Compatible LLM（默认 DeepSeek） |
| **RAG 与模型** | LlamaIndex、Milvus（稠密向量 + BM25 稀疏向量）、Qwen3-Embedding-0.6B、Qwen3-Reranker-0.6B |
| **Web 与通信** | FastAPI、Uvicorn、SSE Streaming、gRPC / Protobuf |
| **存储与监控** | MySQL（SQLAlchemy Async + asyncmy + Alembic）、Prometheus Client |
| **工程质量** | uv、Pytest、Ruff、Mypy |

---

## LinkChat 与 Group Agent 联调

三个服务端口都通过 Docker 网络 `common-bridge` 互通。按 Go 进程的运行位置选择一列，Group Agent 的 `IM_GRPC_URL` 必须指向同一套后端。

| 用途 | 开发容器 + Vite | Compose + Nginx |
| --- | --- | --- |
| LinkChat HTTP / WebSocket | `linux:8001` | `backend:8001` |
| LinkChat gRPC（`IM_GRPC_URL`） | `linux:50051` | `backend:50051` |
| Group Agent HTTP / SSE | `dl_container:8003` | `dl_container:8003` |
| 浏览器入口 | Vite 默认端口 `5173` | `http://localhost:8080` |

浏览器只向前端同源地址发请求。以群 ID `123` 为例：

```text
POST /group-agent/groups/123/agent   (Cookie: access_token)
  → Vite 或 Nginx 将 /group-agent/ 替换为 /api/v1/
  → POST http://dl_container:8003/api/v1/groups/123/agent
  → GroupAgentContextServiceStub.VerifyGroupAccess(group_id="123")
  → linux:50051 或 backend:50051
  → /group_agent.v1.GroupAgentContextService/VerifyGroupAccess
```

FastAPI 从 Cookie 读取凭证，Python 客户端通过 gRPC 的 `authorization: Bearer …` 元数据传递凭证。鉴权通过后，Group Agent 将 `group_id` 和凭证注入运行时 `AuthScope`。工具按需读取消息，客户端将已授权的 `group_id` 直接传给 gRPC 服务。助手通过原 HTTP 连接返回 `text/event-stream`。

普通 IM 请求仍走 `/api/`，WebSocket 走 `/api/v1/ws`。群管理使用 `/api/v1/groups`，助手使用 `/api/v1/groups/{group_id}/agent`。Nginx 为助手单独使用 HTTP/1.1、清空 Connection 请求头、关闭响应缓冲与缓存，并将两次上游读取之间的超时设为 300 秒。

容器名仅在共享网络中解析。宿主机直连需要发布相应端口。Compose 将后端 HTTP 发布为 `8001:8001`，gRPC 仅供容器内调用。已有开发容器的宿主机映射不会随项目配置自动变化。

### 如何确认联调成功

1. 修改端口后重启对应服务，更新 Nginx 配置后重新构建并部署前端。在共享网络内检查 LinkChat 的 `/readyz` 和 Group Agent 的 `/metrics/`。
2. 用已登录的群成员账号打开群聊助手，发起一次未读摘要。浏览器网络面板应显示上述 POST 请求返回 HTTP 200 和 `text/event-stream`，事件从 `connected` 开始，正常结束时收到 `completed`。
3. 若返回 404，检查代理是否把路径改写为 `/api/v1/groups/…`。若返回 502，检查 `dl_container:8003` 的监听与 Docker 网络。若 gRPC 返回 `UNIMPLEMENTED`，核对服务全名和生成的 Stub。

## 快速启动

### 1. 环境准备
在 `dl_container` 的 `/workspace/data/agent/project/room-agent` 下执行以下命令。建议使用 Python 3.11 和 `uv`。启动前准备好 LinkChat gRPC、MySQL、Milvus 和 Kafka。确保数据库存在且账号有建表权限，容器内能解析各服务地址。LinkChat Compose 中执行 `docker compose up -d milvus` 启动 `backend-milvus`。在同一 `common-bridge` 网络通过 `http://milvus:19530` 连接。Group Agent 仍在 `dl_container` 中单独启动。

启动时会检查 父块表 `group_message_parent_chunks`。若服务账号没有建表权限，请由数据库维护者按当前 ORM 模型预建缺失表。出现 MySQL 1142 时，先检查异常中的表名与权限。跳过 FastAPI lifespan 会同时跳过向量索引、重排模型和 Kafka 的初始化，不能用于正式部署。

```bash
# 安装依赖
uv sync
```

### 2. 配置环境变量
在项目根目录创建 `.env` 文件，参考 `src/config/config.py` 配置核心项：

```env
# LLM 配置
AGENT_KEY=your_api_key
AGENT_BASE_URL=https://api.deepseek.com/v1
AGENT_MODEL=deepseek-chat

# 服务与 LinkChat gRPC 连接
SERVER_HOST=0.0.0.0
SERVER_PORT=8003
# 开发容器使用 linux，Compose 部署时改用 backend:50051
IM_GRPC_URL=linux:50051

# 存储与向量库
MYSQL_URL=mysql+asyncmy://user:your_password@mysql:3306/group_ai_agent
MILVUS_URI=http://milvus:19530
MILVUS_HYBRID_COLLECTION=group_message_child_chunks_hybrid
KAFKA_INDEX_TOPIC=group.index.pending
KAFKA_INDEX_GROUP=group-agent-indexer
KAFKA_BOOTSTRAP_SERVERS=kafka:9092
RAG_DEVICE=cpu
```

示例中的 `mysql`、`milvus`、`kafka` 是共享网络内的服务名，请按实际部署替换。保留 `MILVUS_URI` 的 `http://` 或 `https://` 前缀，否则 PyMilvus 可能在导入阶段报 `Illegal uri`。进程环境变量优先于 `.env`。

### 3. 启动 FastAPI

```bash
uv run python -m transport.http.server
```

该入口读取 `SERVER_HOST` 和 `SERVER_PORT`。启动时会初始化数据库表、向量索引、重排模型和 Kafka 客户端。若 `8003` 未监听，先检查启动日志和依赖连接。单独运行 `uv run langgraph dev` 仅用于调试状态图。

### 4. 更新 gRPC Stub（仅协议变更时）

协议以 LinkChat 的 `backend/core/interfaces/grpc/pb/group_agent.proto` 为准。更新时原样复制到 `src/transport/grpc/proto/group_agent.proto`，在 dl_container 项目根目录运行以下命令重新生成 Python 文件（当前使用 grpcio-tools 1.81.1）。

```bash
.venv/bin/python -m grpc_tools.protoc -I src --python_out=src --pyi_out=src --grpc_python_out=src src/transport/grpc/proto/group_agent.proto
```

生成后检查 `group_agent_pb2.py`、`group_agent_pb2.pyi` 和 `group_agent_pb2_grpc.py`。确认两端 Proto 文件的 SHA-256 一致，四个 RPC 的全路径均以 `/group_agent.v1.GroupAgentContextService/` 开头。

### 5. 验证

```bash
# 先检查检索、未读消息和增量同步的 gRPC 契约
.venv/bin/python -m pytest -q tests/test_search_messages_stream.py tests/test_unread_messages_stream.py tests/test_message_index.py::test_harness_indexes_only_after_complete_stream

# 再运行完整测试集
.venv/bin/python -m pytest -q
```

流式测试使用本地测试服务或模拟客户端。真实登录态、群成员权限和代理转发需按上面的联调步骤单独确认。

---

## 关联项目

- **[LinkChat](https://github.com/ZoranYuan/LinkChat)**：基于 Go + Kafka + Redis + MySQL 的高并发即时通讯系统，作为本服务的权威群聊消息数据源与鉴权中心。
