# TECH_SPEC — `astrbot_plugin_prompt_cache_optimizer`（记忆保鲜盒）

## 1. 定位与 Non-Goals
- **核心定位**：零 LLM 工具占用的 Prompt KV Cache 前缀稳定器、缓存命中率与上下文已用可观测探针，以及 200K+ 大上下文昼夜分态保活守护。
- **Non-Goals**：不强行改写 `system_prompt` 头/中段变动（防止静默覆盖用户热更新 Persona 或上层插件契约）；不编造虚假模型上下文窗口上限；不阻塞主对话事件流。

## 2. 对外工具、命令与 Hook 契约
- **LLM Tools**：0 个（保持零工具税）。
- **Hooks**：
  - `@filter.on_llm_request(priority=-10000)`：末位执行确定性工具与 Schema 排序、安全下沉纯尾段动态 `system_prompt` 到 `extra_user_content_parts`、记录前缀归因与 `ctx_msg_count`。
  - `@filter.on_llm_tool_respond()`：超大工具返回字符告警（默认 `>8192` 字符）。
  - `@filter.on_llm_response()`：输出缓存命中率、命中/未命中/输入/输出 token 与 `上下文已用`（仅采信真实模型上限，无可靠上限时如实展示 `tok`），记录疑似淘汰归因。
  - `@filter.event_message_type(ALL, priority=-9000)`：轻量被动记录群未读摘要供白天心跳扫群决策。
- **命令**：管理员诊断命令 `/cache_stat`。

## 3. 硬边界（并发互斥 / 内存上限 / 前缀保护）
1. **心跳非阻塞跳过 + 版本号 CAS**：
   - `_run_single_heartbeat()` 发起前通过 `_is_session_lock_busy(umo)` 非阻塞探测 `session_lock_manager`（不分配新锁、绝不排队阻塞主对话）；锁繁忙直接跳过本轮心跳；
   - `prov.text_chat()` 在锁外执行，返回前核验会话 `req_seq` / `last_req_ts` 与锁空闲状态；若期间有真实对话介入则静默丢弃冒泡且绝不覆写 `last_req_ts` / `consecutive_heartbeats`。
2. **内存快照 LRU 上限**：
   - 子代理（`agent_role == "sub"`）与关闭心跳时**不保留**完整 `contexts_snap`；
   - 仅对最近 `MAX_CONTEXT_SNAP_SESSIONS = 32` 个主代理会话保留 `contexts_snap`，超额仅清理最旧会话的快照列表而保留轻量前缀哈希与统计元数据；`_session_state` 总条目上限 `500`。
3. **心跳防扰民**：深夜/无新消息纯静默保活；无人回复连续保活上限 `heartbeat_max_consecutive`（默认 `2`）。

## 4. 可量化 SLO
- 主代理连续轮次前缀稳定率：`>=98%`。
- 心跳阻塞真实群聊或滞后插嘴率：`0%`。
- `_session_state` 常驻完整快照会话数：`<=32`。

## 5. 补丁 vs 机制 ADR 与仓归属
- **ADR 决策**：
  - 采用 **非阻塞锁探测 + 版本号 CAS** 轻补丁（显式否决在 `prov.text_chat()` 期间长持 `session_lock_manager` 锁，避免阻塞 3~15s 真实群聊回复）；
  - 采用 **按需快照 + 32 槽位 LRU** 轻补丁治理内存上限；
  - **刻意 NO-OP**：绝不改写 `system_prompt` 头/中段变动，仅做观测归因。
- **仓归属与脱敏**：私有备份仓 `astrbot-plugins-assets`（`astrbot_plugins/astrbot_plugin_prompt_cache_optimizer/`）；排除 `data/`、`__pycache__`。

## 6. 测试隔离契约
- 全量单测（`test_prompt_cache_optimizer.py`）纯内存 mock `Context`/`Provider`/`session_lock_manager`，零磁盘写入、零外网请求；
- 使用 AstrBot venv `-B` 连续双跑全量单测（含 AST 日志规范审计），验证生产目录零污染。
