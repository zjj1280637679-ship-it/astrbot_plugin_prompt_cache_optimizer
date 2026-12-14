<div align="center">

<img src="logo.png" width="116" height="116" alt="Prompt Cache 命中优化与监控 Logo" />

# ⚡ Prompt Cache 护航者 (`astrbot_plugin_prompt_cache_optimizer`)

**零 LLM 工具占用的多厂商前缀缓存（KV Cache）稳态护航、命中率归因观测与 200K+ 大上下文保活心跳插件**

[![Version](https://img.shields.io/badge/version-v1.0.0-3b82f6?style=flat-square)](#)
[![AstrBot](https://img.shields.io/badge/AstrBot-%3E%3D4.16-10b981?style=flat-square)](https://github.com/AstrBotDevs/AstrBot)
[![LLM Tools](https://img.shields.io/badge/LLM%20Tools-0%20占用-f59e0b?style=flat-square)](#核心架构与工作流)
[![Hook Priority](https://img.shields.io/badge/Hook-priority%20--10000%20尾闸-8b5cf6?style=flat-square)](#核心架构与工作流)
[![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

</div>

---

## 为什么要装「Prompt Cache 护航者」？

在高活跃群聊里挂满十几个插件跑长上下文，Token 账单飙升往往不是因为聊得多，而是**前缀缓存（KV Cache）在不知不觉中反复雪崩**：
1. **工具顺序暗中抖动**：插件热重载或字典遍历顺序微变，导致 `tools` Schema 字节序变化，整段缓存瞬间清零；
2. **动态文本污染 `system_prompt`**：其他插件每轮往系统提示词末尾拼时间戳、在线状态或临时提示，Node-0 前缀轮轮失配；
3. **主/子代理互相误报**：子代理切模型或工具集，干扰主代理的缓存基线统计；
4. **200K+ 黄金大上下文夜间过期**：辛苦攒满的 95% 折扣前缀，睡一觉超过服务端 LRU 窗口就全失效了。

**Prompt Cache 护航者**以 `priority=-10000` 站在 `on_llm_request` 管线最末端，**零工具占用、只读观测 + 无感稳态护航**，把多厂商前缀缓存命中率死死锁在高位！

---

## 核心架构与工作流

```mermaid
flowchart LR
    A["其他插件注入<br/>on_llm_request"] --> B["⚡ 护航者尾闸<br/>priority = -10000"]
    B --> C["确定性排序<br/>func_tool 与 Schema 键名"]
    C --> D["动态 system_prompt 尾段<br/>自动下沉至用户尾段"]
    D --> E["上游 LLM 请求<br/>高命中 KV Cache"]
    E --> F["on_llm_response<br/>按 (session, model, role) 归因"]
    F --> G["逐轮输出命中率 / 耗时 / 变动归因"]
    H["200K+ 空闲会话<br/>接近 LRU 窗口"] --> I["静默保活心跳 / 昼间轻扫群"]
```

### 无护航裸跑 vs ⚡ Prompt Cache 护航者

| 痛点 | 无护航裸跑 | ⚡ Prompt Cache 护航者 |
|---|---|---|
| **工具列表顺序** | 热重载后顺序漂移，整批缓存失效 | **确定性排序工具名与参数 Schema 键名**，前缀字节级稳定 |
| **动态 `system_prompt`** | 每次追加易变信息直接击穿 Node-0 | 自动识别并**下沉易变尾段至 `extra_user_content_parts`** |
| **缓存掉线排障** | 只看到账单变贵，不知道谁动了前缀 | 逐轮日志精准归因：**首次 / 稳定 / 工具增删 / system_prompt 变动** |
| **主/子代理基线** | 子代理调用干扰主代理监控 | 按 **`(session_id, model, agent_role)` 独立跟踪基线** |
| **200K+ 夜间过期** | 空闲 6 小时后缓存被服务端 LRU 淘汰 | **5.5h 空闲保活心跳**（深夜纯静默、白天可选顺便扫群冒泡） |

---

## 配置项速查

| 字段 | 说明 | 默认值 |
|---|---|---|
| `enabled` | 总闸：启用缓存稳态优化与命中率归因监控 | `true` |
| `sort_tools_deterministically` | 对 `func_tool` 及参数 Schema 键名做确定性排序 | `true` |
| `stabilize_volatile_system_prompt` | 自动将系统提示词末尾动态文本下沉至用户尾段 | `true` |
| `tool_result_warn_chars` | 单次工具返回超长告警阈值（字符） | `8192` |
| `show_prefix_diff` | 日志输出前缀变动归因标签 | `true` |
| `show_cumulative_stats` | 日志附带自启动以来的全局累计缓存命中率 | `true` |
| `show_latency_ms` | 日志附带 LLM 端到端响应耗时（ms） | `true` |
| `enable_cache_heartbeat` | 启用 200K+ 大上下文空闲保活心跳 | `true` |
| `heartbeat_min_tokens` | 触发保活心跳的最小输入 Token 规模 | `200000` |
| `heartbeat_idle_hours` | 空闲触发保活间隔（小时，建议卡在 6h 下界前） | `5.5` |
| `heartbeat_max_consecutive` | 无人互动时最大连续保活次数（防止死群无限续命） | `2` |
| `heartbeat_allow_daytime_chime` | 白天清醒时段保活时允许视新消息自然插一句 | `true` |
| `heartbeat_day_start_hour` / `end_hour` | 白天允许冒泡的起止小时（`23:59` 后自动切深夜纯静默） | `8` / `23` |

---

## 工程边界与架构规范

- **零 LLM 工具占用**：不向模型注册任何 Function Tool，零额外上下文开销；
- **零隐私硬编码**：所有统计与心跳均运行于内存与 AstrBot 原生会话接口，完整架构与 ADR 决策请参阅 [TECH_SPEC.md](TECH_SPEC.md)。

## 开源许可

[MIT License](LICENSE)
