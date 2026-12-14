from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, register

_SILENCE_TOKENS = ("[SILENCE]", "NO_REPLY", "SILENCE", "[NO_REPLY]")
MAX_CONTEXT_SNAP_SESSIONS = 32


def _is_session_lock_busy(session_id: str) -> bool:
    """Non-blocking check whether AstrBot's session_lock_manager currently holds a lock
    for session_id, without creating or allocating a new Lock entry."""
    if not session_id:
        return False
    try:
        from astrbot.core.utils.session_lock import session_lock_manager

        mgr = session_lock_manager._get_loop_manager()
        locks = getattr(mgr, "_locks", None)
        if isinstance(locks, dict) and session_id in locks:
            return bool(locks[session_id].locked())
        return False
    except Exception:
        return False


def _format_idle_duration(seconds: float | None) -> str:
    if seconds is None:
        return "首次"
    sec = max(0.0, float(seconds))
    if sec < 60:
        return f"{int(round(sec))}s"
    if sec < 3600:
        return f"{sec / 60.0:.1f}m"
    return f"{sec / 3600.0:.1f}h"


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    val = getattr(obj, name, None)
    if val is not None:
        return val
    # Pydantic v2 extra fields (e.g. DeepSeek prompt_cache_hit_tokens on CompletionUsage)
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict) and name in extra:
        return extra[name]
    return default


def _to_int(val: Any) -> int:
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def format_context_used(
    input_total: int,
    *,
    has_usage: bool = True,
    context_limit: int | None = None,
    msg_count: int | None = None,
) -> str:
    """Format real context-used telemetry without ever fabricating a window limit."""
    count_int = _to_int(msg_count) if msg_count is not None else 0
    if not has_usage or input_total <= 0:
        return f"上下文已用=N/A ({count_int}条)" if count_int > 0 else "上下文已用=N/A"
    limit_int = _to_int(context_limit) if context_limit is not None else 0
    if limit_int > 0:
        pct = input_total / limit_int * 100.0
        if count_int > 0:
            return f"上下文已用={input_total:,}/{limit_int:,}({pct:.1f}%, {count_int}条)"
        return f"上下文已用={input_total:,}/{limit_int:,}({pct:.1f}%)"
    if count_int > 0:
        return f"上下文已用={input_total:,} tok ({count_int}条)"
    return f"上下文已用={input_total:,} tok"


def _canonicalize_json(obj: Any) -> Any:
    """Recursively sort dict keys so JSON schema serialization is byte-identical across runs."""
    if isinstance(obj, dict):
        return {k: _canonicalize_json(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_canonicalize_json(item) for item in obj]
    return obj


def canonicalize_tool_set(func_tool: Any) -> tuple[list[str], str]:
    """Deterministically sort tools by code-unit name (matching DeepSeek Harness orderTools)
    and canonicalize parameter schema key order. Returns (sorted_names, schema_fingerprint)."""
    if func_tool is None:
        return [], "none"
    tools = getattr(func_tool, "tools", None)
    if not isinstance(tools, list) or not tools:
        return [], "none"

    tools.sort(key=lambda t: str(getattr(t, "name", "") or ""))
    sig_parts: list[str] = []
    names: list[str] = []
    for t in tools:
        name = str(getattr(t, "name", "") or "")
        desc = str(getattr(t, "description", "") or "")
        params = getattr(t, "parameters", None)
        if isinstance(params, dict):
            canon = _canonicalize_json(params)
            try:
                t.parameters = canon
            except Exception:
                pass
            params_str = json.dumps(canon, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        else:
            params_str = ""
        names.append(name)
        sig_parts.append(f"{name}\x1f{desc}\x1f{params_str}")

    fp = hashlib.sha256("\x1e".join(sig_parts).encode("utf-8", errors="replace")).hexdigest()[:12]
    return names, fp


def _hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()[:12]


def _short_session_label(event: AstrMessageEvent) -> str:
    gid = str(event.get_group_id() or "").strip() if hasattr(event, "get_group_id") else ""
    if gid:
        return f"群:{gid}"
    uid = str(event.get_sender_id() or "").strip() if hasattr(event, "get_sender_id") else ""
    if uid:
        return f"私聊:{uid}"
    umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
    return umo[-24:] if umo else "unknown"


def _append_user_reminder(req: ProviderRequest, text: str) -> bool:
    parts = getattr(req, "extra_user_content_parts", None)
    if isinstance(parts, list):
        parts.append({"type": "text", "text": f"<system_reminder>\n{text}\n</system_reminder>"})
        return True
    return False


def _measure_tool_result_chars(tool_result: Any) -> int:
    if tool_result is None:
        return 0
    if isinstance(tool_result, str):
        return len(tool_result)
    content = getattr(tool_result, "content", None)
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for item in content:
            if isinstance(item, str):
                total += len(item)
            elif isinstance(item, dict):
                total += len(str(item.get("text") or ""))
            else:
                txt = getattr(item, "text", None)
                if isinstance(txt, str):
                    total += len(txt)
        return total
    return len(str(tool_result))


def extract_cache_metrics(resp: Any) -> dict[str, Any]:
    """Extract normalized input/cached/miss/output token metrics across AstrBot TokenUsage
    plus raw provider payloads (DeepSeek, OpenAI, Anthropic, Gemini)."""
    raw = getattr(resp, "raw_completion", None)
    raw_usage = _get_field(raw, "usage") or _get_field(raw, "usage_metadata")
    usage = getattr(resp, "usage", None)

    model = str(_get_field(raw, "model") or "").strip()

    input_cached = _to_int(_get_field(usage, "input_cached", 0))
    input_other = _to_int(_get_field(usage, "input_other", 0))
    output_tokens = _to_int(_get_field(usage, "output", 0))
    cache_creation = 0
    has_usage = usage is not None

    if raw_usage is not None:
        has_usage = True
        ds_hit = _to_int(_get_field(raw_usage, "prompt_cache_hit_tokens", 0))
        ds_miss = _to_int(_get_field(raw_usage, "prompt_cache_miss_tokens", 0))

        details = _get_field(raw_usage, "prompt_tokens_details") or _get_field(raw_usage, "input_tokens_details")
        oai_cached = _to_int(_get_field(details, "cached_tokens", 0))

        anth_read = _to_int(_get_field(raw_usage, "cache_read_input_tokens", 0))
        anth_create = _to_int(_get_field(raw_usage, "cache_creation_input_tokens", 0))
        gem_cached = _to_int(_get_field(raw_usage, "cached_content_token_count", 0))

        best_cached = max(input_cached, ds_hit, oai_cached, anth_read, gem_cached)
        cache_creation = anth_create

        raw_prompt = (
            _to_int(_get_field(raw_usage, "prompt_tokens", 0))
            or _to_int(_get_field(raw_usage, "input_tokens", 0))
            or _to_int(_get_field(raw_usage, "prompt_token_count", 0))
        )
        raw_out = (
            _to_int(_get_field(raw_usage, "completion_tokens", 0))
            or _to_int(_get_field(raw_usage, "output_tokens", 0))
            or _to_int(_get_field(raw_usage, "candidates_token_count", 0))
        )

        if ds_hit > 0 or ds_miss > 0:
            input_cached = ds_hit
            input_other = ds_miss
        elif raw_prompt > 0:
            input_cached = best_cached
            if anth_read > 0 or anth_create > 0:
                input_other = raw_prompt + anth_create
            else:
                input_other = max(0, raw_prompt - best_cached)
        elif best_cached > input_cached:
            delta = best_cached - input_cached
            input_cached = best_cached
            input_other = max(0, input_other - delta)

        if raw_out > 0 and output_tokens == 0:
            output_tokens = raw_out

    input_total = input_cached + input_other
    hit_rate = (input_cached / input_total * 100.0) if input_total > 0 else 0.0
    return {
        "has_usage": has_usage and (input_total > 0 or output_tokens > 0),
        "model": model,
        "input_total": input_total,
        "input_cached": input_cached,
        "input_miss": input_other,
        "cache_creation": cache_creation,
        "output": output_tokens,
        "hit_rate": hit_rate,
    }


@register(
    "astrbot_plugin_prompt_cache_optimizer",
    "zjj1280637679-ship-it",
    "对标 DeepSeek Harness 前缀缓存设计：确定性排序工具与 Schema、自动下沉动态 system_prompt 尾段、大工具返回告警及每轮缓存命中日志（零 LLM 工具占用）",
    "1.0.0",
)
class PromptCacheOptimizerPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.sort_tools_deterministically = bool(self.config.get("sort_tools_deterministically", True))
        self.stabilize_volatile_system_prompt = bool(self.config.get("stabilize_volatile_system_prompt", True))
        self.tool_result_warn_chars = _to_int(self.config.get("tool_result_warn_chars", 8192))
        self.show_prefix_diff = bool(self.config.get("show_prefix_diff", True))
        self.show_cumulative_stats = bool(self.config.get("show_cumulative_stats", True))
        self.show_latency_ms = bool(self.config.get("show_latency_ms", True))

        # 200K+ 大上下文昼夜分态缓存保活心跳配置
        self.enable_cache_heartbeat = bool(self.config.get("enable_cache_heartbeat", True))
        self.heartbeat_min_tokens = max(10_000, _to_int(self.config.get("heartbeat_min_tokens", 200_000)))
        try:
            self.heartbeat_idle_hours = max(0.5, float(self.config.get("heartbeat_idle_hours", 5.5)))
        except (TypeError, ValueError):
            self.heartbeat_idle_hours = 5.5
        self.heartbeat_max_consecutive = max(1, min(10, _to_int(self.config.get("heartbeat_max_consecutive", 2))))
        self.heartbeat_allow_daytime_chime = bool(self.config.get("heartbeat_allow_daytime_chime", True))
        self.heartbeat_day_start_hour = max(0, min(23, _to_int(self.config.get("heartbeat_day_start_hour", 8))))
        self.heartbeat_day_end_hour = max(0, min(23, _to_int(self.config.get("heartbeat_day_end_hour", 23))))

        # Per-session baseline & cache lifecycle telemetry
        self._session_state: dict[str, dict[str, Any]] = {}
        # LRU tracker for state_keys holding full contexts_snap (capped at MAX_CONTEXT_SNAP_SESSIONS)
        self._snap_lru: dict[str, None] = {}
        # Passive unread group buffer since last bot LLM turn (for daytime scan-and-chime heartbeat)
        self._unread_group_msgs: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=25))
        self._heartbeat_task: asyncio.Task[Any] | None = None
        self._heartbeat_inflight: set[str] = set()

        self._total_turns = 0
        self._total_input = 0
        self._total_cached = 0
        self._total_output = 0
        self._non_first_turns = 0
        self._stable_prefix_turns = 0
        self._demoted_sys_suffix_count = 0
        self._suspected_evictions = 0
        self._heartbeat_silent_runs = 0
        self._heartbeat_chime_runs = 0
        self._drift_reasons: Counter[str] = Counter()
        self._oversized_tool_warns: Counter[str] = Counter()

        logger.info(
            "[cache_opt] Prompt Cache 命中优化与监控插件已就绪 "
            f"(工具排序={'开' if self.sort_tools_deterministically else '关'}, "
            f"动态system下沉={'开' if self.stabilize_volatile_system_prompt else '关'}, "
            f"大工具告警阈值={self.tool_result_warn_chars}字符, "
            f"大上下文心跳={'开' if self.enable_cache_heartbeat else '关'}"
            f"[≥{self.heartbeat_min_tokens // 1000}K / {self.heartbeat_idle_hours:g}h / 最多{self.heartbeat_max_consecutive}次])"
        )

    async def initialize(self) -> None:
        if self.enable_cache_heartbeat and self._heartbeat_task is None:
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def terminate(self) -> None:
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None

    @filter.event_message_type(filter.EventMessageType.ALL, priority=-9000)
    async def on_passive_group_msg(self, event: AstrMessageEvent) -> None:
        """极轻被动记录群友新消息，供白天 200K+ 缓存保活心跳扫群决策使用（零开销，不改事件流）。"""
        if not self.enabled or not self.enable_cache_heartbeat:
            return
        if hasattr(event, "is_private_chat") and event.is_private_chat():
            return
        gid = str(event.get_group_id() if hasattr(event, "get_group_id") else "").strip()
        if not gid:
            return
        self_id = str(getattr(getattr(event, "message_obj", None), "self_id", "") or "").strip()
        sender_id = str(event.get_sender_id() if hasattr(event, "get_sender_id") else "").strip()
        if self_id and sender_id and self_id == sender_id:
            return
        txt = str(getattr(event, "message_str", "") or "").strip()
        if not txt:
            return
        sid = str(getattr(event, "unified_msg_origin", "") or f"群:{gid}")
        sender_name = str(event.get_sender_name() if hasattr(event, "get_sender_name") else sender_id)
        self._unread_group_msgs[sid].append(
            {
                "ts": time.time(),
                "sender": sender_name,
                "user_id": sender_id,
                "text": txt[:200],
            }
        )

    @filter.on_llm_request(priority=-10000)
    async def on_llm_req(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """Run LAST among on_llm_request hooks so all plugins have finished modifying
        tools/system_prompt before we canonicalize order and protect prefix stability."""
        if not self.enabled:
            return

        sid = str(getattr(event, "unified_msg_origin", "") or _short_session_label(event))
        req_model = str(getattr(req, "model", "") or "").strip() or "default"

        # 1. Deterministic tool & schema ordering (DeepSeek Harness orderTools)
        if self.sort_tools_deterministically and getattr(req, "func_tool", None) is not None:
            tool_names, tool_fp = canonicalize_tool_set(req.func_tool)
        else:
            ft = getattr(req, "func_tool", None)
            raw_tools = getattr(ft, "tools", None) if ft is not None else None
            tool_names = [str(getattr(t, "name", "") or "") for t in (raw_tools or [])]
            tool_fp = _hash_text("|".join(tool_names)) if tool_names else "none"

        # Isolate Main Agent prefix baseline from delegated subagent / helper turns on the same session
        cur_sys_probe = str(getattr(req, "system_prompt", "") or "")
        main_key_same_model = f"{sid}||{req_model}||main"
        existing_main = self._session_state.get(main_key_same_model)
        if existing_main is None:
            for k_ex, v_ex in self._session_state.items():
                if v_ex.get("sid") == sid and v_ex.get("agent_role") == "main":
                    existing_main = v_ex
                    break
        is_delegated = bool(getattr(event, "get_extra", lambda *_: None)("_is_subagent"))
        if (
            not is_delegated
            and existing_main is not None
            and "spawn_agent" not in tool_names
            and len(existing_main.get("tool_names") or []) >= 5
            and len(tool_names) <= 4
            and cur_sys_probe
            and existing_main.get("sys_text")
            and not cur_sys_probe.startswith(existing_main["sys_text"][:80])
        ):
            is_delegated = True
        agent_role = "sub" if is_delegated else "main"
        state_key = f"{sid}||{req_model}||{agent_role}"
        prev = self._session_state.get(state_key)

        # 2. Protect system_prompt node-0 stability by demoting volatile appended tail
        cur_sys = str(getattr(req, "system_prompt", "") or "")
        demoted = False
        if (
            self.stabilize_volatile_system_prompt
            and prev is not None
            and prev["sys_text"]
            and len(cur_sys) > len(prev["sys_text"])
            and cur_sys.startswith(prev["sys_text"])
        ):
            delta = cur_sys[len(prev["sys_text"]) :].strip()
            if delta and _append_user_reminder(req, delta):
                req.system_prompt = prev["sys_text"]
                cur_sys = prev["sys_text"]
                demoted = True
                self._demoted_sys_suffix_count += 1

        sys_h = _hash_text(cur_sys)

        # 3. Prefix stability diagnostics & attribution
        if prev is None:
            prefix_status = "首次"
        else:
            self._non_first_turns += 1
            diffs: list[str] = []
            if prev["sys_h"] != sys_h:
                reason = f"system_prompt变动({len(prev['sys_text'])}->{len(cur_sys)})"
                diffs.append(reason)
                self._drift_reasons["system_prompt变动"] += 1
            if prev["tool_names"] != tool_names:
                old_set = set(prev["tool_names"])
                new_set = set(tool_names)
                added = sorted(new_set - old_set)
                removed = sorted(old_set - new_set)
                if added or removed:
                    toks = [f"+{x}" for x in added[:3]] + [f"-{x}" for x in removed[:3]]
                    diffs.append(f"工具增删({','.join(toks)})")
                    self._drift_reasons[f"工具增删({','.join(toks)})"] += 1
                else:
                    diffs.append("工具顺序变动")
                    self._drift_reasons["工具顺序变动"] += 1
            elif prev["tool_fp"] != tool_fp:
                diffs.append("工具Schema变动")
                self._drift_reasons["工具Schema变动"] += 1

            if diffs:
                prefix_status = "+".join(diffs)
            else:
                self._stable_prefix_turns += 1
                prefix_status = "稳定(已护航下沉动态尾段)" if demoted else "稳定"

        prev_ts = prev.get("last_req_ts") if prev else None
        prev_hit = prev.get("last_hit_rate") if prev else None
        prev_in = prev.get("last_input_tokens", 0) if prev else 0
        prev_seq = int(prev.get("req_seq") or 0) if prev else 0
        gid = str(event.get_group_id() if hasattr(event, "get_group_id") else "").strip()
        is_private = bool(event.is_private_chat()) if hasattr(event, "is_private_chat") else (not bool(gid))
        raw_ctx = getattr(req, "contexts", None)
        ctx_msg_count = len(raw_ctx) if isinstance(raw_ctx, list) else 0
        # Subagents and heartbeat-disabled mode do not retain full contexts_snap in memory
        keep_snap = (
            agent_role != "sub"
            and self.enable_cache_heartbeat
            and isinstance(raw_ctx, list)
            and bool(raw_ctx)
        )
        ctx_snap = list(raw_ctx) if keep_snap else []

        self._session_state[state_key] = {
            "sys_text": cur_sys,
            "sys_h": sys_h,
            "tool_names": tool_names,
            "tool_fp": tool_fp,
            "umo": str(getattr(event, "unified_msg_origin", "") or ""),
            "sid": sid,
            "agent_role": agent_role,
            "label": _short_session_label(event),
            "group_id": gid,
            "is_private": is_private,
            "model": req_model,
            "func_tool": getattr(req, "func_tool", None),
            "contexts_snap": ctx_snap,
            "last_prompt": str(getattr(req, "prompt", "") or ""),
            "last_req_ts": prev_ts,
            "last_hit_rate": prev_hit,
            "last_input_tokens": prev_in,
            "req_seq": prev_seq + 1,
            "consecutive_heartbeats": 0,
        }
        if keep_snap:
            self._snap_lru.pop(state_key, None)
            self._snap_lru[state_key] = None
            while len(self._snap_lru) > MAX_CONTEXT_SNAP_SESSIONS:
                evict_key = next(iter(self._snap_lru))
                self._snap_lru.pop(evict_key, None)
                evict_st = self._session_state.get(evict_key)
                if evict_st is not None:
                    evict_st["contexts_snap"] = []
        else:
            self._snap_lru.pop(state_key, None)

        if len(self._session_state) > 500:
            oldest_key = next(iter(self._session_state))
            self._session_state.pop(oldest_key, None)
            self._snap_lru.pop(oldest_key, None)

        event.set_extra(
            "_cache_opt_req_meta",
            {
                "sid": sid,
                "state_key": state_key,
                "agent_role": agent_role,
                "t0": time.perf_counter(),
                "wall_now": time.time(),
                "prev_ts": prev_ts,
                "prev_hit_rate": prev_hit,
                "model": req_model,
                "prefix_status": prefix_status,
                "tool_count": len(tool_names),
                "ctx_msg_count": ctx_msg_count,
            },
        )

    @filter.on_llm_tool_respond()
    async def on_tool_respond(
        self,
        event: AstrMessageEvent,
        tool: Any,
        tool_args: dict | None,
        tool_result: Any,
    ) -> None:
        if not self.enabled or self.tool_result_warn_chars <= 0:
            return
        chars = _measure_tool_result_chars(tool_result)
        if chars > self.tool_result_warn_chars:
            tname = str(getattr(tool, "name", "") or "unknown_tool")
            self._oversized_tool_warns[tname] += 1
            logger.warning(
                f"[cache_opt] 大体积工具返回告警 | 会话={_short_session_label(event)} | "
                f"工具={tname} | 长度={chars:,}字符 (>阈值 {self.tool_result_warn_chars:,}) — "
                "单次输出过长会加速触发上下文压缩并缩短前缀缓存寿命"
            )

    async def _resolve_context_limit(
        self, umo: str, model: str, resp: Any = None
    ) -> int | None:
        """Resolve a real, authoritative context window limit (never guesses/fabricates)."""
        raw = getattr(resp, "raw_completion", None) if resp is not None else None
        for field in ("max_context_tokens", "context_window"):
            direct = _to_int(_get_field(raw, field, 0))
            if direct > 0:
                return direct

        norm_model = str(model or "").strip()
        prov = await self._resolve_provider_for_umo(umo) if umo else None
        if prov is not None:
            prov_cfg = getattr(prov, "provider_config", None)
            prov_model = ""
            if hasattr(prov, "get_model"):
                try:
                    prov_model = str(prov.get_model() or "").strip()
                except Exception:
                    prov_model = ""
            if not prov_model and isinstance(prov_cfg, dict):
                prov_model = str(prov_cfg.get("model") or "").strip()
            model_matches = (
                not norm_model
                or norm_model == "default"
                or not prov_model
                or norm_model == prov_model
                or norm_model.endswith("/" + prov_model)
                or prov_model.endswith("/" + norm_model)
            )
            if model_matches and isinstance(prov_cfg, dict):
                for field in ("max_context_tokens", "context_window"):
                    cfg_limit = _to_int(prov_cfg.get(field, 0))
                    if cfg_limit > 0:
                        return cfg_limit

        if norm_model and norm_model != "default":
            try:
                from astrbot.core.utils.llm_metadata import LLM_METADATAS

                candidates = [norm_model]
                if "/" in norm_model:
                    candidates.append(norm_model.split("/", 1)[-1])
                for cand in candidates:
                    info = LLM_METADATAS.get(cand)
                    if isinstance(info, dict):
                        limit_obj = info.get("limit")
                        if isinstance(limit_obj, dict):
                            ctx_lim = _to_int(limit_obj.get("context", 0))
                            if ctx_lim > 0:
                                return ctx_lim
            except Exception:
                pass
        return None

    @filter.on_llm_response()
    async def on_llm_resp(self, event: AstrMessageEvent, resp: LLMResponse) -> None:
        if not self.enabled:
            return
        m = extract_cache_metrics(resp)
        meta = event.get_extra("_cache_opt_req_meta", None) or {}
        sid = str(meta.get("sid") or getattr(event, "unified_msg_origin", "") or _short_session_label(event))
        state_key = str(meta.get("state_key") or sid)
        agent_role = str(meta.get("agent_role") or "main")
        sess = _short_session_label(event)
        model = m["model"] or str(meta.get("model") or "") or "default"
        now_ts = time.time()
        prev_ts = meta.get("prev_ts")
        prev_hit = meta.get("prev_hit_rate")
        idle_sec = (now_ts - float(prev_ts)) if isinstance(prev_ts, (int, float)) else None

        # Update session lifecycle & clear unread buffer upon real main-agent turn
        st = self._session_state.get(state_key)
        if st is not None:
            st["last_req_ts"] = now_ts
            st["req_seq"] = int(st.get("req_seq") or 0) + 1
            st["consecutive_heartbeats"] = 0
            if m["model"]:
                st["model"] = m["model"]
            if m["has_usage"]:
                st["last_input_tokens"] = m["input_total"]
                st["last_hit_rate"] = m["hit_rate"]
        if agent_role == "main":
            self._unread_group_msgs.pop(sid, None)

        eviction_note = ""
        prefix_st = str(meta.get("prefix_status") or "")
        if (
            m["has_usage"]
            and prefix_st.startswith("稳定")
            and isinstance(prev_hit, (int, float))
            and prev_hit >= 70.0
            and m["hit_rate"] < 25.0
            and idle_sec is not None
            and idle_sec >= 3600.0
        ):
            self._suspected_evictions += 1
            eviction_note = f"疑似服务端磁盘缓存已淘汰(空闲{_format_idle_duration(idle_sec)})"

        umo = str(getattr(event, "unified_msg_origin", "") or sid)
        ctx_limit = await self._resolve_context_limit(umo, model, resp) if m["has_usage"] else None
        ctx_msg_count = meta.get("ctx_msg_count")
        ctx_used_str = format_context_used(
            m["input_total"],
            has_usage=m["has_usage"],
            context_limit=ctx_limit,
            msg_count=ctx_msg_count,
        )

        parts = [f"[cache_opt] 会话={sess}", f"模型={model}"]
        if m["has_usage"]:
            self._total_turns += 1
            self._total_input += m["input_total"]
            self._total_cached += m["input_cached"]
            self._total_output += m["output"]

            detail = (
                f"命中 {m['input_cached']:,} / 未命中 {m['input_miss']:,} / "
                f"输入 {m['input_total']:,} / 输出 {m['output']:,}"
            )
            if m["cache_creation"] > 0:
                detail += f" / 写缓存 {m['cache_creation']:,}"
            parts.append(f"命中率={m['hit_rate']:.1f}% ({detail})")
        else:
            parts.append("命中率=N/A (Provider未返回usage)")

        parts.append(ctx_used_str)
        parts.append(f"距上轮={_format_idle_duration(idle_sec)}")

        if "tool_count" in meta:
            parts.append(f"工具={meta['tool_count']}")

        if self.show_prefix_diff and prefix_st:
            parts.append(f"前缀={prefix_st}")

        if eviction_note:
            parts.append(f"诊断={eviction_note}")

        if self.show_latency_ms and isinstance(meta.get("t0"), (int, float)):
            ms = int(round((time.perf_counter() - float(meta["t0"])) * 1000))
            parts.append(f"耗时={ms}ms")

        if self.show_cumulative_stats and self._total_turns > 0 and self._total_input > 0:
            cum_rate = self._total_cached / self._total_input * 100.0
            parts.append(f"累计={cum_rate:.1f}%({self._total_turns}轮)")

        logger.info(" | ".join(parts))

    # ---------------- 200K+ Large-Context Cache Keepalive Heartbeat ----------------

    def _is_daytime(self, now_dt: datetime.datetime | None = None) -> bool:
        dt = now_dt or datetime.datetime.now()
        hr = dt.hour
        start, end = self.heartbeat_day_start_hour, self.heartbeat_day_end_hour
        if start <= end:
            return start <= hr <= end
        return hr >= start or hr <= end

    async def _heartbeat_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(300)
                if self.enabled and self.enable_cache_heartbeat:
                    await self.check_and_run_heartbeats()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"[cache_opt] 缓存心跳巡检异常: {exc}")

    async def _resolve_provider_for_umo(self, umo: str) -> Any:
        if hasattr(self.context, "get_current_chat_provider_id") and hasattr(self.context, "get_provider_by_id"):
            try:
                pid = await self.context.get_current_chat_provider_id(umo)
                if pid:
                    prov = self.context.get_provider_by_id(pid)
                    if prov is not None:
                        return prov
            except Exception:
                pass
        if hasattr(self.context, "get_using_provider"):
            try:
                return self.context.get_using_provider(umo)
            except TypeError:
                return self.context.get_using_provider()
        return None

    async def check_and_run_heartbeats(
        self,
        *,
        now: float | None = None,
        now_dt: datetime.datetime | None = None,
    ) -> list[dict[str, Any]]:
        """扫描所有大上下文会话（>= heartbeat_min_tokens），空闲超过 heartbeat_idle_hours 且未超连续上限时执行心跳。"""
        ts_now = float(now if now is not None else time.time())
        idle_limit = self.heartbeat_idle_hours * 3600.0
        outcomes: list[dict[str, Any]] = []

        for state_key, st in list(self._session_state.items()):
            if st.get("agent_role") == "sub":
                continue
            sid = str(st.get("sid") or st.get("umo") or state_key)
            if sid in self._heartbeat_inflight:
                continue
            in_toks = int(st.get("last_input_tokens") or 0)
            last_ts = st.get("last_req_ts")
            consec = int(st.get("consecutive_heartbeats") or 0)
            if in_toks < self.heartbeat_min_tokens:
                continue
            if not isinstance(last_ts, (int, float)) or (ts_now - float(last_ts)) < idle_limit:
                continue
            if consec >= self.heartbeat_max_consecutive:
                continue
            if not st.get("contexts_snap") and not st.get("sys_text"):
                continue

            self._heartbeat_inflight.add(sid)
            try:
                res = await self._run_single_heartbeat(
                    state_key, sid, st, ts_now=ts_now, now_dt=now_dt
                )
                if res is not None:
                    outcomes.append(res)
            finally:
                self._heartbeat_inflight.discard(sid)
        return outcomes

    def _is_session_busy(self, umo: str) -> bool:
        return _is_session_lock_busy(umo)

    async def _run_single_heartbeat(
        self,
        state_key: str,
        sid: str,
        st: dict[str, Any],
        *,
        ts_now: float,
        now_dt: datetime.datetime | None = None,
    ) -> dict[str, Any] | None:
        umo = str(st.get("umo") or sid)
        # Non-blocking skip: if an active turn already holds the session lock,
        # the live turn itself is refreshing KV Cache — never queue or block it.
        if self._is_session_busy(umo):
            logger.debug(f"[cache_opt] 会话 {st.get('label', sid)} 正在活跃对话，跳过本轮缓存心跳")
            return None

        prov = await self._resolve_provider_for_umo(umo)
        if prov is None or not hasattr(prov, "text_chat"):
            return None

        seq_before = int(st.get("req_seq") or 0)
        ts_before = st.get("last_req_ts")

        unread = list(self._unread_group_msgs.get(sid) or [])
        daytime = self._is_daytime(now_dt)
        can_chime = (
            daytime
            and self.heartbeat_allow_daytime_chime
            and not bool(st.get("is_private"))
            and bool(st.get("group_id"))
            and len(unread) >= 2
        )

        # 使用完全精确的既有前缀快照（绝不改写历史），最大化 DeepSeek KV Cache 命中率
        ctx_copy = list(st.get("contexts_snap") or [])
        sys_text = str(st.get("sys_text") or "")
        func_tool = st.get("func_tool")
        model = str(st.get("model") or "") or None

        if can_chime:
            digest = "\n".join(
                f"- {m['sender']}: {m['text']}" for m in unread[-12:]
            )
            prompt = (
                "[系统空闲巡检心跳 — 勿向群友提及“心跳/缓存”]\n"
                f"你已经超过 {self.heartbeat_idle_hours:g} 小时未在本群发言，刚顺手扫了一眼期间的新消息：\n"
                f"{digest}\n"
                "如果里面有特别有意思、或你能自然接一句短话的话题，请用日常口吻发一句简短冒泡（40字以内）；"
                "如果觉得没必要插嘴，请只输出 [SILENCE]（不带任何其他文字）。"
            )
        else:
            # 深夜或无新消息：纯静默前缀保活（不扰民、不发群消息、不写历史）
            prompt = str(st.get("last_prompt") or "ping")

        try:
            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "contexts": ctx_copy,
                "system_prompt": sys_text,
                "func_tool": func_tool,
            }
            if model:
                kwargs["model"] = model
            resp = await prov.text_chat(**kwargs)
        except Exception as exc:
            logger.warning(f"[cache_opt] 缓存心跳请求失败 | 会话={st.get('label', sid)} | err={exc}")
            return None

        # CAS check: re-fetch current slot from _session_state (on_llm_req replaces the dict!)
        # If a real conversation turn started/finished while text_chat was in flight,
        # silently discard this heartbeat so we never chime late or overwrite fresh timestamps.
        cur_st = self._session_state.get(state_key)
        if (
            cur_st is not st
            or int(cur_st.get("req_seq") or 0) != seq_before
            or cur_st.get("last_req_ts") != ts_before
            or self._is_session_busy(umo)
        ):
            logger.info(
                f"[cache_opt] 心跳期间已有真实对话介入，静默丢弃本次心跳结果 | 会话={st.get('label', sid)}"
            )
            return None

        m = extract_cache_metrics(resp)
        st["last_req_ts"] = ts_now
        st["consecutive_heartbeats"] = int(st.get("consecutive_heartbeats") or 0) + 1
        consec_now = st["consecutive_heartbeats"]

        reply_txt = str(getattr(resp, "completion_text", "") or "").strip()
        upper = reply_txt.upper()
        chose_silence = (not reply_txt) or (upper in _SILENCE_TOKENS) or (
            len(upper) < 32 and any(tok in upper for tok in _SILENCE_TOKENS)
        )

        sent_chime = False
        if can_chime and not chose_silence and hasattr(self.context, "send_message"):
            try:
                await self.context.send_message(umo, MessageChain().message(reply_txt[:160]))
                sent_chime = True
                self._unread_group_msgs.pop(sid, None)
            except Exception as exc:
                logger.warning(f"[cache_opt] 白天扫群冒泡发送失败: {exc}")

        if sent_chime:
            self._heartbeat_chime_runs += 1
            mode_tag = "白天扫群冒泡"
        else:
            self._heartbeat_silent_runs += 1
            mode_tag = "白天扫群静默保活" if can_chime else "深夜/无新消息纯静默保活"

        hit_str = f"{m['hit_rate']:.1f}% ({m['input_cached']:,}/{m['input_total']:,})" if m["has_usage"] else "N/A"
        hb_limit = await self._resolve_context_limit(umo, m["model"] or str(model or ""), resp) if m["has_usage"] else None
        hb_ctx_str = format_context_used(
            m["input_total"],
            has_usage=m["has_usage"],
            context_limit=hb_limit,
            msg_count=len(ctx_copy),
        )
        logger.info(
            f"[cache_opt] 💓 缓存保活心跳完成({mode_tag}) | 会话={st.get('label', sid)} | "
            f"命中率={hit_str} | {hb_ctx_str} | 连续第 {consec_now}/{self.heartbeat_max_consecutive} 次"
            + (f" | 冒泡=\"{reply_txt[:40]}\"" if sent_chime else "")
        )
        return {
            "sid": sid,
            "mode": mode_tag,
            "sent_chime": sent_chime,
            "chime_text": reply_txt[:160] if sent_chime else "",
            "hit_rate": m["hit_rate"],
            "consecutive": consec_now,
        }

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("cache_stat")
    async def cmd_cache_stat(self, event: AstrMessageEvent):
        """查看自启动以来的 Prompt Cache 命中统计与前缀稳定性诊断"""
        if self._total_turns == 0:
            yield event.plain_result("暂无对话缓存命中记录。")
            return
        rate = (self._total_cached / self._total_input * 100.0) if self._total_input > 0 else 0.0
        stab_str = (
            f"{self._stable_prefix_turns / self._non_first_turns * 100.0:.1f}% "
            f"({self._stable_prefix_turns}/{self._non_first_turns})"
            if self._non_first_turns > 0
            else "N/A (仅首轮)"
        )
        lines = [
            "📊 Prompt Cache 命中与稳定性报告（本次运行）",
            f"• 统计轮次: {self._total_turns}",
            f"• 累计命中率: {rate:.1f}%",
            f"• 命中读取: {self._total_cached:,} tokens",
            f"• 未命中计算: {self._total_input - self._total_cached:,} tokens",
            f"• 累计输出: {self._total_output:,} tokens",
            f"• 连续轮次前缀稳定率: {stab_str}",
        ]
        if self._demoted_sys_suffix_count > 0:
            lines.append(f"• 已护航下沉动态 system 尾段: {self._demoted_sys_suffix_count} 次")
        if self._drift_reasons:
            top = "、".join(f"{k}×{v}" for k, v in self._drift_reasons.most_common(4))
            lines.append(f"• 前缀变动归因: {top}")
        if self._oversized_tool_warns:
            top_t = "、".join(f"{k}×{v}" for k, v in self._oversized_tool_warns.most_common(4))
            lines.append(f"• 大体积工具返回告警: {top_t}")
        if self._suspected_evictions > 0:
            lines.append(f"• 疑似服务端磁盘缓存淘汰次数: {self._suspected_evictions}")
        hb_sessions = [
            f"{st.get('label', s)}({int(st.get('last_input_tokens') or 0)//1000}K)"
            for s, st in self._session_state.items()
            if int(st.get("last_input_tokens") or 0) >= self.heartbeat_min_tokens
        ]
        lines.append(
            f"• 大上下文心跳守护(≥{self.heartbeat_min_tokens // 1000}K / {self.heartbeat_idle_hours:g}h): "
            f"已执行 静默{self._heartbeat_silent_runs}次 / 白天冒泡{self._heartbeat_chime_runs}次"
            + (f" | 纳管会话: {', '.join(hb_sessions[:6])}" if hb_sessions else " | 当前暂无达到门槛的会话")
        )
        yield event.plain_result("\n".join(lines))
