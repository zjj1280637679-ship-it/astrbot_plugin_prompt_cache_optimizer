from __future__ import annotations

import ast
import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PLUGIN_DIR = Path(__file__).resolve().parent
PLUGINS_PARENT = PLUGIN_DIR.parent
ASTRBOT_CORE = PLUGIN_DIR.parents[2]
for p in (str(ASTRBOT_CORE), str(PLUGINS_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from astrbot_plugin_prompt_cache_optimizer.main import (  # noqa: E402
    PromptCacheOptimizerPlugin,
    canonicalize_tool_set,
    extract_cache_metrics,
    format_context_used,
)


class _FakeEv:
    def __init__(self, gid: str = "12345"):
        self.unified_msg_origin = f"qq_napcat:GroupMessage:{gid}"
        self._ex = {}
        self._gid = gid

    def get_group_id(self):
        return self._gid

    def get_sender_id(self):
        return "999"

    def set_extra(self, k, v):
        self._ex[k] = v

    def get_extra(self, k, d=None):
        return self._ex.get(k, d)


class TestPromptCacheOptimizer(unittest.TestCase):
    def test_1_deterministic_tool_and_schema_ordering(self):
        t_z = SimpleNamespace(name="zeta", description="z", parameters={"z": 1, "a": {"d": 4, "b": 2}})
        t_a = SimpleNamespace(name="alpha", description="a", parameters={"b": 2, "a": 1})
        ft1 = SimpleNamespace(tools=[t_z, t_a])
        names1, fp1 = canonicalize_tool_set(ft1)
        self.assertEqual(names1, ["alpha", "zeta"])
        self.assertEqual([t.name for t in ft1.tools], ["alpha", "zeta"])
        self.assertEqual(list(ft1.tools[1].parameters.keys()), ["a", "z"])
        self.assertEqual(list(ft1.tools[1].parameters["a"].keys()), ["b", "d"])

        # Same tools in reverse order + different dict key order must yield identical fingerprint
        t_a2 = SimpleNamespace(name="alpha", description="a", parameters={"a": 1, "b": 2})
        t_z2 = SimpleNamespace(name="zeta", description="z", parameters={"a": {"b": 2, "d": 4}, "z": 1})
        ft2 = SimpleNamespace(tools=[t_a2, t_z2])
        names2, fp2 = canonicalize_tool_set(ft2)
        self.assertEqual(names1, names2)
        self.assertEqual(fp1, fp2)

    def test_2_deepseek_openai_anthropic_gemini_metrics(self):
        ds_resp = SimpleNamespace(
            usage=SimpleNamespace(input_cached=0, input_other=8000, output=200),
            raw_completion=SimpleNamespace(
                model="deepseek-flash",
                usage=SimpleNamespace(
                    prompt_tokens=8000,
                    completion_tokens=200,
                    model_extra={"prompt_cache_hit_tokens": 7200, "prompt_cache_miss_tokens": 800},
                ),
            ),
        )
        m = extract_cache_metrics(ds_resp)
        self.assertEqual(m["input_cached"], 7200)
        self.assertEqual(m["input_miss"], 800)
        self.assertAlmostEqual(m["hit_rate"], 90.0, places=1)

        anth = SimpleNamespace(
            usage=None,
            raw_completion=SimpleNamespace(
                model="claude-sonnet",
                usage={"input_tokens": 500, "cache_read_input_tokens": 4500, "cache_creation_input_tokens": 0, "output_tokens": 100},
            ),
        )
        self.assertAlmostEqual(extract_cache_metrics(anth)["hit_rate"], 90.0, places=1)

        gem = SimpleNamespace(
            usage=None,
            raw_completion=SimpleNamespace(
                model="gemini-2.5-flash",
                usage_metadata={"prompt_token_count": 2000, "cached_content_token_count": 1500, "candidates_token_count": 60},
            ),
        )
        self.assertAlmostEqual(extract_cache_metrics(gem)["hit_rate"], 75.0, places=1)

    def test_3_volatile_system_suffix_demotion_and_drift_attribution(self):
        async def run():
            plug = PromptCacheOptimizerPlugin(SimpleNamespace(), {})
            ev1 = _FakeEv()
            ft1 = SimpleNamespace(tools=[SimpleNamespace(name="b", description="b", parameters={}), SimpleNamespace(name="a", description="a", parameters={})])
            req1 = SimpleNamespace(system_prompt="BASE_SYS", func_tool=ft1, extra_user_content_parts=[], model="deepseek-flash")
            await plug.on_llm_req(ev1, req1)
            self.assertEqual([t.name for t in req1.func_tool.tools], ["a", "b"])
            self.assertEqual(ev1.get_extra("_cache_opt_req_meta")["prefix_status"], "首次")

            # Turn 2: another plugin appends volatile text onto system_prompt -> demoted to extra_user_content_parts!
            ev2 = _FakeEv()
            ft2 = SimpleNamespace(tools=[SimpleNamespace(name="a", description="a", parameters={}), SimpleNamespace(name="b", description="b", parameters={})])
            req2 = SimpleNamespace(system_prompt="BASE_SYS\nNow=10:55", func_tool=ft2, extra_user_content_parts=[], model="deepseek-flash")
            await plug.on_llm_req(ev2, req2)
            self.assertEqual(req2.system_prompt, "BASE_SYS")
            self.assertEqual(len(req2.extra_user_content_parts), 1)
            self.assertIn("Now=10:55", req2.extra_user_content_parts[0]["text"])
            self.assertIn("稳定", ev2.get_extra("_cache_opt_req_meta")["prefix_status"])
            self.assertEqual(plug._demoted_sys_suffix_count, 1)

            # Turn 3: a plugin dynamically drops tool 'b' -> exact culprit attributed!
            ev3 = _FakeEv()
            ft3 = SimpleNamespace(tools=[SimpleNamespace(name="a", description="a", parameters={})])
            req3 = SimpleNamespace(system_prompt="BASE_SYS", func_tool=ft3, extra_user_content_parts=[], model="deepseek-flash")
            await plug.on_llm_req(ev3, req3)
            self.assertIn("工具增删(-b)", ev3.get_extra("_cache_opt_req_meta")["prefix_status"])

            # Oversized tool return telemetry
            await plug.on_tool_respond(ev3, SimpleNamespace(name="huge_tool"), {}, "X" * 9000)
            self.assertEqual(plug._oversized_tool_warns["huge_tool"], 1)

        asyncio.run(run())

    def test_4_astrbot_log_audit(self):
        tree = ast.parse((PLUGIN_DIR / "main.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "print")
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertNotIn(a.name, ("logging", "loguru"))

    def test_5_idle_gap_and_suspected_eviction_attribution(self):
        async def run():
            plug = PromptCacheOptimizerPlugin(SimpleNamespace(), {"enabled": True})
            ft = SimpleNamespace(tools=[SimpleNamespace(name="a", description="a", parameters={})])

            # Turn 1: high cache hit (99%) at 220K tokens
            ev1 = _FakeEv("900000001")
            req1 = SimpleNamespace(system_prompt="SYS", func_tool=ft, contexts=[{"role": "user", "content": "hi"}], prompt="hi", extra_user_content_parts=[], model="deepseek-flash")
            await plug.on_llm_req(ev1, req1)
            resp1 = SimpleNamespace(raw_completion=SimpleNamespace(model="deepseek-flash", usage={"prompt_cache_hit_tokens": 218000, "prompt_cache_miss_tokens": 2000, "completion_tokens": 50}))
            await plug.on_llm_resp(ev1, resp1)
            self.assertEqual(plug._suspected_evictions, 0)

            # Simulate 9 hours later with identical stable prefix, but cache dropped to 5% -> suspected server LRU eviction!
            plug._session_state["qq_napcat:GroupMessage:900000001||deepseek-flash||main"]["last_req_ts"] -= 9 * 3600
            ev2 = _FakeEv("900000001")
            req2 = SimpleNamespace(system_prompt="SYS", func_tool=ft, contexts=[{"role": "user", "content": "hi"}], prompt="morning", extra_user_content_parts=[], model="deepseek-flash")
            await plug.on_llm_req(ev2, req2)
            resp2 = SimpleNamespace(raw_completion=SimpleNamespace(model="deepseek-flash", usage={"prompt_cache_hit_tokens": 10000, "prompt_cache_miss_tokens": 210000, "completion_tokens": 30}))
            await plug.on_llm_resp(ev2, resp2)
            self.assertEqual(plug._suspected_evictions, 1)

        asyncio.run(run())

    def test_6_heartbeat_daytime_chime_night_silent_and_cap(self):
        import datetime

        class FakeProv:
            def __init__(self, reply="刚睡醒扫了一眼，你们聊得挺热闹啊"):
                self.reply = reply
                self.calls = []

            async def text_chat(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    completion_text=self.reply,
                    raw_completion=SimpleNamespace(
                        model="deepseek-flash",
                        usage={"prompt_cache_hit_tokens": 219000, "prompt_cache_miss_tokens": 1000, "completion_tokens": 15},
                    ),
                )

        async def run():
            prov = FakeProv()
            sent_msgs = []

            class FakeCtx:
                async def get_current_chat_provider_id(self, umo): return "deepseek_main"
                def get_provider_by_id(self, pid): return prov
                async def send_message(self, umo, chain): sent_msgs.append((umo, chain))

            plug = PromptCacheOptimizerPlugin(
                FakeCtx(),
                {
                    "enabled": True,
                    "enable_cache_heartbeat": True,
                    "heartbeat_min_tokens": 200_000,
                    "heartbeat_idle_hours": 5.5,
                    "heartbeat_max_consecutive": 2,
                    "heartbeat_allow_daytime_chime": True,
                    "heartbeat_day_start_hour": 8,
                    "heartbeat_day_end_hour": 23,
                },
            )
            sid = "qq_napcat:GroupMessage:900000001"
            ft = SimpleNamespace(tools=[SimpleNamespace(name="a", description="a", parameters={})])
            ev = _FakeEv("900000001")
            req = SimpleNamespace(system_prompt="SYS", func_tool=ft, contexts=[{"role": "user", "content": "x"}], prompt="x", extra_user_content_parts=[], model="deepseek-flash")
            await plug.on_llm_req(ev, req)
            await plug.on_llm_resp(ev, SimpleNamespace(raw_completion=SimpleNamespace(model="deepseek-flash", usage={"prompt_cache_hit_tokens": 215000, "prompt_cache_miss_tokens": 5000, "completion_tokens": 20})))

            t0 = plug._session_state[f"{sid}||deepseek-flash||main"]["last_req_ts"]
            # Feed 2 unread group messages
            plug._unread_group_msgs[sid].append({"ts": t0 + 100, "sender": "A", "user_id": "1", "text": "这个太离谱了"})
            plug._unread_group_msgs[sid].append({"ts": t0 + 200, "sender": "B", "user_id": "2", "text": "确实笑死我了"})

            # 1. Nighttime (03:00) after 6h -> PURE SILENT keepalive (0 group messages sent!)
            out_night = await plug.check_and_run_heartbeats(
                now=t0 + 6 * 3600,
                now_dt=datetime.datetime(2026, 12, 14, 3, 0, 0),
            )
            self.assertEqual(len(out_night), 1)
            self.assertFalse(out_night[0]["sent_chime"])
            self.assertEqual(len(sent_msgs), 0)
            self.assertEqual(plug._heartbeat_silent_runs, 1)

            # 2. Daytime (10:00) after another 6h -> scans unread & chimes in!
            out_day = await plug.check_and_run_heartbeats(
                now=t0 + 12 * 3600,
                now_dt=datetime.datetime(2026, 12, 14, 10, 0, 0),
            )
            self.assertEqual(len(out_day), 1)
            self.assertTrue(out_day[0]["sent_chime"])
            self.assertEqual(len(sent_msgs), 1)
            self.assertEqual(plug._heartbeat_chime_runs, 1)

            # 3. Dead-group circuit breaker: after 2 consecutive heartbeats without human reply, 3rd is STOPPED!
            out_cap = await plug.check_and_run_heartbeats(
                now=t0 + 18 * 3600,
                now_dt=datetime.datetime(2026, 12, 14, 16, 0, 0),
            )
            self.assertEqual(len(out_cap), 0)

        asyncio.run(run())

    def test_7_main_vs_subagent_baseline_isolation(self):
        async def run():
            plug = PromptCacheOptimizerPlugin(SimpleNamespace(), {"enabled": True})
            main_tools = SimpleNamespace(
                tools=[
                    SimpleNamespace(name=n, description=n, parameters={})
                    for n in ("spawn_agent", "agent_guild", "qq_admin_actions", "qq_social_react", "qq_forward")
                ]
            )
            sub_tools = SimpleNamespace(
                tools=[SimpleNamespace(name="web_search_deepseek", description="s", parameters={})]
            )
            ev1 = _FakeEv("900000001")
            req1 = SimpleNamespace(system_prompt="MAIN_PERSONA_" + "X" * 100, func_tool=main_tools, extra_user_content_parts=[], model="deepseek-chat")
            await plug.on_llm_req(ev1, req1)

            # Delegated subagent runs on the exact same session with different system prompt & 1 tool
            ev_sub = _FakeEv("900000001")
            req_sub = SimpleNamespace(system_prompt="SUBAGENT_FACT_CHECKER_PROMPT", func_tool=sub_tools, extra_user_content_parts=[], model="deepseek-chat")
            await plug.on_llm_req(ev_sub, req_sub)
            self.assertEqual(ev_sub.get_extra("_cache_opt_req_meta")["agent_role"], "sub")

            # Main agent next turn must STILL see 稳定 (zero false drift caused by subagent!)
            ev2 = _FakeEv("900000001")
            req2 = SimpleNamespace(system_prompt="MAIN_PERSONA_" + "X" * 100, func_tool=main_tools, extra_user_content_parts=[], model="deepseek-chat")
            await plug.on_llm_req(ev2, req2)
            self.assertEqual(ev2.get_extra("_cache_opt_req_meta")["agent_role"], "main")
            self.assertEqual(ev2.get_extra("_cache_opt_req_meta")["prefix_status"], "稳定")

        asyncio.run(run())

    def test_8_context_used_log_deepseek_gemini_limit_and_missing_usage(self):
        from unittest.mock import patch

        # 1. Pure formatting helper checks
        self.assertEqual(
            format_context_used(112340, context_limit=128000),
            "上下文已用=112,340/128,000(87.8%)",
        )
        self.assertEqual(
            format_context_used(112340, context_limit=128000, msg_count=12),
            "上下文已用=112,340/128,000(87.8%, 12条)",
        )
        self.assertEqual(
            format_context_used(112340, context_limit=None),
            "上下文已用=112,340 tok",
        )
        self.assertEqual(
            format_context_used(0, has_usage=False, msg_count=3),
            "上下文已用=N/A (3条)",
        )
        self.assertEqual(format_context_used(0, has_usage=False), "上下文已用=N/A")

        async def run():
            logged: list[str] = []

            class FakeCtxWithLimit:
                async def get_current_chat_provider_id(self, umo):
                    return "deepseek/deepseek-flash"

                def get_provider_by_id(self, pid):
                    return SimpleNamespace(
                        provider_config={"model": "deepseek-flash", "max_context_tokens": 128000},
                        get_model=lambda: "deepseek-flash",
                    )

            plug = PromptCacheOptimizerPlugin(FakeCtxWithLimit(), {"enabled": True})
            ft = SimpleNamespace(tools=[SimpleNamespace(name="a", description="a", parameters={})])

            with patch("astrbot_plugin_prompt_cache_optimizer.main.logger") as mock_logger:
                mock_logger.info.side_effect = lambda msg, *a, **kw: logged.append(str(msg))

                # Case A: DeepSeek OpenAI prompt_tokens + prompt_tokens_details.cached_tokens WITH real limit
                ev_ds = _FakeEv("55555")
                req_ds = SimpleNamespace(
                    system_prompt="SYS",
                    func_tool=ft,
                    contexts=[{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
                    extra_user_content_parts=[],
                    model="deepseek-flash",
                )
                await plug.on_llm_req(ev_ds, req_ds)
                resp_ds = SimpleNamespace(
                    usage=None,
                    raw_completion=SimpleNamespace(
                        model="deepseek-flash",
                        usage={
                            "prompt_tokens": 112340,
                            "completion_tokens": 120,
                            "prompt_tokens_details": {"cached_tokens": 100000},
                        },
                    ),
                )
                await plug.on_llm_resp(ev_ds, resp_ds)
                self.assertIn("上下文已用=112,340/128,000(87.8%, 2条)", logged[-1])
                self.assertIn("命中率=89.0%", logged[-1])

                # Case B: Gemini usage_metadata on a DIFFERENT model -> must NOT borrow DeepSeek's 128000 limit!
                ev_gem = _FakeEv("55555")
                req_gem = SimpleNamespace(
                    system_prompt="SUB_SYS",
                    func_tool=ft,
                    contexts=[{"role": "user", "content": "check"}],
                    extra_user_content_parts=[],
                    model="gemini-3-flash-preview",
                )
                await plug.on_llm_req(ev_gem, req_gem)
                resp_gem = SimpleNamespace(
                    usage=None,
                    raw_completion=SimpleNamespace(
                        model="gemini-3-flash-preview",
                        usage_metadata={
                            "prompt_token_count": 2000,
                            "cached_content_token_count": 1500,
                            "candidates_token_count": 80,
                        },
                    ),
                )
                await plug.on_llm_resp(ev_gem, resp_gem)
                self.assertIn("上下文已用=2,000 tok (1条)", logged[-1])
                self.assertNotIn("/128,000", logged[-1])
                self.assertIn("命中率=75.0%", logged[-1])

                # Case C: Missing usage -> safe degradation, no exception
                ev_none = _FakeEv("55555")
                req_none = SimpleNamespace(
                    system_prompt="SYS",
                    func_tool=ft,
                    contexts=[{"role": "user", "content": "hi"}],
                    extra_user_content_parts=[],
                    model="deepseek-flash",
                )
                await plug.on_llm_req(ev_none, req_none)
                resp_none = SimpleNamespace(usage=None, raw_completion=None)
                await plug.on_llm_resp(ev_none, resp_none)
                self.assertIn("命中率=N/A", logged[-1])
                self.assertIn("上下文已用=N/A (1条)", logged[-1])

        asyncio.run(run())

    def test_9_heartbeat_busy_skip_cas_discard_and_snapshot_lru_cap(self):
        import datetime
        from astrbot.core.utils.session_lock import session_lock_manager
        from astrbot_plugin_prompt_cache_optimizer.main import MAX_CONTEXT_SNAP_SESSIONS

        async def run():
            sent_msgs = []
            calls = []
            concurrent_hook = {"fn": None}

            class FakeProv:
                async def text_chat(self, **kwargs):
                    calls.append(kwargs)
                    if concurrent_hook["fn"] is not None:
                        await concurrent_hook["fn"]()
                    return SimpleNamespace(
                        completion_text="白天冒泡插一句",
                        raw_completion=SimpleNamespace(
                            model="deepseek-flash",
                            usage={"prompt_cache_hit_tokens": 219000, "prompt_cache_miss_tokens": 1000, "completion_tokens": 10},
                        ),
                    )

            class FakeCtx:
                async def get_current_chat_provider_id(self, umo): return "deepseek_main"
                def get_provider_by_id(self, pid): return FakeProv()
                async def send_message(self, umo, chain): sent_msgs.append((umo, chain))

            plug = PromptCacheOptimizerPlugin(
                FakeCtx(),
                {
                    "enabled": True,
                    "enable_cache_heartbeat": True,
                    "heartbeat_min_tokens": 200_000,
                    "heartbeat_idle_hours": 5.5,
                    "heartbeat_max_consecutive": 2,
                    "heartbeat_allow_daytime_chime": True,
                },
            )
            sid = "qq_napcat:GroupMessage:888001"
            ft = SimpleNamespace(tools=[SimpleNamespace(name="a", description="a", parameters={})])
            ev = _FakeEv("888001")
            req = SimpleNamespace(
                system_prompt="SYS",
                func_tool=ft,
                contexts=[{"role": "user", "content": "x"}],
                prompt="x",
                extra_user_content_parts=[],
                model="deepseek-flash",
            )
            await plug.on_llm_req(ev, req)
            await plug.on_llm_resp(
                ev,
                SimpleNamespace(
                    raw_completion=SimpleNamespace(
                        model="deepseek-flash",
                        usage={"prompt_cache_hit_tokens": 215000, "prompt_cache_miss_tokens": 5000, "completion_tokens": 20},
                    )
                ),
            )
            st = plug._session_state[f"{sid}||deepseek-flash||main"]
            t0 = st["last_req_ts"]
            plug._unread_group_msgs[sid].append({"ts": t0 + 10, "sender": "A", "user_id": "1", "text": "hello"})
            plug._unread_group_msgs[sid].append({"ts": t0 + 20, "sender": "B", "user_id": "2", "text": "world"})

            # 1. Busy session_lock_manager -> non-blocking SKIP (0 provider calls)
            async with session_lock_manager.acquire_lock(sid):
                out_busy = await plug.check_and_run_heartbeats(
                    now=t0 + 6 * 3600,
                    now_dt=datetime.datetime(2026, 12, 14, 10, 0, 0),
                )
                self.assertEqual(out_busy, [])
                self.assertEqual(len(calls), 0)

            # 2. Real conversation turn arrives WHILE text_chat is in flight (replaces dict via on_llm_req/on_llm_resp)
            # -> CAS must detect replaced dict, discard chime, and preserve fresh state
            state_key = f"{sid}||deepseek-flash||main"
            real_turn_ts = {"val": 0.0}

            async def _simulate_real_turn():
                ev_real = _FakeEv("888001")
                req_real = SimpleNamespace(
                    system_prompt="SYS",
                    func_tool=ft,
                    contexts=[{"role": "user", "content": "real new msg"}],
                    prompt="real new msg",
                    extra_user_content_parts=[],
                    model="deepseek-flash",
                )
                await plug.on_llm_req(ev_real, req_real)
                await plug.on_llm_resp(
                    ev_real,
                    SimpleNamespace(
                        raw_completion=SimpleNamespace(
                            model="deepseek-flash",
                            usage={"prompt_cache_hit_tokens": 216000, "prompt_cache_miss_tokens": 4000, "completion_tokens": 15},
                        )
                    ),
                )
                real_turn_ts["val"] = plug._session_state[state_key]["last_req_ts"]

            concurrent_hook["fn"] = _simulate_real_turn
            out_cas = await plug.check_and_run_heartbeats(
                now=t0 + 6 * 3600,
                now_dt=datetime.datetime(2026, 12, 14, 10, 0, 0),
            )
            self.assertEqual(out_cas, [])
            self.assertEqual(len(sent_msgs), 0)
            cur_st = plug._session_state[state_key]
            self.assertIsNot(cur_st, st)
            self.assertEqual(cur_st["last_req_ts"], real_turn_ts["val"])
            self.assertEqual(cur_st["consecutive_heartbeats"], 0)

            # 3. Subagent does NOT retain contexts_snap
            ev_sub = _FakeEv("888001")
            ev_sub.set_extra("_is_subagent", True)
            req_sub = SimpleNamespace(
                system_prompt="SUB_SYS",
                func_tool=ft,
                contexts=[{"role": "user", "content": "big"}],
                prompt="big",
                extra_user_content_parts=[],
                model="deepseek-flash",
            )
            await plug.on_llm_req(ev_sub, req_sub)
            self.assertEqual(plug._session_state[f"{sid}||deepseek-flash||sub"]["contexts_snap"], [])

            # 4. Snapshot LRU cap: 40 main sessions -> at most MAX_CONTEXT_SNAP_SESSIONS retain contexts_snap
            for i in range(40):
                e = _FakeEv(str(900000 + i))
                r = SimpleNamespace(
                    system_prompt="SYS",
                    func_tool=ft,
                    contexts=[{"role": "user", "content": f"m{i}"}],
                    prompt=f"m{i}",
                    extra_user_content_parts=[],
                    model="deepseek-flash",
                )
                await plug.on_llm_req(e, r)
            retained = sum(1 for v in plug._session_state.values() if v.get("contexts_snap"))
            self.assertLessEqual(retained, MAX_CONTEXT_SNAP_SESSIONS)
            self.assertGreaterEqual(len(plug._session_state), 40)

        asyncio.run(run())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPromptCacheOptimizer)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
