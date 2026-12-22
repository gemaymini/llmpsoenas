"""Social retrieval and novelty checks independent of network or benchmark files."""

from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from unittest.mock import patch

from llm_pso_nas.benchmark import MockNASBench201Evaluator
from llm_pso_nas.config import ExperimentConfig, LLMConfig, PSOConfig, SOCIAL_MAX_PER_GROUP
from llm_pso_nas.llm.client import LLMResponse, MockLLMClient, OpenAILLMClient
from llm_pso_nas.llm.social import SocialKnowledgeBase
from llm_pso_nas.llm.tool_calling import ToolSession
from llm_pso_nas.optimizer import LLMPSONASOptimizer
from llm_pso_nas.particle import ArchSnapshot, Particle
from llm_pso_nas.proxies import build_proxy_evaluator
from llm_pso_nas.search_space import NAS_BENCH_201_OPS, ops_to_arch_str


def cell(digits: str) -> str:
    return ops_to_arch_str([NAS_BENCH_201_OPS[int(d)] for d in digits])


def reply(by_pid: dict[int, str], strategy="inertia") -> LLMResponse:
    return LLMResponse(json.dumps({"particles": [
        {"particle_id": pid, "strategy": strategy, "direction": "Favor output skips.", "new_encoding": arch}
        for pid, arch in by_pid.items()
    ]}))


class TestSocialRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        # Validation order is exactly reversed by proxy. The final cell is proxy-only.
        self.archs = [cell(c) for c in (
            "333333", "133333", "113333", "111333", "111133", "111113", "111111",
        )]
        self.val = dict(zip(self.archs, (95, 94, 93, 80, 79, 78)))
        self.proxy = {a: float(i) for i, a in enumerate(self.archs)}
        self.best = ArchSnapshot(self.archs[0], 0, 95)
        self.batch = [
            Particle(7, ArchSnapshot(self.archs[-1], 6, None), self.best),
            Particle(9, self.best, self.best),
        ]
        bench = MockNASBench201Evaluator()
        bench.queried_val_archive = self.val.copy()
        self.opt = LLMPSONASOptimizer(
            ExperimentConfig(pso=PSOConfig(social_max_per_group=2)),
            build_proxy_evaluator("param_count"), bench, MockLLMClient(),
        )
        self.opt.gbest = self.best
        self.opt.evaluated_proxy_archive = self.proxy.copy()

    def knowledge(self) -> SocialKnowledgeBase:
        return SocialKnowledgeBase(self.val, self.proxy, self.batch, self.best, 2)

    def test_read_only_tools_rank_by_validation_and_follow_particle_choices(self) -> None:
        kb = self.knowledge()
        self.assertNotIn("groups", vars(kb))
        self.assertNotIn(self.archs[2], json.dumps(kb.functions))

        def query(pid, high, low, order):
            return kb.execute("query_social", json.dumps({
                "particle_id": pid, "high_count": high, "low_count": low, "order": order,
            }))

        one = query(7, 1, 0, "nearest")
        self.assertEqual(one["high"][0]["encoding"], self.archs[2])
        self.assertEqual(one["high"][0]["val_pct"], 93)
        self.assertEqual(one["high"][0]["proxy_score"], 2)
        self.assertEqual(len(one["high"][0]["edits_from_current"]), 4)
        self.assertEqual(one["low"], [])
        more = query(7, 2, 2, "performance")
        self.assertEqual([r["val_pct"] for r in more["high"]], [95])
        self.assertEqual([r["val_pct"] for r in more["low"]], [78, 79])
        self.assertEqual(query(7, 1, 0, "nearest")["high"], [])
        separate = query(9, 2, 1, "farthest")
        self.assertEqual([r["val_pct"] for r in separate["high"]], [93, 94])
        self.assertEqual(separate["low"][0]["val_pct"], 78)
        for bad in (query(7, 3, 0, "nearest"), query(7, True, 0, "performance"),
                    query(19, 1, 1, "nearest"), query(9, 1, 1, "custom"),
                    kb.execute("read_file", "{}"), kb.execute("query_social", "bad JSON")):
            self.assertIn("error", bad)
        self.assertEqual(self.opt.benchmark.total_val_query_calls, 0)
        self.assertEqual(self.opt.proxy.num_evaluations, 0)

    def test_ties_and_full_archive_membership(self) -> None:
        self.val.update(dict(zip(self.archs, (95, 94, 88, 88, 88, 78))))
        kb = self.knowledge()
        self.assertGreater(min(self.val[a] for a in kb.groups["high"]),
                           max(self.val[a] for a in kb.groups["low"]))
        self.val = dict.fromkeys(self.val, 90)
        self.assertEqual(self.knowledge().groups, {"high": [], "low": []})
        self.val = {ops_to_arch_str(ops): 90 for ops in itertools.islice(
            itertools.product(NAS_BENCH_201_OPS, repeat=6), 400
        )}
        hit = list(self.val)[-1]
        self.proxy[self.archs[4]] = -1000
        kb = self.knowledge()
        result = kb.execute("check_encodings", json.dumps({
            "particle_id": 9, "encodings": [" " + hit, self.archs[4], self.archs[-1], cell("222222")],
        }))
        self.assertEqual([c["reason"] for c in result["checks"]],
                         ["already_queried", None, None, None])
        self.assertNotIn("groups", vars(kb))

    def test_chat_payloads_parallel_reads_then_check_then_targeted_repair(self) -> None:
        # Capture requests from the production client without network access.
        client = OpenAILLMClient(LLMConfig(api_key="test", model="deepseek-flash", thinking=True))
        client._sdk_client = None
        self.opt.llm = client
        # Make gbest distinct from the particle positions and personal bests.
        anchor = ArchSnapshot(self.archs[1], 1, 94)
        self.batch[0].pbest = anchor
        self.batch[1].current = self.batch[1].pbest = anchor
        hit, peer, revised = self.archs[3], cell("222222"), cell("223322")

        def call(cid, name, **args):
            return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

        def response(content=None, calls=None):
            return {"choices": [{"message": {"content": content, "tool_calls": calls,
                                              "reasoning_content": "opaque-provider-state"}}]}

        responses = [
            response(calls=[
                call("a", "query_social", particle_id=7, high_count=1, low_count=2, order="nearest"),
                call("b", "query_social", particle_id=9, high_count=2, low_count=1, order="performance"),
            ]),
            response(calls=[call("c", "check_encodings", particle_id=7, encodings=[hit, revised])]),
            response(reply({7: hit, 9: peer}, "social").content),
            response(reply({7: revised, 9: cell("444444")}, "social").content),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            client, "_post_urllib_json", side_effect=responses
        ) as post:
            self.opt.cfg.pso.output_dir = tmp
            proposals = self.opt._request_batch_proposals(self.batch, 1, 0)
        first, second, third, fourth = [c.args[1] for c in post.call_args_list]
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual({t["function"]["name"] for t in first["tools"]},
                         {"query_social", "check_encodings", "get_gbest"})
        self.assertEqual(len(first["messages"]), 1)
        for arch in [self.best.arch_str, *self.archs[2:-1]]:
            self.assertNotIn(arch, json.dumps(first))
        self.assertNotIn("Forbidden codes:", first["messages"][0]["content"])
        self.assertIn("gbest validation accuracy =", first["messages"][0]["content"])
        msgs = second["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "tool"])
        self.assertEqual(msgs[1]["reasoning_content"], "opaque-provider-state")
        self.assertEqual(msgs[1]["tool_calls"], responses[0]["choices"][0]["message"]["tool_calls"])
        self.assertEqual([m["tool_call_id"] for m in msgs[2:]], ["a", "b"])
        self.assertEqual(json.loads(msgs[2]["content"])["high"][0]["encoding"], self.archs[2])
        self.assertEqual(len(json.loads(msgs[3]["content"])["low"]), 1)
        check = third["messages"][-1]
        self.assertEqual(check["tool_call_id"], "c")
        self.assertEqual([r["already_queried"] for r in json.loads(check["content"])["checks"]], [True, False])
        self.assertNotIn(hit, fourth["messages"][-1]["content"])
        self.assertIn(hit, fourth["messages"][-2]["content"])
        self.assertEqual(proposals[7].new_arch, revised)
        self.assertEqual(proposals[9].new_arch, peer)
        proposal, repair = self.opt.llm_traces
        self.assertEqual(len(proposal["tool_rounds"]), 2)
        self.assertEqual(repair["particle_ids"], [7])
        self.assertFalse(repair["tool_rounds"])
        self.assertEqual(self.opt.benchmark.total_val_query_calls, 0)
        self.assertEqual(self.opt.proxy.num_evaluations, 0)

    def test_responses_replays_output_and_limits_rounds(self) -> None:
        client = OpenAILLMClient(LLMConfig(api_key="test", model="test", api_mode="responses"))
        client._sdk_client = None
        state = [{"type": "reasoning", "id": "r", "summary": []},
                 {"type": "function_call", "call_id": "f", "name": "query_social", "arguments": "bad"}]
        outputs = [{"output": state}, {"output": [{"type": "message", "content": [
            {"type": "output_text", "text": "final"}
        ]}]}]
        with patch.object(client, "_post_urllib_json", side_effect=outputs) as post:
            final = client.generate("propose", tools=ToolSession(self.knowledge(), max_rounds=1))
        first, second = [c.args[1] for c in post.call_args_list]
        self.assertEqual(first["tools"][0]["name"], "query_social")
        self.assertEqual(second["tool_choice"], "none")
        self.assertEqual(second["input"][1:3], state)
        result = second["input"][-1]
        self.assertEqual(result["type"], "function_call_output")
        self.assertEqual(result["call_id"], "f")
        out_json = json.loads(result["output"])
        self.assertIn("error", out_json)
        self.assertEqual(
            out_json["notice"],
            "Tool round limit reached. Output the final JSON immediately using your verified candidates.",
        )
        self.assertEqual(final.content, "final")

    def test_deepseek_tool_limit_omits_tools_field_scrubs_dsml_and_grants_repair_rounds(self) -> None:
        from llm_pso_nas.llm.tool_calling import TOOL_LIMIT_NOTICE, contains_dsml

        client = OpenAILLMClient(LLMConfig(api_key="test", model="deepseek-flash", thinking=False))
        client._sdk_client = None
        kb = self.knowledge()
        tools = ToolSession(kb)
        self.assertEqual(tools.max_rounds, 8)

        # Restrict to 1 round to verify graceful finalization at self.rounds == self.max_rounds
        tools_1 = ToolSession(kb, max_rounds=1)
        fn_call = {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "query_social",
                "arguments": json.dumps({"particle_id": 7, "high_count": 1, "low_count": 1, "order": "nearest"}),
            },
        }
        dsml_dirty = (
            'Let me run one more check.\n<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="check_encodings">'
            '<｜｜DSML｜｜ parameter name="encodings" string="false">["|none~0|+|none~0|none~1|+|skip_connect~0|none~1|none~2|"]</｜｜DSML｜｜ parameter>'
            "</｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>"
        )
        api_responses = [
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [fn_call]}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": dsml_dirty}}]},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [fn_call]}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"particles": []}'}}]},
        ]
        with patch.object(client, "_post_urllib_json", side_effect=api_responses) as post:
            resp1 = client.generate("propose batch", tools=tools_1)
            # First call had tools + auto; second call hit max_rounds=1 so DeepSeek request MUST NOT carry `tools`!
            req1, req2 = [c.args[1] for c in post.call_args_list]
            self.assertIn("tools", req1)
            self.assertNotIn("tools", req2)
            self.assertNotIn("tool_choice", req2)
            last_tool_msg = json.loads(req2["messages"][-1]["content"])
            self.assertEqual(last_tool_msg["notice"], TOOL_LIMIT_NOTICE)
            self.assertTrue(contains_dsml(resp1.content))

            # Scrubbing and granting independent extra rounds removes all DSML from history and re-enables tools
            tools_1.scrub_last_assistant()
            tools_1.grant_extra_rounds(3)
            self.assertFalse(any(contains_dsml(m.get("content")) for m in tools_1.messages))
            resp2 = client.generate("retry failed particle", tools=tools_1)
            req3 = post.call_args_list[2].args[1]
            self.assertIn("tools", req3)
            self.assertEqual(req3["tool_choice"], "auto")
            self.assertFalse(any(contains_dsml(m.get("content")) for m in req3["messages"]))
            self.assertEqual(resp2.content, '{"particles": []}')

    def test_sdk_transmits_native_tool_messages(self) -> None:
        try:
            import openai
            try:
                import httpx2 as httpx
            except ImportError:
                import httpx
        except ImportError:
            self.skipTest("SDK not installed")
        for model, mode in (
            ("test-model", "chat_completions"), ("test-model", "responses"),
            ("deepseek-flash", "chat_completions"),
        ):
            with self.subTest(mode=mode, model=model):
                client = OpenAILLMClient(LLMConfig(
                    model=model, api_mode=mode, api_key="test", reasoning_effort="low",
                ))
                if mode == "responses" and not hasattr(client._sdk_client, "responses"):
                    continue
                captured = []
                fn = {"name": "query_social", "arguments": json.dumps(
                    {"particle_id": 7, "high_count": 1, "low_count": 1, "order": "performance"}
                )}

                def handle(request):
                    captured.append(json.loads(request.content))
                    first = len(captured) == 1
                    if mode == "responses":
                        item = ({"type": "function_call", "call_id": "x", **fn} if first else
                                {"type": "message", "role": "assistant", "content": [
                                    {"type": "output_text", "text": "done", "annotations": []}]})
                        payload = {"id": "test", "object": "response", "output": [item]}
                    else:
                        msg = {"role": "assistant", "content": None if first else "done"}
                        if first:
                            if model == "deepseek-flash":
                                msg["reasoning_content"] = "opaque-state"
                            msg["tool_calls"] = [{"id": "x", "type": "function", "function": fn}]
                        payload = {"choices": [{"index": 0, "message": msg}]}
                    return httpx.Response(200, json=payload)

                with httpx.Client(transport=httpx.MockTransport(handle)) as http_client:
                    client._sdk_client = openai.OpenAI(
                        api_key="test", http_client=http_client, base_url="https://offline.invalid/v1",
                    )
                    final = client.generate("draft", tools=ToolSession(self.knowledge()))
                self.assertEqual(final.content, "done")
                self.assertEqual(len(captured), 2)
                if model == "deepseek-flash":
                    self.assertEqual(captured[1]["messages"][1]["reasoning_content"], "opaque-state")
                self.assertNotIn(self.archs[5], json.dumps(captured[0]))
                returned = captured[1]["input" if mode == "responses" else "messages"][-1]
                self.assertIn(self.archs[5], json.dumps(returned))
                self.assertEqual(returned.get("call_id", returned.get("tool_call_id")), "x")

    def test_model_can_submit_without_any_read(self) -> None:
        client = OpenAILLMClient(LLMConfig(api_key="test", model="test"))
        client._sdk_client = None
        kb = self.knowledge()
        tools = ToolSession(kb)
        with patch.object(client, "_post_urllib_json", return_value={
            "choices": [{"message": {"content": "ok"}}],
        }) as post:
            client.generate("draft", tools=tools)
        post.assert_called_once()
        self.assertFalse(tools.events)
        self.assertNotIn("groups", vars(kb))

    def test_repaired_edits_pass_through_quota_top_k_query(self) -> None:
        init = [cell("111111"), cell("222222"), cell("333333")]
        below, above, peer = cell("123123"), cell("231231"), cell("321321")
        scores = dict(zip(init + [below, above, peer], (100, 180, 140, 20, 200, 30)))
        values = dict(zip(init + [above], (95, 81, 87, 90)))
        # With max_true_queries=4 (1 remaining after 3 init) and queries_per_iter=1,
        # Top-1 quota selects `above` (highest proxy rank + equal diversity), leaving `below` and `peer` in proxy_only_archive.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(pso=PSOConfig(
                num_particles=3, llm_batch_size=3, max_iters=1, max_true_queries=4,
                queries_per_iter=1, query_diversity_weight=0.0,
                output_dir=tmp,
            ))
            bench = MockNASBench201Evaluator()
            proxy = build_proxy_evaluator("param_count")
            opt = LLMPSONASOptimizer(cfg, proxy, bench, MockLLMClient())
            with (
                patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=init),
                patch.object(proxy, "_compute_score", side_effect=scores.__getitem__),
                patch.object(bench, "_query_validation_impl", side_effect=values.__getitem__),
                patch.object(opt.llm, "generate", side_effect=[
                    reply({0: init[2], 1: init[0], 2: peer}),
                    reply({0: below, 1: above}),
                ]),
            ):
                result = opt.run()
        self.assertEqual(bench.total_val_query_calls, 4)
        self.assertEqual(bench.queried_val_archive, values)
        self.assertEqual(opt.proxy_only_archive, {below: 20, peer: 30})
        self.assertEqual([p.current.arch_str for p in result.final_particles], [below, above, peer])
        self.assertEqual(result.final_particles[1].pbest.arch_str, above)
        self.assertEqual(result.gbest_snapshot, ArchSnapshot(init[0], 100, 95))
        self.assertEqual(result.history[0].num_dedup_mutations_this_iter, 0)
        self.assertEqual(result.history[0].num_true_queries_this_iter, 1)

    def test_disabling_selection_and_legacy_config(self) -> None:
        self.assertEqual(PSOConfig.from_dict({}).social_max_per_group, 4)
        for invalid in (-1, SOCIAL_MAX_PER_GROUP + 1):
            with self.assertRaises(ValueError):
                PSOConfig(social_max_per_group=invalid)
        self.opt.cfg.pso.social_max_per_group = 0
        self.opt.save_llm_traces = False
        with patch.object(self.opt.llm, "generate", return_value=reply({7: self.archs[0]})) as llm:
            self.opt._request_batch_proposals(self.batch[:1], 1, 0)
        llm.assert_called_once()
        prompt = llm.call_args.kwargs["user_prompt"]
        self.assertNotIn("Forbidden codes:", prompt)
        self.assertIn("gbest validation accuracy =", prompt)
        self.assertNotIn("query_social", prompt)
        self.assertIsNone(llm.call_args.kwargs["tools"])


if __name__ == "__main__":
    unittest.main()
