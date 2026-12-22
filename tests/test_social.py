"""Social retrieval, round-limit DSML prevention, and retry quota tests."""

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
from llm_pso_nas.llm.tool_calling import (
    PROPOSE_MAX_TOOL_ROUNDS,
    RETRY_EXTRA_TOOL_ROUNDS,
    ROUND_LIMIT_NOTICE,
    ToolSession,
)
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
        return SocialKnowledgeBase(self.val, self.proxy, self.batch, self.best, 2,
                                   self.opt._passes_proxy_gate_threshold)

    def test_read_only_tools_rank_by_validation_and_follow_particle_choices(self) -> None:
        kb = self.knowledge()
        self.assertEqual(ToolSession(kb).max_rounds, 8)
        self.assertEqual(PROPOSE_MAX_TOOL_ROUNDS, 8)
        self.assertEqual(RETRY_EXTRA_TOOL_ROUNDS, 3)
        self.assertNotIn("groups", vars(kb))
        self.assertNotIn(self.archs[2], json.dumps(kb.functions))
        check_desc = next(f["description"] for f in kb.functions if f["name"] == "check_encodings")
        self.assertIn("2-4", check_desc)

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
                         ["already_queried", "below_proxy_gate", None, None])
        self.assertNotIn("groups", vars(kb))

    def test_chat_payloads_reads_then_batch_check_then_targeted_repair(self) -> None:
        # Capture requests from the production client without network access.
        client = OpenAILLMClient(LLMConfig(api_key="test", model="deepseek-flash", thinking=True))
        client._sdk_client = None
        self.opt.llm = client
        anchor = ArchSnapshot(self.archs[1], 1, 94)
        self.batch[0].pbest = anchor
        hit, alt, revised = self.archs[3], cell("222222"), cell("223322")

        def call(cid, name, **args):
            return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

        def response(content=None, calls=None):
            return {"choices": [{"message": {"content": content, "tool_calls": calls,
                                              "reasoning_content": "opaque-provider-state"}}]}

        responses = [
            response(calls=[
                call("a", "query_social", particle_id=7, high_count=1, low_count=2, order="nearest"),
            ]),
            response(calls=[call("c", "check_encodings", particle_id=7, encodings=[hit, alt, revised])]),
            response(reply({7: hit}, "social").content),
            response(reply({7: revised}, "social").content),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            client, "_post_urllib_json", side_effect=responses
        ) as post:
            self.opt.cfg.pso.output_dir = tmp
            proposal = self.opt._request_particle_proposal(self.batch[0], 1)
        first, second, third, fourth = [c.args[1] for c in post.call_args_list]
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual({t["function"]["name"] for t in first["tools"]},
                         {"query_social", "check_encodings", "get_gbest"})
        self.assertEqual(len(first["messages"]), 1)
        self.assertIn("2-4 candidate encodings", first["messages"][0]["content"])
        for arch in [self.best.arch_str, *self.archs[2:-1]]:
            self.assertNotIn(arch, json.dumps(first))
        self.assertNotIn("Forbidden codes:", first["messages"][0]["content"])
        self.assertIn("gbest validation accuracy =", first["messages"][0]["content"])
        msgs = second["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool"])
        self.assertEqual(msgs[1]["reasoning_content"], "opaque-provider-state")
        self.assertEqual(msgs[1]["tool_calls"], responses[0]["choices"][0]["message"]["tool_calls"])
        self.assertEqual(msgs[2]["tool_call_id"], "a")
        self.assertEqual(json.loads(msgs[2]["content"])["high"][0]["encoding"], self.archs[2])
        check = third["messages"][-1]
        self.assertEqual(check["tool_call_id"], "c")
        self.assertEqual(
            [r["already_queried"] for r in json.loads(check["content"])["checks"]],
            [True, False, False],
        )
        self.assertIn(hit, fourth["messages"][-1]["content"])
        self.assertEqual(proposal.new_arch, revised)
        prop_trace, repair_trace = self.opt.llm_traces
        self.assertEqual(len(prop_trace["tool_rounds"]), 2)
        self.assertEqual(repair_trace["particle_id"], 7)
        self.assertFalse(repair_trace["tool_rounds"])
        self.assertEqual(self.opt.benchmark.total_val_query_calls, 0)
        self.assertEqual(self.opt.proxy.num_evaluations, 0)

    def test_deepseek_round_limit_omits_tools_and_retry_or_repair_cleans_dsml_with_extra_quota(self) -> None:
        client = OpenAILLMClient(LLMConfig(api_key="test", model="deepseek-flash", thinking=False))
        client._sdk_client = None
        self.opt.llm = client
        anchor = ArchSnapshot(self.archs[1], 1, 94)
        p7 = Particle(7, ArchSnapshot(self.archs[-1], 6, None), anchor)
        self.opt.particles = [p7]
        hit, revised = self.archs[3], cell("223322")

        def call(cid, name, **args):
            return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

        def response(content=None, calls=None):
            return {"choices": [{"message": {"content": content, "tool_calls": calls}}]}

        # Exhaust all 8 rounds on attempt=1, emit a dirty `<｜｜DSML｜｜ calls>` reply on the 9th turn,
        # then on attempt=2 verify dirty DSML was purged and +3 extra tool rounds are available,
        # then hit an already-queried arch and verify `social_repair` gets +3 more rounds!
        attempt1_rounds = [
            response(calls=[call("r1", "query_social", particle_id=7, high_count=1, low_count=1, order="nearest")]),
            *[
                response(calls=[call(f"r{i}", "check_encodings", particle_id=7, encodings=[hit, revised])])
                for i in range(2, 9)
            ],
            response(content='Thinking aloud...\n<｜｜DSML｜｜ calls><invoke name="check_encodings">{}</invoke>'),
        ]
        attempt2_and_repair = [
            response(calls=[call("r9", "check_encodings", particle_id=7, encodings=[hit, revised])]),
            response(content=reply({7: hit}, "social").content),
            response(calls=[call("r10", "check_encodings", particle_id=7, encodings=[revised, cell("232323")])]),
            response(content=reply({7: revised}, "social").content),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            client, "_post_urllib_json", side_effect=attempt1_rounds + attempt2_and_repair
        ) as post:
            self.opt.cfg.pso.output_dir = tmp
            proposal = self.opt._request_particle_proposal(p7, 1)

        self.assertEqual(proposal.new_arch, revised)
        payloads = [c.args[1] for c in post.call_args_list]
        # Turn index 8 is the round-limit finale turn after 8 tool rounds:
        finale_payload = payloads[8]
        self.assertNotIn("tools", finale_payload)
        self.assertNotIn("tool_choice", finale_payload)
        self.assertTrue(finale_payload["messages"][-1]["content"].endswith(ROUND_LIMIT_NOTICE))

        # Turn index 9 is attempt=2: dirty DSML reply must NOT remain in messages, and tools are re-enabled!
        attempt2_payload = payloads[9]
        self.assertNotIn("DSML", json.dumps(attempt2_payload["messages"]))
        self.assertNotIn("Thinking aloud...", json.dumps(attempt2_payload["messages"]))
        self.assertEqual(attempt2_payload["tool_choice"], "auto")
        self.assertIn("tools", attempt2_payload)

        # Turn index 11 is social_repair: extra tool rounds allow calling `check_encodings` in repair too!
        repair_payload = payloads[11]
        self.assertEqual(repair_payload["tool_choice"], "auto")
        self.assertIn("tools", repair_payload)
        self.assertNotIn("DSML", json.dumps(repair_payload["messages"]))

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
        parsed_err, end_idx = json.JSONDecoder().raw_decode(result["output"])
        self.assertIn("error", parsed_err)
        self.assertEqual(result["output"][end_idx:].strip(), ROUND_LIMIT_NOTICE)
        self.assertEqual(final.content, "final")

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

    def test_repaired_edits_still_pass_through_the_dual_truth_gate(self) -> None:
        init = [cell("111111"), cell("222222"), cell("333333")]
        below, above, peer = cell("123123"), cell("231231"), cell("321321")
        scores = dict(zip(init + [below, above, peer], (100, 140, 180, 20, 200, 30)))
        values = dict(zip(init + [above], (95, 87, 81, 90)))
        # The highest proxy score belongs to an inferior architecture. P0 moves to `peer` (below gate),
        # P1 repairs duplicate to `below` (below gate), P2 repairs duplicate to `above` (deterministic query).
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(pso=PSOConfig(
                num_particles=3, max_iters=1, max_true_queries=4,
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
                    reply({0: peer}),
                    reply({1: init[2]}),
                    reply({1: below}),
                    reply({2: init[0]}),
                    reply({2: above}),
                ]),
            ):
                result = opt.run()
        self.assertEqual(bench.total_val_query_calls, 4)
        self.assertEqual(bench.queried_val_archive, values)
        self.assertEqual(opt.proxy_only_archive, {below: 20, peer: 30})
        self.assertEqual([p.current.arch_str for p in result.final_particles], [peer, below, above])
        self.assertEqual(result.final_particles[2].pbest.arch_str, above)
        self.assertEqual(result.gbest_snapshot, ArchSnapshot(init[0], 100, 95))
        self.assertEqual(result.history[0].num_dedup_mutations_this_iter, 0)
        self.assertEqual(result.history[0].num_true_queries_this_iter, 1)

    def test_disabling_selection_and_legacy_config(self) -> None:
        self.assertEqual(PSOConfig.from_dict({"llm_batch_size": 2, "gbest_update_mode": "per_batch"}).social_max_per_group, 4)
        for invalid in (-1, SOCIAL_MAX_PER_GROUP + 1):
            with self.assertRaises(ValueError):
                PSOConfig(social_max_per_group=invalid)
        self.opt.cfg.pso.social_max_per_group = 0
        self.opt.save_llm_traces = False
        with patch.object(self.opt.llm, "generate", return_value=reply({7: self.archs[0]})) as llm:
            self.opt._request_particle_proposal(self.batch[0], 1)
        llm.assert_called_once()
        prompt = llm.call_args.kwargs["user_prompt"]
        self.assertNotIn("Forbidden codes:", prompt)
        self.assertIn("gbest validation accuracy =", prompt)
        self.assertNotIn("query_social", prompt)
        self.assertIsNone(llm.call_args.kwargs["tools"])


if __name__ == "__main__":
    unittest.main()
