"""Unit and end-to-end integration tests for LLM-PSO-NAS."""

from __future__ import annotations

import io
import itertools
import json
import os
import pickle
import random
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from llm_pso_nas.benchmark import (
    MockNASBench201Evaluator,
    PickleCacheBenchmarkEvaluator,
    build_benchmark_evaluator,
)
from llm_pso_nas.config import (
    BenchmarkConfig,
    ExperimentConfig,
    LLMConfig,
    PSOConfig,
    ProxyConfig,
    resolve_llm_api_key,
)
from llm_pso_nas.llm.client import BaseLLMClient, LLMResponse, MockLLMClient, OpenAILLMClient
from llm_pso_nas.llm.prompt import ParticleProposal, build_pso_prompt, parse_llm_proposal
from llm_pso_nas.llm.social import SocialKnowledgeBase
from llm_pso_nas.optimizer import LLMPSONASOptimizer
from llm_pso_nas.proxies import BaseProxyEvaluator, build_proxy_evaluator, register_proxy
from llm_pso_nas.search_space import (
    NAS_BENCH_201_OPS,
    arch_str_to_ops,
    diff_architectures,
    has_active_path,
    is_valid_arch_str,
    mutate_until_unique,
    normalize_arch_str,
    ops_to_arch_str,
)

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestNASBench201Space(unittest.TestCase):
    def test_roundtrip_and_validation(self) -> None:
        arch = "|nor_conv_3x3~0|+|nor_conv_1x1~0|skip_connect~1|+|avg_pool_3x3~0|none~1|nor_conv_3x3~2|"
        self.assertTrue(is_valid_arch_str(arch))
        ops = arch_str_to_ops(arch)
        self.assertEqual(
            ops,
            (
                "nor_conv_3x3",
                "nor_conv_1x1",
                "skip_connect",
                "avg_pool_3x3",
                "none",
                "nor_conv_3x3",
            ),
        )
        self.assertEqual(ops_to_arch_str(ops), arch)
        # Whitespace tolerance
        spaced = f"  `{arch.replace('+', ' + ')}`  "
        self.assertEqual(normalize_arch_str(spaced), arch)

        # Invalid operator or node index
        self.assertFalse(
            is_valid_arch_str(
                "|max_pool_3x3~0|+|none~0|none~1|+|none~0|none~1|none~2|"
            )
        )
        self.assertFalse(
            is_valid_arch_str(
                "|none~1|+|none~0|none~1|+|none~0|none~1|none~2|"
            )
        )

    def test_connectivity_detection(self) -> None:
        all_none = "|none~0|+|none~0|none~1|+|none~0|none~1|none~2|"
        self.assertFalse(has_active_path(all_none))

        dead_end = "|nor_conv_3x3~0|+|none~0|nor_conv_3x3~1|+|none~0|none~1|none~2|"
        self.assertFalse(has_active_path(dead_end))

        active_chain = "|nor_conv_3x3~0|+|none~0|nor_conv_1x1~1|+|none~0|none~1|skip_connect~2|"
        self.assertTrue(has_active_path(active_chain))

    def test_diff_and_dedup_mutation(self) -> None:
        a = "|nor_conv_3x3~0|+|none~0|none~1|+|skip_connect~0|none~1|none~2|"
        b = "|nor_conv_1x1~0|+|none~0|none~1|+|avg_pool_3x3~0|none~1|none~2|"
        diffs = diff_architectures(a, b)
        self.assertEqual(len(diffs), 2)
        self.assertEqual(diffs[0].edge_name, "0->1")
        self.assertEqual(diffs[1].edge_name, "0->3")

        rng = random.Random(123)
        mut_arch, mut_diffs = mutate_until_unique(a, forbidden={a}, rng=rng)
        self.assertNotEqual(mut_arch, a)
        self.assertTrue(has_active_path(mut_arch))
        self.assertGreaterEqual(len(mut_diffs), 1)
        self.assertLessEqual(len(mut_diffs), 6)

        # Verify binomial per-edge neighborhood distribution reaches both 1-hop and >=2-hop directly
        # while strictly rejecting 0-hop no-ops and disconnected cells.
        hop_counts: dict[int, int] = {}
        rich = "|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_3x3~1|nor_conv_3x3~2|"
        for _ in range(400):
            cand, d_list = mutate_until_unique(
                rich, forbidden={rich}, rng=rng, avoid_disconnected=True, edge_mutation_prob=1.0 / 6.0
            )
            self.assertNotEqual(cand, rich)
            self.assertTrue(has_active_path(cand))
            hop_counts[len(d_list)] = hop_counts.get(len(d_list), 0) + 1
        self.assertGreater(hop_counts.get(1, 0), 180)  # Majority (~60%) 1-hop
        self.assertGreater(hop_counts.get(2, 0), 70)   # Substantial (~30%) 2-hop
        self.assertGreater(hop_counts.get(3, 0), 5)    # Non-zero (~8%) 3-hop


class TestLLMClientAndPrompt(unittest.TestCase):
    def test_batch_repairs_json_and_operator_without_retry(self) -> None:
        opt = LLMPSONASOptimizer(
            ExperimentConfig(pso=PSOConfig(num_particles=2)),
            FlatProxyEvaluator(), MockNASBench201Evaluator(), MockLLMClient(),
            save_llm_traces=False,
        )
        opt._initialize_swarm()
        good = ops_to_arch_str(["skip_connect"] * 6)
        target = ops_to_arch_str(["nor_conv_3x3"] + ["avg_pool_3x3"] * 5)
        typo = target.replace("nor_conv_3x3", "or_conv_3x3")
        reason = 'Keep ",}" and , ] and \\n literal.\r\nSecond line\nThird line'
        raw_reason = json.dumps(reason).replace(r"\r\n", "\r\n").replace(r"\nThird", "\nThird")
        malformed_p1 = (
            '{"particles": [\n'
            f'{{"particle_id": 1, "strategy": "inertia", "direction": "test direction", "new_encoding": "{typo}", "reason": {raw_reason}, }},\n'
            '], }'
        )
        malformed_p0 = (
            '{"particles": [\n'
            f'{{"particle_id": 0, "strategy": "inertia", "direction": "test direction", "new_encoding": "{good}", "reason": "unchanged"}},\n'
            '], }'
        )
        for template in ("{}", "Answer:\n```json\n{}\n```", "Result: {} End."):
            resp1 = LLMResponse(content=template.format(malformed_p1))
            resp0 = LLMResponse(content=template.format(malformed_p0))
            with self.subTest(template=template), patch.object(
                opt.llm, "generate", side_effect=[resp0, resp1]
            ) as generate, self.assertLogs("llm_pso_nas", level="WARNING"):
                prop0 = opt._request_particle_proposal(opt.particles[0], iteration=1)
                prop1 = opt._request_particle_proposal(opt.particles[1], iteration=1)
                self.assertEqual(generate.call_count, 2)
                self.assertEqual(prop0, ParticleProposal(0, good, "unchanged", strategy="inertia", direction="test direction"))
                self.assertEqual(prop1, ParticleProposal(1, target, reason, strategy="inertia", direction="test direction"))

    def test_ambiguous_operator_preserves_original_edge_and_checks_topology(self) -> None:
        from llm_pso_nas.particle import ArchSnapshot, Particle

        current = ArchSnapshot(ops_to_arch_str(["skip_connect"] * 6), 1.0)
        particle = Particle(7, current, current)
        target = ops_to_arch_str(["none"] * 5 + ["skip_connect"])
        ambiguous = target.replace("skip_connect", "nor_conv_3x1")
        with self.assertLogs("llm_pso_nas", level="WARNING") as logs:
            prop = parse_llm_proposal(
                json.dumps([{"particle_id": 7, "strategy": "inertia", "direction": "test direction", "new_encoding": ambiguous}]),
                particle,
            )
        self.assertEqual(prop.new_arch, target)
        self.assertIn("restored original", logs.output[0])
        with self.assertRaisesRegex(ValueError, "particle_id=7"):
            parse_llm_proposal(
                json.dumps([{"particle_id": 7, "strategy": "inertia", "direction": "test direction", "new_encoding": ambiguous.replace("~2", "~1")}]),
                particle,
            )

    def test_request_retries_warn_before_backoff(self) -> None:
        cfg = LLMConfig(api_key="test-key")
        self.assertEqual(cfg.timeout, 100.0)
        client = OpenAILLMClient(cfg)
        client._sdk_client = None
        outcomes = [TimeoutError(), RuntimeError("HTTP 503"), LLMResponse(content="ok")]
        with patch.object(client, "_call_via_urllib", side_effect=outcomes), patch(
            "llm_pso_nas.llm.client.time.sleep"
        ) as sleep, self.assertLogs("llm_pso_nas", level="WARNING") as logs:
            self.assertEqual(client.generate("hello").content, "ok")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1.0, 2.0])
        self.assertEqual(len(logs.output), 2)
        self.assertIn("attempt 1/3, TimeoutError", logs.output[0])
        self.assertIn("HTTP 503", logs.output[1])
        self.assertIn("retrying in 2.0s", logs.output[1])

    def test_openai_payload_has_low_reasoning_effort(self) -> None:
        cfg = LLMConfig(
            model="gpt-6.1-sol",
            api_base="https://token0001.com/v1",
            api_key="test-key-123",
            reasoning_effort="low",
        )
        client = OpenAILLMClient(cfg)
        # Force urllib path to inspect exact HTTP JSON payload deterministically
        client._sdk_client = None

        captured_req = {}

        class DummyHTTPResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                body = {
                    "choices": [
                        {
                            "message": {
                                "content": "<think>internal low thought</think>{\"particles\": []}",
                                "reasoning_content": "thought trace",
                            }
                        }
                    ],
                    "usage": {"total_tokens": 42},
                }
                return json.dumps(body).encode("utf-8")

        def fake_urlopen(req, timeout=0):
            captured_req["timeout"] = timeout
            captured_req["url"] = req.full_url
            captured_req["headers"] = dict(req.header_items())
            captured_req["json"] = json.loads(req.data.decode("utf-8"))
            return DummyHTTPResponse()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client.generate("hello")

        self.assertEqual(captured_req["timeout"], 100.0)
        self.assertEqual(captured_req["url"], "https://token0001.com/v1/chat/completions")
        self.assertEqual(captured_req["json"]["model"], "gpt-6.1-sol")
        self.assertEqual(captured_req["json"]["reasoning_effort"], "low")
        self.assertNotIn("temperature", captured_req["json"])
        self.assertEqual(resp.content, '{"particles": []}')
        self.assertEqual(resp.reasoning_content, "thought trace")

    def test_deepseek_v4_1_flash_thinking_and_non_thinking_payloads(self) -> None:
        # 1. Default thinking enabled (`reasoning_effort="low"`)
        cfg_think = LLMConfig(
            model="deepseek-v4.1-flash",
            api_base="https://token0001.com/v1",
            api_key="ds-test-key",
            reasoning_effort="low",
        )
        client_think = OpenAILLMClient(cfg_think)
        client_think._sdk_client = None

        captured_payloads = []

        class DummyDSResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                body = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"particles": []}',
                                "reasoning_content": "deepseek chain of thought",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                }
                return json.dumps(body).encode("utf-8")

        def fake_urlopen(req, timeout=0):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return DummyDSResponse()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client_think.generate("optimize swarm")

        self.assertEqual(captured_payloads[0]["model"], "deepseek-v4.1-flash")
        self.assertEqual(captured_payloads[0]["thinking"], {"type": "enabled"})
        self.assertEqual(captured_payloads[0]["reasoning_effort"], "low")
        self.assertEqual(captured_payloads[0]["max_tokens"], 8192)
        self.assertNotIn("max_completion_tokens", captured_payloads[0])
        self.assertEqual(resp.content, '{"particles": []}')
        self.assertEqual(resp.reasoning_content, "deepseek chain of thought")

        # 2. Thinking explicitly disabled (`thinking=False` / `--no-thinking`)
        cfg_fast = LLMConfig(
            model="deepseek-v4.1-flash",
            api_base="https://token0001.com/v1",
            api_key="ds-test-key",
            reasoning_effort="low",
            thinking=False,
        )
        client_fast = OpenAILLMClient(cfg_fast)
        client_fast._sdk_client = None
        captured_payloads.clear()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client_fast.generate("optimize swarm fast")

        self.assertEqual(captured_payloads[0]["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", captured_payloads[0])

        # 3. SDK `extra_body` path for DeepSeek
        sdk_calls = []

        class FakeChoice:
            finish_reason = "stop"

            class message:
                content = '{"particles": []}'
                reasoning_content = "sdk thought"

        class FakeCompletion:
            choices = [FakeChoice()]
            usage = None

        class FakeSDK:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        sdk_calls.append(kwargs)
                        return FakeCompletion()

        client_sdk = OpenAILLMClient(cfg_think)
        client_sdk._sdk_client = FakeSDK()
        resp_sdk = client_sdk.generate("hello sdk")
        self.assertEqual(
            sdk_calls[0]["extra_body"],
            {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
        )
        self.assertEqual(sdk_calls[0]["max_tokens"], 8192)
        self.assertEqual(resp_sdk.reasoning_content, "sdk thought")

    def test_deepseek_api_key_priority_and_400_fallback_and_402_fast_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dotenv_file = Path(tmpdir) / ".env"
            dotenv_file.write_text('DEEPSEEK_API_KEY="dotenv-ds-key"\n', encoding="utf-8")
            with patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "env-openai-key"},
                clear=True,
            ):
                # DeepSeek model prefers DEEPSEEK_API_KEY (even from .env) over OPENAI_API_KEY
                self.assertEqual(
                    resolve_llm_api_key("deepseek-v4.1-flash", dotenv_path=str(dotenv_file)),
                    "dotenv-ds-key",
                )
                # Non-DeepSeek model prefers OPENAI_API_KEY
                self.assertEqual(
                    resolve_llm_api_key("gpt-6.1-sol", dotenv_path=str(dotenv_file)),
                    "env-openai-key",
                )

        # HTTP 400 fallback when upstream relay rejects `reasoning_effort`
        cfg = LLMConfig(
            model="deepseek-v4.1-flash",
            api_base="https://token0001.com/v1",
            api_key="ds-test-key",
            reasoning_effort="low",
        )
        client = OpenAILLMClient(cfg)
        client._sdk_client = None
        seen_bodies = []

        class OkResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return json.dumps(
                    {"choices": [{"finish_reason": "stop", "message": {"content": '{"particles": []}'}}]}
                ).encode("utf-8")

        def urlopen_400_then_ok(req, timeout=0):
            body = json.loads(req.data.decode("utf-8"))
            seen_bodies.append(body)
            if "reasoning_effort" in body:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b'{"error": "unknown field reasoning_effort"}'),
                )
            return OkResp()

        with patch("urllib.request.urlopen", side_effect=urlopen_400_then_ok):
            resp = client.generate("test fallback")

        self.assertEqual(len(seen_bodies), 2)
        self.assertIn("reasoning_effort", seen_bodies[0])
        self.assertNotIn("reasoning_effort", seen_bodies[1])
        self.assertEqual(seen_bodies[1]["thinking"], {"type": "enabled"})
        self.assertEqual(resp.content, '{"particles": []}')

        # HTTP 402 fails fast in 1 attempt instead of burning 3 retries
        calls_402 = 0

        def urlopen_402(req, timeout=0):
            nonlocal calls_402
            calls_402 += 1
            raise urllib.error.HTTPError(
                req.full_url,
                402,
                "Payment Required",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error": {"code": "insufficient_quota"}}'),
            )

        with patch("urllib.request.urlopen", side_effect=urlopen_402):
            with self.assertRaises(RuntimeError) as ctx:
                client.generate("test 402")
        self.assertEqual(calls_402, 1)
        self.assertIn("after 1 attempt(s)", str(ctx.exception))


class ScriptedDuplicateLLM(BaseLLMClient):
    """Deterministic LLM double that forces duplicate proposals and long reasons."""

    def __init__(self) -> None:
        self.prompts_seen: list[str] = []

    def generate(self, user_prompt: str, system_prompt=None, *, tools=None) -> LLMResponse:
        if user_prompt.startswith("Your proposal"):
            return self.last_response  # Force a repeated hit even after rewrite.
        self.prompts_seen.append(user_prompt)
        # Extract each particle ID and its pbest encoding (which is guaranteed already queried!)
        import re

        pattern = re.compile(
            r"### Particle ID:\s*(\d+).*?pbest Encoding:\s*`([^`]+)`",
            flags=re.DOTALL,
        )
        items = []
        long_explanation = (
            "Complete and untruncated architectural modification rationale: "
            "By comparing Cognitive pbest and Social gbest, aligned the direct skip-connection "
            "shortcut with 3x3 convolutional extraction branches to improve gradient flow."
        )
        for m in pattern.finditer(user_prompt):
            pid = int(m.group(1))
            dup_arch = m.group(2).strip()  # Intentionally duplicate an already-queried arch!
            items.append(
                {
                    "particle_id": pid,
                    "strategy": "inertia", "direction": "test direction", "new_encoding": dup_arch,
                    "reason": long_explanation,
                }
            )
        self.last_response = LLMResponse(content=json.dumps({"particles": items}, ensure_ascii=False))
        return self.last_response


class FlatProxyEvaluator(BaseProxyEvaluator):
    """Returns decreasing score after init so no post-init queries improve gbest, testing warmup+early-stop."""

    def __init__(self) -> None:
        super().__init__(use_cache=False)
        self.calls = 0

    @property
    def name(self) -> str:
        return "FlatTestProxy"

    def _compute_score(self, arch_str: str) -> float:
        self.calls += 1
        # Initial N particles get high proxy score (100.0), subsequent candidates get lower (10.0)
        return 100.0 if self.calls <= 4 else 10.0


class TestLLMPSOIntegration(unittest.TestCase):
    def test_inertia_prompt_compares_actual_evaluations_after_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                proxy=ProxyConfig(proxy_name="param_count"),
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=2,
                    warmup_iters=1,
                    early_stop_patience=2,
                    seed=7,
                    output_dir=tmpdir,
                ),
            )
            proxy = build_proxy_evaluator("param_count")
            bench = MockNASBench201Evaluator(dataset="cifar10")
            scripted_llm = ScriptedDuplicateLLM()

            opt = LLMPSONASOptimizer(
                cfg=cfg,
                proxy_evaluator=proxy,
                benchmark_evaluator=bench,
                llm_client=scripted_llm,
            )
            result = opt.run()

            # Check all 6 English prompt sections exist and zero Chinese characters leak into prompt
            import re

            self.assertEqual(len(scripted_llm.prompts_seen), 8)  # 4 particles * 2 iterations
            for p_text in scripted_llm.prompts_seen:
                self.assertIsNone(
                    re.search(r"[\u4e00-\u9fff]", p_text),
                    msg="Found unexpected non-English CJK characters in generated prompt!",
                )
                for heading in (
                    "## 1. Role Definition",
                    "## 2. Search Space Definition",
                    "## 3. Search Strategy Selection",
                    "## 4. Output Format Constraints",
                    "## 5. Particle State [Particle Encoding, Inertia, Cognitive, Social]",
                    "## 6. Task",
                ):
                    self.assertIn(heading, p_text)
                self.assertNotIn("NAS-Bench-201", p_text)
                self.assertNotIn("nasbench201", p_text.lower())

            # First round prompts (indices 0..3) must have empty inertia
            for p_text in scripted_llm.prompts_seen[:4]:
                self.assertIn("None (initial generation).", p_text)

            # LLM proposed each original pbest unchanged, then dedup mutated it -> concise 3-encoding inertia!
            for round2_prompt in scripted_llm.prompts_seen[4:]:
                self.assertNotIn("Previous LLM Proposal", round2_prompt)
                self.assertNotIn("[LLM Operator Changes]", round2_prompt)
                self.assertNotIn("Complete and untruncated architectural modification rationale", round2_prompt)
                self.assertNotIn("to improve gradient flow.", round2_prompt)
                self.assertNotIn("[System Deduplication Random Mutation Note]", round2_prompt)
                self.assertEqual(round2_prompt.count("LLM-Proposed Duplicate Encoding (Forbidden):"), 1)
                self.assertEqual(round2_prompt.count("Randomly Mutated Current Encoding:"), 1)
                self.assertEqual(
                    round2_prompt.count("Proxy Performance (LogParamProxy) Comparison: previous ="),
                    1,
                )
                for block in round2_prompt.split("### Particle ID: ")[1:]:
                    inertia = block.split("**[Inertia]")[1].split("**[Cognitive]")[0]
                    self.assertIn("Intended Edit (previous -> llm_duplicate):", inertia)
                    self.assertIn("Random Mutation (llm_duplicate -> current):", inertia)
                    self.assertIn("llm_duplicate =", inertia)

            # Verify inertia encoding & 3-encoding metrics consistency on all particles
            for particle in result.final_particles:
                self.assertIsNotNone(particle.inertia)
                assert particle.inertia is not None
                self.assertEqual(particle.inertia.new_arch, particle.current.arch_str)
                self.assertTrue(particle.inertia.was_dedup_mutated)
                self.assertIsNotNone(particle.inertia.llm_raw_arch)
                self.assertIsNotNone(particle.inertia.llm_raw_proxy_score)
                self.assertIsNotNone(particle.inertia.llm_raw_true_val_acc)
                self.assertIn("Complete and untruncated", particle.inertia.modification_reason)
                self.assertNotIn("Random Mutation", particle.inertia.modification_reason)

            # Verify output artifact written
            self.assertTrue((Path(tmpdir) / "search_result.json").exists())

    def test_inertia_ignores_legacy_mutation_log_and_system_fallback(self) -> None:
        from llm_pso_nas.llm.prompt import _format_inertia_block
        from llm_pso_nas.particle import ArchSnapshot, InertiaRecord, Particle

        original = ops_to_arch_str(["skip_connect"] * 6)
        proposal = original.replace("skip_connect", "nor_conv_1x1", 1)
        actual = proposal.replace("skip_connect", "avg_pool_3x3", 1)
        record = InertiaRecord(
            original, 10.0, 71.0, actual, 20.0, 75.0,
            "[LLM Full Modification Reason] first line\nlast line\n"
            "[System Deduplication Random Mutation Note] system-only details",
            was_dedup_mutated=True,
            llm_raw_arch=proposal,
            llm_raw_proxy_score=15.0,
            llm_raw_true_val_acc=73.5,
        )
        current = ArchSnapshot(actual, 20.0, 75.0)
        best = ArchSnapshot(original, 10.0, 80.0)
        prompt = build_pso_prompt(Particle(0, current, best, record), best)
        inertia, comparisons = prompt.split("**[Inertia]")[1].split("**[Cognitive]")
        expected_dedup = "\n".join([
            f"  - Previous Original Encoding: `{original}`",
            f"  - LLM-Proposed Duplicate Encoding (Forbidden): `{proposal}`",
            f"  - Randomly Mutated Current Encoding: `{actual}`",
            "  - Step Transitions:",
            "    - Intended Edit (previous -> llm_duplicate): Edge (0->1): skip_connect -> nor_conv_1x1",
            "    - Random Mutation (llm_duplicate -> current): Edge (0->2): skip_connect -> avg_pool_3x3",
            "  - Proxy Performance (Zen-Score) Comparison: previous = 10.000000, "
            "llm_duplicate = 15.000000 (llm_duplicate - previous = +5.000000), "
            "current = 20.000000 (current - llm_duplicate = +5.000000, current - previous = +10.000000)",
            "  - True Performance (Validation Accuracy) Comparison: "
            "previous = 71.00%, llm_duplicate = 73.50%, current = 75.00%",
        ])
        self.assertIn(expected_dedup, inertia)
        # Never splice verbose modification_reason or legacy deduplication note prose
        self.assertNotIn("first line", prompt)
        self.assertNotIn("System Deduplication Random Mutation Note", prompt)
        self.assertNotIn("system-only details", prompt)

        cognitive, social = comparisons.split("**[Social]")
        self.assertIn("current encoding uses `avg_pool_3x3`, pbest uses `skip_connect`", cognitive)
        self.assertIn("current - pbest = +10.000000", cognitive)
        self.assertIn("current - gbest = +10.000000", social)
        self.assertIn("gbest validation accuracy = 80.00%", social)
        self.assertNotIn(original, social)

        # Unqueried proxy-only duplicate reports `Not queried` for llm_duplicate true accuracy
        record.llm_raw_true_val_acc = None
        record.modification_reason = "[LLM Full Modification Reason] [System Fallback] random edit"
        self.assertEqual(
            _format_inertia_block(record),
            expected_dedup.replace("llm_duplicate = 73.50%", "llm_duplicate = Not queried"),
        )

        # Non-mutated (or parse-fallback where llm_raw_arch is None) uses the standard 2-encoding block
        expected_direct = "\n".join([
            f"  - Previous Original Encoding: `{original}`",
            f"  - Evaluated New Encoding: `{actual}`",
            "  - Encoding Difference Between Current Particle and previous:",
            "    2 edge(s) differ:",
            "      - Edge (0->1): current encoding uses `nor_conv_1x1`, previous uses `skip_connect`",
            "      - Edge (0->2): current encoding uses `avg_pool_3x3`, previous uses `skip_connect`",
            "  - Proxy Performance (Zen-Score) Comparison: previous = 10.000000, "
            "current = 20.000000 (current - previous = +10.000000)",
            "  - True Performance (Validation Accuracy) Comparison: previous = 71.00%, current = Not queried",
        ])
        record.llm_raw_arch = None
        record.llm_raw_proxy_score = None
        record.modification_reason = ""
        record.was_dedup_mutated = False
        record.new_true_val_acc = None
        self.assertEqual(_format_inertia_block(record), expected_direct)
        record.new_arch = original
        record.new_proxy_score = 10.0
        identical = _format_inertia_block(record)
        self.assertIn("Identical to previous", identical)
        self.assertNotIn("Edge (", identical)
        self.assertIn("current - previous = +0.000000", identical)

    def test_show_nasbench201_prompt_and_cli_option(self) -> None:
        import contextlib
        from main import main as cli_main

        with tempfile.TemporaryDirectory() as tmpdir:
            default_dir = Path(tmpdir) / "default_hidden"
            shown_dir = Path(tmpdir) / "explicit_shown"
            base_args = [
                "--mock",
                "--proxy",
                "param_count",
                "--num-particles",
                "2",
                "--max-iters",
                "1",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(base_args + ["--output-dir", str(default_dir)]),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        base_args
                        + ["--show-nasbench201", "--output-dir", str(shown_dir)]
                    ),
                    0,
                )

            default_trace = json.loads(
                (default_dir / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            default_res = json.loads(
                (default_dir / "search_result.json").read_text(encoding="utf-8")
            )
            self.assertFalse(default_res["config"]["pso"]["show_nasbench201"])
            self.assertIn("## 2. Search Space Definition\n", default_trace["prompt"])
            self.assertNotIn("NAS-Bench-201", default_trace["prompt"])
            self.assertNotIn("nasbench201", default_trace["prompt"].lower())

            shown_trace = json.loads(
                (shown_dir / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            shown_res = json.loads(
                (shown_dir / "search_result.json").read_text(encoding="utf-8")
            )
            self.assertTrue(shown_res["config"]["pso"]["show_nasbench201"])
            self.assertIn(
                "## 2. Search Space Definition (NAS-Bench-201)\n",
                shown_trace["prompt"],
            )
            self.assertIn(
                "original NAS-Bench-201 specification",
                shown_trace["prompt"],
            )

    def test_warmup_and_early_stopping_exact_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # 4 particles, warmup_iters = 3, patience = 2, max_iters = 20
            # With FlatProxyEvaluator, gbest never improves after initialization.
            # Iterations 1, 2, 3 are warmup (patience stays 0).
            # Iteration 4 -> patience = 1; Iteration 5 -> patience = 2 -> STOP at iter 5!
            cfg = ExperimentConfig(
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=20,
                    enable_early_stopping=True,
                    warmup_iters=3,
                    early_stop_patience=2,
                    max_true_queries=None,
                    seed=99,
                    output_dir=tmpdir,
                ),
            )
            proxy = FlatProxyEvaluator()
            bench = MockNASBench201Evaluator(dataset="cifar10")
            scripted_llm = ScriptedDuplicateLLM()

            opt = LLMPSONASOptimizer(
                cfg=cfg,
                proxy_evaluator=proxy,
                benchmark_evaluator=bench,
                llm_client=scripted_llm,
            )
            result = opt.run()

            self.assertEqual(result.total_iterations_run, 5)
            self.assertIn("early_stopping", result.stop_reason)
            self.assertEqual([h.no_improve_counter for h in result.history], [0, 0, 0, 1, 2])
            # Also verify no true queries happened after init because proxy score (10.0) < pbest (100.0)
            self.assertEqual(result.total_unique_true_queries, 4)
            for p in result.final_particles:
                self.assertIsNone(p.current.true_val_acc)

    def test_custom_proxy_registration(self) -> None:
        @register_proxy("unit_test_loss_proxy")
        class DummyLossProxy(BaseProxyEvaluator):
            @property
            def name(self) -> str:
                return "DummyLoss"

            @property
            def higher_is_better(self) -> bool:
                return False

            def _compute_score(self, arch_str: str) -> float:
                return float(arch_str.count("none"))

        evaluator = build_proxy_evaluator("unit_test_loss_proxy")
        self.assertFalse(evaluator.higher_is_better)
        self.assertTrue(evaluator.is_better(1.0, 3.0))

    def test_mock_llm_end_to_end_no_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                proxy=ProxyConfig(proxy_name="param_count"),
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=3,
                    warmup_iters=1,
                    early_stop_patience=2,
                    seed=123,
                    output_dir=tmpdir,
                ),
            )
            opt = LLMPSONASOptimizer(
                cfg=cfg,
                proxy_evaluator=build_proxy_evaluator("param_count"),
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=MockLLMClient(seed=123),
            )
            result = opt.run()
            self.assertGreaterEqual(result.best_val_acc, 50.0)
            for p in result.final_particles:
                assert p.inertia is not None
                self.assertNotIn("[System Fallback]", p.inertia.modification_reason)

    def test_dedup_mutates_only_queried_or_self_and_reuses_proxy_only(self) -> None:
        center_arch = (
            "|nor_conv_1x1~0|+|nor_conv_3x3~0|nor_conv_1x1~1|+"
            "|skip_connect~0|nor_conv_3x3~1|nor_conv_3x3~2|"
        )
        unqueried_proxy_only = (
            "|skip_connect~0|+|nor_conv_1x1~0|skip_connect~1|+"
            "|skip_connect~0|none~1|nor_conv_1x1~2|"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar100"),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=4,
                    enable_early_stopping=False,
                    max_true_queries=None,
                    seed=11,
                    output_dir=tmpdir,
                ),
            )
            proxy = build_proxy_evaluator("param_count", use_cache=False)
            bench = MockNASBench201Evaluator(dataset="cifar100")
            opt = LLMPSONASOptimizer(cfg, proxy, bench, MockLLMClient(seed=11), save_llm_traces=False)
            opt._initialize_swarm()

            # 1. Gate-eligible unqueried proxy-only encoding != current_arch must NOT be mutated and must reuse score
            opt.evaluated_proxy_archive[unqueried_proxy_only] = 42.5
            eval_before = proxy.num_evaluations
            other_current = opt.particles[0].current.arch_str
            self.assertNotEqual(other_current, unqueried_proxy_only)
            resolved_arch, resolved_score = opt._resolve_proposal(unqueried_proxy_only, other_current)
            self.assertEqual(resolved_arch, unqueried_proxy_only)
            self.assertEqual(resolved_score, 42.5)
            self.assertEqual(proxy.num_evaluations, eval_before)

            # 1b. Below-gate unqueried proxy-only repeat MUST be mutated (avoiding ineffective repeats)
            below_gate_proxy_only = (
                "|avg_pool_3x3~0|+|none~0|skip_connect~1|+"
                "|skip_connect~0|none~1|avg_pool_3x3~2|"
            )
            opt.evaluated_proxy_archive[below_gate_proxy_only] = -50.0
            mut_from_low_proxy, _ = opt._resolve_proposal(
                below_gate_proxy_only,
                other_current,
                pbest_score=opt.particles[0].pbest.proxy_score,
                gbest_score=opt.gbest.proxy_score if opt.gbest is not None else 0.0,
            )
            self.assertNotEqual(mut_from_low_proxy, below_gate_proxy_only)
            self.assertNotEqual(mut_from_low_proxy, other_current)
            self.assertTrue(has_active_path(mut_from_low_proxy))

            # 2. Unqueried encoding colliding with particle's own current_arch MUST mutate (prevent freeze)
            mut_from_self, _ = opt._resolve_proposal(unqueried_proxy_only, unqueried_proxy_only)
            self.assertNotEqual(mut_from_self, unqueried_proxy_only)
            self.assertNotIn(mut_from_self, bench.queried_val_archive)
            self.assertTrue(has_active_path(mut_from_self))

            # 3. Already-queried encoding mutates via per-edge binomial step, directly reaching >=2-hop
            bench.query_validation(center_arch)
            hops_seen = set()
            for _ in range(40):
                cand, _ = opt._resolve_proposal(center_arch, other_current)
                self.assertNotEqual(cand, center_arch)
                self.assertNotEqual(cand, other_current)
                self.assertNotIn(cand, bench.queried_val_archive)
                self.assertTrue(has_active_path(cand))
                hops_seen.add(len(diff_architectures(center_arch, cand)))
            self.assertIn(1, hops_seen)
            self.assertTrue(any(h >= 2 for h in hops_seen))

    def test_proxy_only_proposal_can_pass_another_particles_gate(self) -> None:
        initial = [ops_to_arch_str([op] * 6) for op in NAS_BENCH_201_OPS[1:4]]
        shared = ops_to_arch_str(["avg_pool_3x3"] * 6)
        scores = {initial[0]: 100.0, initial[1]: 10.0, initial[2]: 10.0, shared: 50.0}
        proposals = {i: ParticleProposal(i, shared, "Shared candidate") for i in range(3)}
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(pso=PSOConfig(
                num_particles=3, max_iters=1, max_true_queries=None,
                output_dir=tmpdir,
            ))
            proxy = FlatProxyEvaluator()  # cache disabled
            bench = MockNASBench201Evaluator()
            opt = LLMPSONASOptimizer(cfg, proxy, bench, MockLLMClient())
            with (
                patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=initial),
                patch.object(
                    opt, "_request_particle_proposal",
                    side_effect=lambda particle, **kw: proposals[particle.particle_id],
                ),
                patch.object(proxy, "_compute_score", side_effect=lambda a: scores.get(a, 0.0)) as score,
                patch.object(bench, "_query_validation_impl", side_effect=lambda a: 95 if a == shared else 80),
            ):
                result = opt.run()
            self.assertEqual(sum(c.args == (shared,) for c in score.call_args_list), 1)
            self.assertEqual(bench.total_val_query_calls, 4)
            self.assertEqual(result.history[0].num_true_queries_this_iter, 1)
            self.assertEqual(result.best_arch, shared)
            first, second, third = result.final_particles
            self.assertEqual(first.current.true_val_acc, 95)
            self.assertEqual(second.pbest.arch_str, shared)
            self.assertFalse(second.inertia.was_dedup_mutated)
            self.assertTrue(third.inertia.was_dedup_mutated)
            self.assertEqual(set(opt.proxy_only_archive), {third.current.arch_str})

    def test_shared_position_sync_across_particles_and_iterations(self) -> None:
        initial = [ops_to_arch_str([op] * 6) for op in ("skip_connect", "nor_conv_1x1")]
        low = ops_to_arch_str(["avg_pool_3x3"] * 6)
        shared = ops_to_arch_str(["nor_conv_3x3"] * 6)
        target = ops_to_arch_str(["skip_connect"] + ["nor_conv_3x3"] * 5)
        scores = {initial[0]: 10, initial[1]: 100, low: 5, shared: 50, target: 70}
        values = {initial[0]: 80, initial[1]: 80, shared: 95, target: 85}

        # Particle 1 reaches shared first (unqueried). Particle 0 validates it in round 2
        # right before Particle 1's round-2 prompt is built.
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(pso=PSOConfig(
                num_particles=2, max_iters=2,
                max_true_queries=None, output_dir=tmpdir,
            ))
            proxy, bench = FlatProxyEvaluator(), MockNASBench201Evaluator()
            opt = LLMPSONASOptimizer(cfg, proxy, bench, MockLLMClient())
            replies = [
                LLMResponse(json.dumps([{"particle_id": 0, "strategy": "inertia", "direction": "test direction", "new_encoding": low}])),
                LLMResponse(json.dumps([{"particle_id": 1, "strategy": "inertia", "direction": "test direction", "new_encoding": shared}])),
                LLMResponse(json.dumps([{"particle_id": 0, "strategy": "inertia", "direction": "test direction", "new_encoding": shared}])),
                LLMResponse(json.dumps([{"particle_id": 1, "strategy": "inertia", "direction": "test direction", "new_encoding": target}])),
            ]
            with (
                patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=initial),
                patch.object(proxy, "_compute_score", side_effect=scores.__getitem__),
                patch.object(bench, "_query_validation_impl", side_effect=values.__getitem__),
                patch.object(opt.llm, "generate", side_effect=replies),
            ):
                result = opt.run()

            prompt = opt.llm_traces[-1]["prompt"].split("### Particle ID: 1\n")[1]
            self.assertIn("Current True Performance (Validation Accuracy): 95.00%", prompt)
            self.assertIn("previous = 80.00%, current = 95.00%", prompt)
            self.assertIn(f"pbest Encoding: `{shared}`", prompt)

            particle = result.final_particles[1]
            self.assertEqual(particle.pbest.arch_str, shared)
            self.assertEqual(particle.inertia.prev_true_val_acc, 95)
            # Only the updated pbest gate (50 instead of 100) admits target.
            self.assertEqual(particle.current.true_val_acc, 85)
            self.assertEqual(result.history[1].num_pbest_updates_this_iter, 2)
            self.assertEqual(bench.total_val_query_calls, 4)

    def test_sync_inertia_when_current_accuracy_is_already_known(self) -> None:
        from llm_pso_nas.particle import ArchSnapshot, InertiaRecord, Particle

        prev = ops_to_arch_str(["skip_connect"] * 6)
        new = ops_to_arch_str(["nor_conv_3x3"] * 6)
        current = ArchSnapshot(new, 50, 95)
        inertia = InertiaRecord(prev, 10, None, new, 50, None, "")
        particle = Particle(0, current, current, inertia)
        bench = MockNASBench201Evaluator()
        bench.queried_val_archive = {prev: 80, new: 95}
        opt = LLMPSONASOptimizer(ExperimentConfig(), FlatProxyEvaluator(), bench, MockLLMClient())

        self.assertEqual(opt._sync_queried_particles([particle]), 0)
        self.assertEqual(inertia.prev_true_val_acc, 80)
        self.assertEqual(inertia.new_true_val_acc, 95)

    def test_proxy_only_sampling_uses_rank_and_updates_nearest_distance(self) -> None:
        class LossProxy(FlatProxyEvaluator):
            @property
            def higher_is_better(self) -> bool:
                return False

        ref = ops_to_arch_str(["skip_connect"] * 6)
        far = ops_to_arch_str(["nor_conv_3x3"] * 6)
        similar = ops_to_arch_str(["nor_conv_3x3"] * 5 + ["skip_connect"])
        near = ops_to_arch_str(["skip_connect"] * 5 + ["nor_conv_1x1"])
        bench = MockNASBench201Evaluator()
        bench.query_validation(ref)
        opt = LLMPSONASOptimizer(ExperimentConfig(), LossProxy(), bench, MockLLMClient())
        opt.evaluated_proxy_archive = {ref: 0.0, far: 1.0, similar: 1.0, near: 2.0}
        with patch.object(opt.rng, "choices", side_effect=[[far], [near]]) as draws:
            self.assertEqual(opt._sample_proxy_only(2), [far, near])
        first, second = draws.call_args_list
        self.assertEqual(first.args[0], [far, similar, near])
        self.assertEqual(first.kwargs["weights"], [12, 10, 1])
        self.assertEqual(second.args[0], [similar, near])
        self.assertEqual(second.kwargs["weights"], [2, 1])

    def test_reason_precedes_new_encoding_and_default_pso_config(self) -> None:
        from llm_pso_nas.particle import ArchSnapshot, Particle
        from main import _build_arg_parser

        # 1. Default PSOConfig and CLI parser defaults (no mini-batch options)
        default_pso = PSOConfig()
        self.assertEqual(default_pso.num_particles, 10)
        self.assertFalse(hasattr(default_pso, "llm_batch_size"))
        self.assertFalse(hasattr(default_pso, "gbest_update_mode"))
        self.assertEqual(default_pso.max_iters, 20)
        self.assertEqual(default_pso.warmup_iters, 12)
        self.assertEqual(default_pso.early_stop_patience, 3)

        cli_defaults = _build_arg_parser().parse_args([])
        self.assertEqual(cli_defaults.model, LLMConfig.model)
        self.assertEqual(cli_defaults.api_base, LLMConfig.api_base)
        self.assertEqual(cli_defaults.num_particles, 10)
        self.assertFalse(hasattr(cli_defaults, "llm_batch_size"))
        self.assertFalse(hasattr(cli_defaults, "gbest_update_mode"))
        self.assertEqual(cli_defaults.max_iters, 20)
        self.assertEqual(cli_defaults.warmup_iters, 12)
        self.assertEqual(cli_defaults.patience, 3)

        with patch.object(LLMConfig, "model", "custom-ds-model"), patch.object(
            LLMConfig, "api_base", "https://custom.example.com/v1"
        ):
            patched_defaults = _build_arg_parser().parse_args([])
            self.assertEqual(patched_defaults.model, "custom-ds-model")
            self.assertEqual(patched_defaults.api_base, "https://custom.example.com/v1")

        # 2. Prompt Section 3 strategy & Section 4 JSON schema emit "reason" strictly before "new_encoding"
        snap = ArchSnapshot(ops_to_arch_str(["nor_conv_3x3"] * 6), 50.0, 90.0)
        other_snap = ArchSnapshot(ops_to_arch_str(["skip_connect"] * 6), 30.0, 80.0)
        prompt_at_pbest = build_pso_prompt(Particle(0, snap, snap), gbest=snap)
        sec3_at_pbest = prompt_at_pbest.split("## 3. Search Strategy Selection")[1].split("## 4.")[0]
        self.assertIn("Cognitive disabled (`current == pbest`)", sec3_at_pbest)
        self.assertIn("Allowed strategies: inertia, social.", prompt_at_pbest)

        prompt = build_pso_prompt(Particle(0, other_snap, snap), gbest=snap)
        section_3 = prompt.split("## 3. Search Strategy Selection")[1].split("## 4.")[0]
        self.assertIn("Choose exactly one allowed strategy", section_3)
        self.assertIn("macro direction", section_3)
        self.assertIn("restore pbest exactly", section_3)
        self.assertIn("`query_social`", section_3)
        self.assertIn("2-4 candidate encodings", section_3)
        section_4 = prompt.split("## 4. Output Format Constraints")[1].split("## 5.")[0]
        self.assertLess(section_4.index('"reason"'), section_4.index('"draft_edges"'))
        self.assertLess(section_4.index('"draft_edges"'), section_4.index('"novelty_witness"'))
        self.assertLess(section_4.index('"novelty_witness"'), section_4.index('"new_encoding"'))
        self.assertLess(section_4.index('"strategy"'), section_4.index('"direction"'))
        self.assertLess(section_4.index('"direction"'), section_4.index('"reason"'))
        for ref_label in ("current", "previous", "LLM-Proposed Duplicate Encoding", "pbest",
                          "gbest", "previously validated cells"):
            self.assertIn(ref_label, section_4)

        mock_resp = MockLLMClient(seed=42).generate(prompt_at_pbest)
        self.assertLess(mock_resp.content.index('"reason"'), mock_resp.content.index('"draft_edges"'))
        self.assertLess(mock_resp.content.index('"draft_edges"'), mock_resp.content.index('"novelty_witness"'))
        self.assertLess(mock_resp.content.index('"novelty_witness"'), mock_resp.content.index('"new_encoding"'))
        parsed = parse_llm_proposal(mock_resp.content, Particle(0, snap, snap))
        self.assertEqual(parsed.particle_id, 0)
        self.assertNotEqual(parsed.new_arch, snap.arch_str)

    def test_social_1hop_tabu_and_below_gate_proxy_only_three_encoding_feedback(self) -> None:
        from llm_pso_nas.particle import ArchSnapshot, Particle

        init_arch = ops_to_arch_str(["nor_conv_3x3"] * 6)
        hop1_queried = ops_to_arch_str(["nor_conv_1x1"] + ["nor_conv_3x3"] * 5)
        hop1_low_proxy = ops_to_arch_str(["avg_pool_3x3"] + ["nor_conv_3x3"] * 5)
        hop1_gate_eligible = ops_to_arch_str(["skip_connect"] + ["nor_conv_3x3"] * 5)

        scores = {
            init_arch: 180.0,
            hop1_queried: 170.0,
            hop1_low_proxy: 110.0,        # <= 180 * 0.85 = 153 -> fails gate -> tabu & mutates on repeat
            hop1_gate_eligible: 175.0,    # > 153 -> passes gate -> NOT tabu when still proxy-only
        }
        accs = {init_arch: 90.0, hop1_queried: 88.5}

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                pso=PSOConfig(
                    num_particles=1,
                    max_iters=3,
                    enable_early_stopping=False,
                    max_true_queries=100,
                    seed=19,
                    output_dir=tmpdir,
                )
            )
            proxy = FlatProxyEvaluator()
            bench = MockNASBench201Evaluator()
            opt = LLMPSONASOptimizer(cfg, proxy, bench, MockLLMClient(seed=19))
            # Iter 1: propose hop1_low_proxy for the FIRST time -> accepted directly into proxy_only_archive
            # Iter 2: repeat hop1_low_proxy (now in proxy_only_archive & below gate) -> MUST mutate + 3-encoding inertia!
            # Iter 3: propose init_arch (already true-queried gbest) -> MUST mutate + 3-encoding inertia with true acc!
            replies = [
                LLMResponse(json.dumps([{"particle_id": 0, "reason": "r1", "strategy": "inertia", "direction": "test direction", "new_encoding": hop1_low_proxy}])),
                LLMResponse(json.dumps([{"particle_id": 0, "reason": "r2", "strategy": "inertia", "direction": "test direction", "new_encoding": hop1_low_proxy}])),
                LLMResponse(json.dumps([{"particle_id": 0, "reason": "r3", "strategy": "inertia", "direction": "test direction", "new_encoding": init_arch}])),
                LLMResponse("invalid repair"),  # Retain original r3 and mutate.
            ]
            with (
                patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[init_arch]),
                patch.object(proxy, "_compute_score", side_effect=lambda a: scores.get(a, 130.0)),
                patch.object(bench, "_query_validation_impl", side_effect=lambda a: accs.get(a, 82.0)),
                patch.object(opt.llm, "generate", side_effect=replies),
            ):
                res = opt.run()

            # Iter 1 was first-time evaluation -> 0 dedup; Iter 2 (below-gate proxy-only repeat) & Iter 3 (queried repeat) -> 1 dedup each
            self.assertEqual([h.num_dedup_mutations_this_iter for h in res.history], [0, 1, 1])

            # Tabu information is fetched only through a tool, never pasted into the prompt.
            iter2_prompt = opt.llm_traces[1]["prompt"]
            self.assertIn("get_gbest", iter2_prompt)
            self.assertNotIn("Explored 1-Hop Neighborhood Tabu", iter2_prompt)
            self.assertNotIn("Val=Not queried", iter2_prompt)
            # Iter 1 did NOT mutate, so Iter 2 [Inertia] uses 2-encoding format
            self.assertNotIn("LLM-Proposed Duplicate Encoding (Forbidden):", iter2_prompt)

            # Check Iter 3 prompt: Iter 2 mutated below-gate proxy-only repeat -> 3-encoding [Inertia] with llm_duplicate = Not queried!
            iter3_prompt = opt.llm_traces[2]["prompt"]
            self.assertIn(f"LLM-Proposed Duplicate Encoding (Forbidden): `{hop1_low_proxy}`", iter3_prompt)
            self.assertIn("llm_duplicate = 110.000000", iter3_prompt)
            self.assertIn("llm_duplicate = Not queried", iter3_prompt)

            # Check final particle state after Iter 3 (queried duplicate init_arch -> llm_raw_true_val_acc = 90.0)
            final_inertia = res.final_particles[0].inertia
            assert final_inertia is not None
            self.assertTrue(final_inertia.was_dedup_mutated)
            self.assertEqual(final_inertia.llm_raw_arch, init_arch)
            self.assertEqual(final_inertia.llm_raw_proxy_score, 180.0)
            self.assertEqual(final_inertia.llm_raw_true_val_acc, 90.0)

            opt.benchmark.queried_val_archive[hop1_queried] = 88.5
            opt.evaluated_proxy_archive[hop1_queried] = 170.0
            opt.evaluated_proxy_archive[hop1_gate_eligible] = 175.0
            kb = SocialKnowledgeBase(
                bench.queried_val_archive, opt.evaluated_proxy_archive, opt.particles,
                opt.gbest, 4, opt._passes_proxy_gate_threshold,
            )
            tabu = kb.execute("get_gbest", '{"particle_id":0}')["tabu"]
            by_op = {entry["op"]: entry["reason"] for entry in tabu if entry["edge"] == "0->1"}
            self.assertEqual(by_op["nor_conv_1x1"], "already_queried")
            self.assertEqual(by_op["avg_pool_3x3"], "below_proxy_gate")
            self.assertNotIn("skip_connect", by_op)

        # Verify parser prioritizes corrected `new_encoding` over `draft_edges`, and recovers from `draft_edges` if `new_encoding` is broken
        p_dummy = Particle(0, ArchSnapshot(init_arch, 180.0, 90.0), ArchSnapshot(init_arch, 180.0, 90.0))
        draft_dict = {
            "0->1": "nor_conv_3x3", "0->2": "nor_conv_1x1", "1->2": "nor_conv_3x3",
            "0->3": "skip_connect", "1->3": "nor_conv_3x3", "2->3": "nor_conv_3x3",
        }
        corrected_arch = "|nor_conv_3x3~0|+|nor_conv_1x1~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_3x3~1|nor_conv_1x1~2|"
        parsed_override = parse_llm_proposal(
            json.dumps({
                "particles": [{
                    "particle_id": 0,
                    "reason": "self-corrected on 2->3 after witness audit",
                    "draft_edges": draft_dict,
                    "novelty_witness": "vs gbest: adjusted (2->3) to nor_conv_1x1",
                    "strategy": "inertia", "direction": "test direction", "new_encoding": corrected_arch,
                }]
            }),
            p_dummy,
        )
        self.assertEqual(parsed_override.new_arch, corrected_arch)

        parsed_recovered = parse_llm_proposal(
            json.dumps({
                "particles": [{
                    "particle_id": 0,
                    "reason": "broken final string recovered from draft_edges",
                    "draft_edges": draft_dict,
                    "novelty_witness": "vs gbest: (0->2) nor_conv_1x1!=nor_conv_3x3",
                    "strategy": "inertia", "direction": "test direction", "new_encoding": "|truncated_invalid_string|",
                }]
            }),
            p_dummy,
        )
        self.assertEqual(
            parsed_recovered.new_arch,
            "|nor_conv_3x3~0|+|nor_conv_1x1~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_3x3~1|nor_conv_3x3~2|",
        )

    def test_dual_truth_pbest_gbest_gate_annealed_prob_and_early_stop_finale(self) -> None:
        import math

        # 1. Default max_true_queries is 100, dedup_mutation_prob is 1/6, tuned pacing defaults
        default_cfg = PSOConfig()
        self.assertEqual(default_cfg.max_true_queries, 100)
        self.assertAlmostEqual(default_cfg.dedup_mutation_prob, 1.0 / 6.0, places=6)
        self.assertAlmostEqual(default_cfg.query_prob_delta, 0.30, places=6)
        self.assertAlmostEqual(default_cfg.query_prob_alpha, 0.30, places=6)
        self.assertAlmostEqual(default_cfg.query_prob_kappa, 0.80, places=6)
        self.assertAlmostEqual(default_cfg.query_prob_tau_min, 0.08, places=6)
        self.assertAlmostEqual(default_cfg.query_prob_tau_max, 0.60, places=6)
        with self.assertRaises(ValueError):
            PSOConfig(query_prob_delta=-0.01)

        # 2. Exact mathematical verification of `_compute_remaining_rounds`, `_compute_query_probability` & `_decide_true_query`
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                proxy=ProxyConfig(proxy_name="param_count"),
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(num_particles=10, max_true_queries=100, seed=42, output_dir=tmpdir),
            )
            opt = LLMPSONASOptimizer(
                cfg=cfg,
                proxy_evaluator=build_proxy_evaluator("param_count"),
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=MockLLMClient(seed=42),
                save_llm_traces=False,
            )
            opt._initialize_swarm()
            # Verify smooth remaining-rounds countdown across warmup (1..12) and post-warmup patience (13+)
            self.assertEqual(opt._compute_remaining_rounds(iteration=1), 15)
            self.assertEqual(opt._compute_remaining_rounds(iteration=12), 4)
            self.assertEqual(opt._compute_remaining_rounds(iteration=13, no_improve_counter=0), 3)
            self.assertEqual(opt._compute_remaining_rounds(iteration=14, no_improve_counter=1), 2)
            self.assertEqual(opt._compute_remaining_rounds(iteration=15, no_improve_counter=2), 1)
            # Bounded by max_iters (20) when late improvement resets stagnation
            self.assertEqual(opt._compute_remaining_rounds(iteration=19, no_improve_counter=0), 2)
            self.assertEqual(opt._compute_remaining_rounds(iteration=20, no_improve_counter=0), 1)

            # Mid-round gbest improvement immediately restores full patience horizon
            opt._active_iteration = 15
            opt._active_no_improve_counter = 2
            assert opt.gbest is not None and opt.gbest.true_val_acc is not None
            opt._iter_prev_gbest_val = opt.gbest.true_val_acc
            self.assertEqual(opt._compute_remaining_rounds(), 1)
            opt._iter_prev_gbest_val = opt.gbest.true_val_acc - 0.5
            self.assertEqual(opt._compute_remaining_rounds(), 3)
            opt._active_iteration = None
            opt._iter_prev_gbest_val = None

            # Consume 45 extra queries -> 55 used total, remaining = 45
            all_cands = [
                ops_to_arch_str(ops) for ops in itertools.product(NAS_BENCH_201_OPS, repeat=6)
            ]
            for arch in all_cands:
                if opt.benchmark.num_unique_queries >= 55:
                    break
                if arch not in opt.benchmark.queried_val_archive:
                    opt.benchmark.query_validation(arch)
            self.assertEqual(opt.benchmark.num_unique_queries, 55)

            # At iter=1 (rem_rounds=15): q_rem = 45 / 15 = 3.0, ref_per_round = 5.0 -> r_B = 0.60
            # r_B^0.80 = 0.60^0.80, T = 0.08 + 0.52 * 0.60 = 0.392, delta = 0.30
            # Case A (cognitive breakthrough new > pbest -> deterministic query, even if curr was 186!)
            self.assertEqual(opt._decide_true_query(90.0, 60.0, 180.0), (True, False))
            self.assertEqual(opt._decide_true_query(157.0, 146.0, 180.0), (True, False))
            # Lagging particle failing to improve over pbest <= s_floor_g (126.0) gets exact 0.0
            self.assertEqual(opt._compute_query_probability(60.0, 60.0, 180.0), 0.0)
            self.assertEqual(opt._decide_true_query(60.0, 60.0, 180.0), (False, False))

            # Case B (social proxy-inversion band gbest <= new <= pbest: gbest=156, new=157, pbest=172)
            p_inv = opt._compute_query_probability(new_score=157.0, pbest_score=172.0, gbest_score=156.0)
            expected_inv = 0.6 ** 0.80
            self.assertAlmostEqual(p_inv, expected_inv, places=6)
            self.assertGreater(p_inv, 0.65)

            # Case C (global tolerance tail s_floor_g < new <= s_low: pbest=175, gbest=188 -> s_low=175, s_floor_g=131.6)
            s_floor_g = 188.0 * (1.0 - 0.30)
            u_tail = (174.04 - s_floor_g) / (175.0 - s_floor_g)
            d_low = (175.0 - 174.04) / 175.0
            d_gb = (188.0 - 174.04) / 188.0
            p_tail = opt._compute_query_probability(new_score=174.04, pbest_score=175.0, gbest_score=188.0)
            expected_tail = (0.6 ** 0.80) * (u_tail ** 0.30) * math.exp(-(d_low + d_gb) / 0.392)
            self.assertAlmostEqual(p_tail, expected_tail, places=6)
            self.assertGreater(p_tail, 0.50)

            # As early stopping approaches with the same remaining budget (rem_rounds: 15 -> 3 -> 2 -> 1),
            # query probability accelerates strictly monotonically rather than decaying!
            p_r15 = opt._compute_query_probability(132.2, 175.0, 188.0, iteration=1)
            p_r3 = opt._compute_query_probability(132.2, 175.0, 188.0, iteration=13, no_improve_counter=0)
            p_r2 = opt._compute_query_probability(132.2, 175.0, 188.0, iteration=14, no_improve_counter=1)
            p_r1 = opt._compute_query_probability(132.2, 175.0, 188.0, iteration=15, no_improve_counter=2)
            self.assertLess(p_r15, p_r3)
            self.assertLess(p_r3, p_r2)
            self.assertLess(p_r2, p_r1)
            self.assertGreater(p_r1, 0.70)

            # Exact continuity at s_new == gbest when gbest <= pbest (156.0) and hard cutoff at s_floor_g
            p_at_gb = opt._compute_query_probability(156.0, 172.0, 156.0)
            p_just_below_gb = opt._compute_query_probability(156.0 - 1e-7, 172.0, 156.0)
            self.assertAlmostEqual(p_at_gb, p_just_below_gb, places=5)
            self.assertEqual(opt._compute_query_probability(s_floor_g, 175.0, 188.0), 0.0)
            self.assertEqual(opt._decide_true_query(120.0, 175.0, 188.0), (False, False))
            self.assertEqual(opt._decide_true_query(190.0, 175.0, 188.0), (True, False))

            # Case D (disconnected sentinel protection & mirror symmetry for lower-is-better proxies)
            self.assertEqual(opt._compute_query_probability(-1e9, 175.0, 188.0), 0.0)
            self.assertEqual(opt._compute_query_probability(-1e9, -1e9, -1e9), 0.0)
            self.assertEqual(opt._decide_true_query(10.0, -1e9, 188.0), (True, False))

            class LossViewProxy(BaseProxyEvaluator):
                @property
                def name(self) -> str:
                    return "LossView"

                @property
                def higher_is_better(self) -> bool:
                    return False

                def _compute_score(self, arch_str: str) -> float:
                    return 0.0

            opt_loss = LLMPSONASOptimizer(
                cfg=cfg,
                proxy_evaluator=LossViewProxy(),
                benchmark_evaluator=opt.benchmark,
                llm_client=MockLLMClient(seed=42),
                save_llm_traces=False,
            )
            opt_loss.particles = opt.particles
            self.assertAlmostEqual(
                opt_loss._compute_query_probability(-174.04, -175.0, -188.0),
                p_tail,
                places=6,
            )
            self.assertEqual(opt_loss._decide_true_query(-190.0, -175.0, -188.0), (True, False))
            self.assertEqual(opt_loss._decide_true_query(-120.0, -175.0, -188.0), (False, False))

        # 3. End-of-iteration mandatory backfill is disabled (no forced queries below floor),
        #    while early-stop budget finale still spends remaining budget up to 100!
        class ConstantAccOracle(MockNASBench201Evaluator):
            def _query_validation_impl(self, norm_arch: str) -> float:
                return 80.0

        with tempfile.TemporaryDirectory() as tmpdir_no_fill, tempfile.TemporaryDirectory() as tmpdir_es:
            cfg_no_fill = ExperimentConfig(
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=16,
                    max_iters=4,
                    enable_early_stopping=False,
                    max_true_queries=100,
                    seed=42,
                    output_dir=tmpdir_no_fill,
                ),
            )
            res_no_fill = LLMPSONASOptimizer(
                cfg=cfg_no_fill,
                proxy_evaluator=FlatProxyEvaluator(),
                benchmark_evaluator=ConstantAccOracle(dataset="cifar10"),
                llm_client=ScriptedDuplicateLLM(),
            ).run()
            self.assertEqual(res_no_fill.total_iterations_run, 4)
            # No post-init queries occur when all proposals score 10 <= min/floor (gbest=100, floor=85)
            self.assertEqual(res_no_fill.total_unique_true_queries, 16)
            self.assertTrue(all(h.num_true_queries_this_iter == 0 for h in res_no_fill.history))

            # When early stopping triggers at iter 6, `_fill_early_stop_budget` spends remaining 84 queries
            cfg_es_budget = ExperimentConfig(
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=16,
                    max_iters=15,
                    enable_early_stopping=True,
                    warmup_iters=4,
                    early_stop_patience=2,
                    max_true_queries=100,
                    seed=42,
                    output_dir=tmpdir_es,
                ),
            )
            opt_es = LLMPSONASOptimizer(
                cfg=cfg_es_budget,
                proxy_evaluator=FlatProxyEvaluator(),
                benchmark_evaluator=ConstantAccOracle(dataset="cifar10"),
                llm_client=ScriptedDuplicateLLM(),
            )
            res_es_budget = opt_es.run()
            self.assertEqual(res_es_budget.total_iterations_run, 6)
            self.assertIn("early_stopping", res_es_budget.stop_reason)
            self.assertEqual(res_es_budget.total_unique_true_queries, 100)
            self.assertEqual(opt_es.benchmark.total_val_query_calls, 100)
            self.assertEqual([t["phase"] for t in opt_es.llm_traces], ["propose", "social_repair"] * 96)
            last = res_es_budget.history[-1]
            self.assertEqual(last.num_archive_queries_this_iter, 84)
            self.assertEqual(last.total_unique_true_queries, 100)
            self.assertEqual(16 + sum(h.num_true_queries_this_iter for h in res_es_budget.history), 100)
            ckpt = json.loads((Path(tmpdir_es) / "checkpoint.json").read_text())
            self.assertEqual(ckpt["queried_val_archive"], opt_es.benchmark.queried_val_archive)
            self.assertEqual(ckpt["history"][-1]["total_unique_true_queries"], 100)

    def test_dual_truth_gate_unlocks_sub_anchor_optimum_without_valley_detour(self) -> None:
        init_arch = ops_to_arch_str(["nor_conv_3x3"] * 6)
        valley_arch = ops_to_arch_str(["skip_connect"] * 6)
        inverted_opt_arch = ops_to_arch_str(["nor_conv_3x3"] * 5 + ["nor_conv_1x1"])
        high_fp_arch = ops_to_arch_str(["skip_connect"] + ["nor_conv_3x3"] * 5)
        below_floor_arch = ops_to_arch_str(["avg_pool_3x3"] * 5 + ["skip_connect"])

        proxy_scores = {
            init_arch: 180.0,
            inverted_opt_arch: 174.0,  # Within (1 - 0.30) * 180 = 126 tolerance band, even when curr==pbest==gbest!
            valley_arch: 120.0,        # <= 174 * 0.70 = 121.8 -> hard rejected (0 queries)
            high_fp_arch: 192.0,       # > max(174, 174) -> deterministic query
            below_floor_arch: 115.0,   # <= 174 * 0.70 = 121.8 -> hard rejected even when curr=192!
        }
        true_accs = {
            init_arch: 90.0,
            inverted_opt_arch: 95.5,
            valley_arch: 82.0,
            high_fp_arch: 89.0,
            below_floor_arch: 84.0,
        }
        round_moves = [inverted_opt_arch, valley_arch, high_fp_arch, below_floor_arch]

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                pso=PSOConfig(
                    num_particles=1,
                    max_iters=4,
                    enable_early_stopping=False,
                    max_true_queries=100,
                    seed=1,  # Uniform draw in round 1 is ~0.13 < ~0.77 tolerance-band prob
                    output_dir=tmpdir,
                )
            )
            proxy = FlatProxyEvaluator()
            bench = MockNASBench201Evaluator()
            opt = LLMPSONASOptimizer(cfg, proxy, bench, MockLLMClient(seed=1), save_llm_traces=False)
            replies = [
                LLMResponse(json.dumps([{"particle_id": 0, "strategy": "inertia", "direction": "test direction", "new_encoding": arch, "reason": "step"}]))
                for arch in round_moves
            ]
            with (
                patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[init_arch]),
                patch.object(proxy, "_compute_score", side_effect=proxy_scores.__getitem__),
                patch.object(bench, "_query_validation_impl", side_effect=true_accs.__getitem__),
                patch.object(opt.llm, "generate", side_effect=replies),
            ):
                res = opt.run()

            # Round 1: pbest=gbest=180, new=174 in tolerance band (153, 180] -> queried directly on Round 1!
            self.assertEqual(res.history[0].num_true_queries_this_iter, 1)
            self.assertEqual(res.history[0].num_prob_queries_this_iter, 1)
            self.assertEqual(res.history[0].gbest_arch, inverted_opt_arch)
            self.assertEqual(res.history[0].gbest_val_acc, 95.5)
            # Round 2: 120 <= 174 * 0.85 (147.9) -> accept only (0 queries)
            self.assertEqual(res.history[1].num_true_queries_this_iter, 0)
            self.assertIn(valley_arch, opt.proxy_only_archive)
            # Round 3: 192 > max(174, 174) -> deterministic query (direct=1, prob=0); pbest/gbest stay 174 (95.5%)
            self.assertEqual(res.history[2].num_true_queries_this_iter, 1)
            self.assertEqual(res.history[2].num_prob_queries_this_iter, 0)
            # Round 4: curr=192 > pbest=gbest=174; 140 <= 147.9 -> 0 queries (unverified/failed curr=192 ignored!)
            self.assertEqual(res.history[3].num_true_queries_this_iter, 0)
            self.assertEqual(res.final_particles[0].pbest.arch_str, inverted_opt_arch)
            self.assertIsNone(res.final_particles[0].current.true_val_acc)
            self.assertEqual(res.total_unique_true_queries, 3)

    def test_prompt_includes_dataset_input_resolutions_without_benchmark_leak(self) -> None:
        from llm_pso_nas.particle import ArchSnapshot, Particle

        snap = ArchSnapshot(
            arch_str="|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_3x3~1|nor_conv_1x1~2|",
            proxy_score=170.0,
            true_val_acc=90.0,
        )
        p0 = Particle(particle_id=0, current=snap, pbest=snap, inertia=None)

        p_c10 = build_pso_prompt(p0, gbest=snap, dataset="cifar10", show_nasbench201=False)
        self.assertIn("`32x32`", p_c10)
        self.assertIn("`3x32x32`, 10 classes", p_c10)
        self.assertIn("`32x32` (Stage 1), `16x16` (Stage 2), and `8x8` (Stage 3)", p_c10)
        self.assertNotIn("nasbench201", p_c10.lower())
        self.assertNotIn("nas-bench-201", p_c10.lower())

        p_c100 = build_pso_prompt(p0, gbest=snap, dataset="cifar100", show_nasbench201=False)
        self.assertIn("`3x32x32`, 100 classes", p_c100)
        self.assertIn("`32x32` (Stage 1), `16x16` (Stage 2), and `8x8` (Stage 3)", p_c100)

        p_img16 = build_pso_prompt(p0, gbest=snap, dataset="ImageNet16-120", show_nasbench201=False)
        self.assertIn("`16x16`", p_img16)
        self.assertIn("`3x16x16`, 120 classes", p_img16)
        self.assertIn("`16x16` (Stage 1), `8x8` (Stage 2), and `4x4` (Stage 3)", p_img16)
        self.assertNotIn("nasbench201", p_img16.lower())
        self.assertNotIn("nas-bench-201", p_img16.lower())


class TestPickleCacheBenchmarkEvaluator(unittest.TestCase):
    def test_acc_cache_pkl_auto_detection_and_percentage_scaling(self) -> None:
        arch_a = "|nor_conv_3x3~0|+|nor_conv_3x3~0|avg_pool_3x3~1|+|skip_connect~0|nor_conv_3x3~1|skip_connect~2|"
        arch_b = "|avg_pool_3x3~0|+|nor_conv_1x1~0|skip_connect~1|+|nor_conv_1x1~0|skip_connect~1|skip_connect~2|"
        payload = {
            "version": 1,
            "source": {"file": "NAS-Bench-201-v1_1-096897.pth", "size": 5003180601},
            "datasets": ["cifar10", "cifar100", "ImageNet16-120"],
            "valid": {
                arch_a: (0.9076933332, 0.6982666661, 0.4448888876),
                f"  {arch_b}  ": (0.8198266666, 0.5270000000, 0.2821111108),
            },
            "test": {
                arch_a: (0.9366000000, 0.7029333330, 0.4403333325),
                arch_b: (0.8586333333, 0.5291333329, 0.2663333329),
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "NAS-Bench-201-v1_1-096897.acc_cache.pkl"
            with pkl_path.open("wb") as fh:
                pickle.dump(payload, fh)

            for ds, expected_val, expected_test in [
                ("cifar10", 90.76933332, 93.66),
                ("cifar10-valid", 90.76933332, 93.66),
                ("cifar100", 69.82666661, 70.29333330),
                ("ImageNet16-120", 44.48888876, 44.03333325),
            ]:
                ev = build_benchmark_evaluator(
                    BenchmarkConfig(
                        backend="auto",
                        benchmark_path=str(pkl_path),
                        dataset=ds,  # type: ignore[arg-type]
                    )
                )
                self.assertIsInstance(ev, PickleCacheBenchmarkEvaluator)
                val_acc = ev.query_validation(arch_a)
                self.assertAlmostEqual(val_acc, expected_val, places=5)
                report = ev.query_final_test(arch_a)
                self.assertAlmostEqual(report.val_acc, expected_val, places=5)
                self.assertAlmostEqual(report.test_acc, expected_test, places=5)
                self.assertEqual(ev.num_unique_queries, 1)

                # Whitespace-padded key lookup
                val_b = ev.query_validation(arch_b)
                self.assertGreater(val_b, 20.0)
                self.assertEqual(ev.num_unique_queries, 2)

            # Unsupported hp / random_seed_during_search must fail explicitly
            with self.assertRaises(ValueError):
                PickleCacheBenchmarkEvaluator(str(pkl_path), dataset="cifar10", hp="12")
            with self.assertRaises(ValueError):
                PickleCacheBenchmarkEvaluator(
                    str(pkl_path), dataset="cifar10", random_seed_during_search=True
                )

    def test_end_to_end_pso_with_pkl_cache(self) -> None:
        all_archs = [
            ops_to_arch_str(ops) for ops in itertools.product(NAS_BENCH_201_OPS, repeat=6)
        ]
        valid_dict = {arch: (0.88, 0.65, 0.40) for arch in all_archs}
        test_dict = {arch: (0.915, 0.66, 0.41) for arch in all_archs}
        payload = {
            "version": 1,
            "source": {"file": "NAS-Bench-201-v1_1-096897.pth", "size": 5003180601},
            "datasets": ["cifar10", "cifar100", "ImageNet16-120"],
            "valid": valid_dict,
            "test": test_dict,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "NAS-Bench-201-v1_1-096897.acc_cache.pkl"
            with pkl_path.open("wb") as fh:
                pickle.dump(payload, fh)

            cfg = ExperimentConfig(
                proxy=ProxyConfig(proxy_name="param_count"),
                benchmark=BenchmarkConfig(
                    backend="auto",
                    benchmark_path=str(pkl_path),
                    dataset="cifar10",
                ),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=2,
                    warmup_iters=1,
                    early_stop_patience=2,
                    seed=42,
                    output_dir=tmpdir,
                ),
            )
            opt = LLMPSONASOptimizer(
                cfg=cfg,
                proxy_evaluator=build_proxy_evaluator("param_count"),
                benchmark_evaluator=build_benchmark_evaluator(cfg.benchmark),
                llm_client=MockLLMClient(seed=42),
            )
            result = opt.run()
            self.assertAlmostEqual(result.best_val_acc, 88.0, places=4)
            self.assertAlmostEqual(result.final_test_acc, 91.5, places=4)


class TestMultiSeedRunner(unittest.TestCase):
    def test_resolve_seed_list_formats(self) -> None:
        from main import resolve_seed_list

        self.assertEqual(resolve_seed_list(42, 4, None), [42, 43, 44, 45])
        self.assertEqual(
            resolve_seed_list(42, 1, ["10, 20, 30-32", "20", "40"]),
            [10, 20, 30, 31, 32, 40],
        )
        with self.assertRaises(ValueError):
            resolve_seed_list(42, 0, None)
        with self.assertRaises(ValueError):
            resolve_seed_list(42, 1, ["50-40"])

    def test_multi_seed_isolation_and_exact_reproducibility(self) -> None:
        import contextlib
        from main import main as cli_main

        with tempfile.TemporaryDirectory() as tmpdir:
            multi_dir = Path(tmpdir) / "multi_out"
            single_dir = Path(tmpdir) / "single_102"

            common_args = [
                "--mock",
                "--proxy",
                "param_count",
                "--num-particles",
                "4",
                "--max-iters",
                "3",
                "--warmup-iters",
                "1",
                "--patience",
                "2",
            ]

            with contextlib.redirect_stdout(io.StringIO()):
                rc_multi = cli_main(
                    common_args
                    + [
                        "--seed",
                        "100",
                        "--num-runs",
                        "3",
                        "--output-dir",
                        str(multi_dir),
                    ]
                )
                rc_single = cli_main(
                    common_args
                    + [
                        "--seed",
                        "102",
                        "--output-dir",
                        str(single_dir),
                    ]
                )

            self.assertEqual(rc_multi, 0)
            self.assertEqual(rc_single, 0)

            summary_path = multi_dir / "multi_seed_summary.json"
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["completed_seeds"], [100, 101, 102])
            self.assertEqual(summary["num_runs_completed"], 3)
            self.assertIn("val_acc_mean", summary["statistics"])
            self.assertIn("test_acc_std", summary["statistics"])

            for s in (100, 101, 102):
                self.assertTrue((multi_dir / f"seed_{s}" / "search_result.json").is_file())
                self.assertTrue((multi_dir / f"seed_{s}" / "llm_traces.jsonl").is_file())

            # Verify 3rd run (seed 102) in multi-seed mode matches standalone seed 102 identically
            multi_102 = json.loads(
                (multi_dir / "seed_102" / "search_result.json").read_text(encoding="utf-8")
            )
            standalone_102 = json.loads(
                (single_dir / "search_result.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                multi_102["result"]["best_arch"],
                standalone_102["result"]["best_arch"],
            )
            self.assertEqual(
                multi_102["result"]["best_val_acc"],
                standalone_102["result"]["best_val_acc"],
            )
            self.assertEqual(
                multi_102["result"]["final_test_acc"],
                standalone_102["result"]["final_test_acc"],
            )
            self.assertEqual(
                multi_102["result"]["total_unique_true_queries"],
                standalone_102["result"]["total_unique_true_queries"],
            )
            # Verifystandalone match
            self.assertEqual(
                multi_102["queried_val_archive"],
                standalone_102["queried_val_archive"],
            )


class FaultInjectedMockLLMClient(MockLLMClient):
    """MockLLMClient wrapper that raises RuntimeError on a specific 1-based call index."""

    def __init__(self, seed: int = 42, fail_on_call: int | None = None) -> None:
        super().__init__(seed=seed)
        self.fail_on_call = fail_on_call
        self.call_count = 0

    def generate(self, user_prompt: str, system_prompt=None, *, tools=None) -> LLMResponse:
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count == self.fail_on_call:
            raise RuntimeError(f"Simulated network failure on LLM call #{self.call_count}")
        return super().generate(user_prompt=user_prompt, system_prompt=system_prompt, tools=tools)


class TestSearchResume(unittest.TestCase):
    def test_resume_early_stop_fills_small_pool_and_reselects_best(self) -> None:
        from main import _try_load_completed_terminal_seed

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = ExperimentConfig(pso=PSOConfig(
                num_particles=4, max_iters=10, warmup_iters=0, early_stop_patience=1,
                max_true_queries=None, avoid_disconnected=True, output_dir=tmpdir,
            ))
            original = LLMPSONASOptimizer(
                cfg, FlatProxyEvaluator(), MockNASBench201Evaluator(), ScriptedDuplicateLLM()
            )
            result = original.run()
            self.assertEqual(result.total_unique_true_queries, 4)
            winner = result.final_particles[0].current.arch_str
            self.assertIn(winner, original.proxy_only_archive)

            cfg.pso.max_true_queries = 10
            self.assertIsNone(_try_load_completed_terminal_seed(out, out, cfg, None))
            bench = MockNASBench201Evaluator()
            llm = ScriptedDuplicateLLM()
            resumed = LLMPSONASOptimizer(cfg, FlatProxyEvaluator(), bench, llm)
            with patch.object(
                bench, "_query_validation_impl", side_effect=lambda a: 99 if a == winner else 50
            ), patch.object(bench, "query_final_test", wraps=bench.query_final_test) as test:
                filled = resumed.run(resume=True)
                test.assert_called_once_with(winner)
            self.assertFalse(llm.prompts_seen)
            self.assertEqual(resumed.proxy.num_evaluations, 2)
            self.assertEqual(bench.total_val_query_calls, 10)
            self.assertTrue(all(has_active_path(a) for a in bench.queried_val_archive))
            self.assertEqual(filled.gbest_snapshot.arch_str, winner)
            self.assertEqual(filled.final_particles[0].pbest.arch_str, winner)
            self.assertEqual(filled.final_particles[0].inertia.new_true_val_acc, 99)
            self.assertEqual(filled.history[-1].gbest_val_acc, 99)
            self.assertEqual(filled.history[-1].num_archive_queries_this_iter, 6)
            self.assertEqual(filled.stop_reason, result.stop_reason)
            self.assertIsNotNone(_try_load_completed_terminal_seed(out, out, cfg, None))
            again = LLMPSONASOptimizer(cfg, FlatProxyEvaluator(), MockNASBench201Evaluator(), llm)
            self.assertEqual(again.run(resume=True).to_dict(), filled.to_dict())
            self.assertEqual(again.benchmark.total_val_query_calls, 10)

    @staticmethod
    def _strip_elapsed(result_dict: dict) -> dict:
        cleaned = json.loads(json.dumps(result_dict))
        for item in cleaned.get("history", []):
            item.pop("elapsed_sec", None)
        return cleaned

    def test_mid_iteration_crash_recovery_exact_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir) / "baseline"
            crash_dir = Path(tmpdir) / "crashed_and_resumed"

            def make_cfg(out_dir: Path) -> ExperimentConfig:
                return ExperimentConfig(
                    proxy=ProxyConfig(proxy_name="param_count"),
                    benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                    pso=PSOConfig(
                        num_particles=6,
                        max_iters=4,
                        warmup_iters=2,
                        early_stop_patience=5,
                        seed=2026,
                        output_dir=str(out_dir),
                    ),
                )

            # 1. Uninterrupted baseline run
            base_opt = LLMPSONASOptimizer(
                cfg=make_cfg(base_dir),
                proxy_evaluator=build_proxy_evaluator("param_count"),
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=FaultInjectedMockLLMClient(seed=2026, fail_on_call=None),
            )
            base_res = base_opt.run()

            # 2. Crash mid-way through Iteration 2 (after Iter 1 [>=6 calls] + first particles of Iter 2)
            iter1_calls = sum(1 for t in base_opt.llm_traces if t["iteration"] == 1)
            fail_call_idx = iter1_calls + 3  # Crash after 2 particles finish in Iteration 2
            crashing_llm = FaultInjectedMockLLMClient(seed=2026, fail_on_call=fail_call_idx)
            crash_opt = LLMPSONASOptimizer(
                cfg=make_cfg(crash_dir),
                proxy_evaluator=build_proxy_evaluator("param_count"),
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=crashing_llm,
            )
            with self.assertRaises(RuntimeError):
                crash_opt.run()

            ckpt_path = crash_dir / "checkpoint.json"
            trace_path = crash_dir / "llm_traces.jsonl"
            self.assertTrue(ckpt_path.is_file())
            self.assertFalse((crash_dir / "search_result.json").is_file())
            ckpt_raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
            self.assertEqual(ckpt_raw["status"], "in_progress")
            self.assertEqual(ckpt_raw["completed_iterations"], 1)
            self.assertEqual(ckpt_raw["active_iteration"], 2)
            self.assertGreater(len(ckpt_raw["iter_state"]["processed_particle_ids"]), 0)
            self.assertLess(len(ckpt_raw["iter_state"]["processed_particle_ids"]), 6)
            self.assertNotIn("next_batch_idx", ckpt_raw["iter_state"])
            flushed_before_crash = len(trace_path.read_text(encoding="utf-8").splitlines())
            self.assertEqual(flushed_before_crash, fail_call_idx - 1)

            # 3. Resume from checkpoint in a brand-new optimizer instance
            resumed_llm = FaultInjectedMockLLMClient(seed=99999, fail_on_call=None)
            resumed_bench = MockNASBench201Evaluator(dataset="cifar10")
            resumed_opt = LLMPSONASOptimizer(
                cfg=make_cfg(crash_dir),
                proxy_evaluator=build_proxy_evaluator("param_count"),
                benchmark_evaluator=resumed_bench,
                llm_client=resumed_llm,
            )
            resumed_res = resumed_opt.run(resume=True)

            # Resume only the remaining particles and iterations.
            phases = [t["phase"] for t in base_opt.llm_traces]
            self.assertGreaterEqual(phases.count("propose"), 24)
            self.assertEqual(resumed_llm.call_count, len(phases) - flushed_before_crash)
            self.assertEqual([t["phase"] for t in resumed_opt.llm_traces], phases)
            self.assertEqual([t["tool_rounds"] for t in resumed_opt.llm_traces],
                             [t["tool_rounds"] for t in base_opt.llm_traces])
            self.assertEqual(len(trace_path.read_text(encoding="utf-8").splitlines()), len(phases))
            self.assertEqual(
                self._strip_elapsed(resumed_res.to_dict()),
                self._strip_elapsed(base_res.to_dict()),
            )
            self.assertEqual(
                resumed_bench.queried_val_archive,
                base_opt.benchmark.queried_val_archive,
            )
            final_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            self.assertEqual(final_ckpt["status"], "completed")

    def test_resume_from_legacy_search_result_and_extend_iters_or_patience(self) -> None:
        import contextlib
        from main import main as cli_main

        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_dir = Path(tmpdir) / "legacy_c100"
            extended_dir = Path(tmpdir) / "extended_c100"

            # Run 2 iterations on cifar100, then delete checkpoint.json to simulate pre-existing logs
            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = cli_main(
                    [
                        "--mock",
                        "--proxy",
                        "param_count",
                        "--dataset",
                        "cifar100",
                        "--num-particles",
                        "4",
                        "--max-iters",
                        "2",
                        "--no-early-stop",
                        "--seed",
                        "55",
                        "--output-dir",
                        str(legacy_dir),
                    ]
                )
            self.assertEqual(rc1, 0)
            (legacy_dir / "checkpoint.json").unlink()
            self.assertFalse((legacy_dir / "checkpoint.json").exists())
            initial_trace_count = len(
                (legacy_dir / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()
            )
            self.assertGreaterEqual(initial_trace_count, 8)

            # Resume from legacy_dir (only search_result.json + llm_traces.jsonl) to max_iters=5
            # without repeating --dataset, --proxy, --num-particles, or --seed
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = cli_main(
                    [
                        "--resume",
                        str(legacy_dir),
                        "--max-iters",
                        "5",
                        "--output-dir",
                        str(extended_dir),
                    ]
                )
            self.assertEqual(rc2, 0)

            ext_payload = json.loads(
                (extended_dir / "search_result.json").read_text(encoding="utf-8")
            )
            self.assertEqual(ext_payload["config"]["benchmark"]["dataset"], "cifar100")
            self.assertEqual(ext_payload["config"]["pso"]["seed"], 55)
            self.assertEqual(ext_payload["result"]["total_iterations_run"], 5)
            self.assertEqual(
                [h["iteration"] for h in ext_payload["result"]["history"]],
                [1, 2, 3, 4, 5],
            )
            self.assertGreaterEqual(
                len((extended_dir / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()),
                initial_trace_count + 12,
            )
            # Original directory remained untouched at 2 iterations
            orig_payload = json.loads(
                (legacy_dir / "search_result.json").read_text(encoding="utf-8")
            )
            self.assertEqual(orig_payload["result"]["total_iterations_run"], 2)

            # Early-stopped run: resuming with same patience executes 0 extra iterations;
            # resuming with larger patience continues cleanly
            es_dir = Path(tmpdir) / "early_stop_resume"
            es_cfg = ExperimentConfig(
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=20,
                    enable_early_stopping=True,
                    warmup_iters=2,
                    early_stop_patience=2,
                    max_true_queries=None,
                    seed=77,
                    output_dir=str(es_dir),
                ),
            )
            llm_es = ScriptedDuplicateLLM()
            opt_es = LLMPSONASOptimizer(
                cfg=es_cfg,
                proxy_evaluator=FlatProxyEvaluator(),
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=llm_es,
            )
            res_es1 = opt_es.run()
            self.assertEqual(res_es1.total_iterations_run, 4)  # 2 warmup + 2 patience

            # Resume with identical config -> 0 new LLM calls
            llm_noop = ScriptedDuplicateLLM()
            opt_noop = LLMPSONASOptimizer(
                cfg=es_cfg,
                proxy_evaluator=FlatProxyEvaluator(),
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=llm_noop,
            )
            res_noop = opt_noop.run(resume=True)
            self.assertEqual(len(llm_noop.prompts_seen), 0)
            self.assertEqual(res_noop.total_iterations_run, 4)

            # Resume with increased patience=4 -> runs iterations 5 and 6 (4*2 = 8 particle calls) then stops at 6
            es_cfg_more = ExperimentConfig(
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=4,
                    max_iters=20,
                    enable_early_stopping=True,
                    warmup_iters=2,
                    early_stop_patience=4,
                    max_true_queries=None,
                    seed=77,
                    output_dir=str(es_dir),
                ),
            )
            llm_more = ScriptedDuplicateLLM()
            proxy_more = FlatProxyEvaluator()
            proxy_more.calls = 10  # Ensure post-init candidates still score 10.0 < 100.0
            opt_more = LLMPSONASOptimizer(
                cfg=es_cfg_more,
                proxy_evaluator=proxy_more,
                benchmark_evaluator=MockNASBench201Evaluator(dataset="cifar10"),
                llm_client=llm_more,
            )
            res_more = opt_more.run(resume=True)
            self.assertEqual(len(llm_more.prompts_seen), 8)
            self.assertEqual(res_more.total_iterations_run, 6)

    def test_multi_seed_cli_resume_after_mid_seed_crash_and_seed_expansion(self) -> None:
        import contextlib
        from main import main as cli_main

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_dir = Path(tmpdir) / "multi_ref"
            res_dir = Path(tmpdir) / "multi_resume"

            base_cli_args = [
                "--mock",
                "--proxy",
                "param_count",
                "--num-particles",
                "4",
                "--max-iters",
                "3",
                "--warmup-iters",
                "1",
                "--patience",
                "2",
                "--seeds",
                "200-202",
            ]

            # Reference uninterrupted 3-seed run
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(base_cli_args + ["--output-dir", str(ref_dir)]),
                    0,
                )

            seed_200_calls = len(
                (ref_dir / "seed_200" / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()
            )
            seed_201_traces = [
                json.loads(line)
                for line in (ref_dir / "seed_201" / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            # Crash cleanly at a particle checkpoint boundary mid-way through Run 2 (seed=201, Iter 2 P1)
            seed_201_offset = next(
                idx for idx, rec in enumerate(seed_201_traces, start=1)
                if rec["iteration"] == 2 and rec["particle_id"] == 1 and rec["phase"] == "propose"
            )
            crash_target_call = seed_200_calls + seed_201_offset
            orig_generate = MockLLMClient.generate
            call_counter = {"n": 0}

            def flaky_generate(self_client, user_prompt: str, system_prompt=None, *, tools=None):
                call_counter["n"] += 1
                if call_counter["n"] == crash_target_call:
                    raise RuntimeError(f"Simulated mid-seed crash on call #{crash_target_call}")
                return orig_generate(self_client, user_prompt, system_prompt, tools=tools)

            with patch.object(MockLLMClient, "generate", flaky_generate):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        cli_main(base_cli_args + ["--output-dir", str(res_dir)])

            self.assertTrue((res_dir / "seed_200" / "search_result.json").is_file())
            self.assertTrue((res_dir / "seed_201" / "checkpoint.json").is_file())
            self.assertFalse((res_dir / "seed_201" / "search_result.json").is_file())
            self.assertFalse((res_dir / "seed_202").exists())

            # Resume multi-seed run passing ONLY `--resume <dir>` (auto-restoring planned_seeds & config)
            resumed_calls = {"n": 0}

            def counting_generate(self_client, user_prompt: str, system_prompt=None, *, tools=None):
                resumed_calls["n"] += 1
                return orig_generate(self_client, user_prompt, system_prompt, tools=tools)

            with patch.object(MockLLMClient, "generate", counting_generate):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli_main(["--resume", str(res_dir)]), 0)

            ref_total_traces = sum(
                len((ref_dir / f"seed_{s}" / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines())
                for s in (200, 201, 202)
            )
            self.assertEqual((crash_target_call - 1) + resumed_calls["n"], ref_total_traces)

            ref_sum = json.loads((ref_dir / "multi_seed_summary.json").read_text(encoding="utf-8"))
            res_sum = json.loads((res_dir / "multi_seed_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(res_sum["completed_seeds"], [200, 201, 202])
            for key in (
                "val_acc_mean",
                "val_acc_std",
                "test_acc_mean",
                "test_acc_std",
                "unique_queries_mean",
                "iterations_mean",
            ):
                self.assertEqual(res_sum["statistics"][key], ref_sum["statistics"][key])

            # Expand seed range to 200-203 with --resume: seeds 200-202 skipped, only seed 203 runs
            expand_calls = {"n": 0}

            def counting_expand(self_client, user_prompt: str, system_prompt=None, *, tools=None):
                expand_calls["n"] += 1
                return orig_generate(self_client, user_prompt, system_prompt, tools=tools)

            with patch.object(MockLLMClient, "generate", counting_expand):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        cli_main(["--resume", str(res_dir), "--seeds", "200-203"]),
                        0,
                    )
            seed_203_traces = len(
                (res_dir / "seed_203" / "llm_traces.jsonl").read_text(encoding="utf-8").splitlines()
            )
            self.assertEqual(expand_calls["n"], seed_203_traces)
            exp_sum = json.loads((res_dir / "multi_seed_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(exp_sum["completed_seeds"], [200, 201, 202, 203])

    def test_resume_validation_errors_and_resume_if_exists(self) -> None:
        import contextlib
        from main import main as cli_main

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_dir = Path(tmpdir) / "empty_run"
            # Strict --resume on missing/empty dir must raise FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                cli_main(["--mock", "--proxy", "param_count", "--output-dir", str(empty_dir), "--resume"])

            # --resume-if-exists on missing dir starts fresh cleanly
            with contextlib.redirect_stdout(io.StringIO()):
                rc_fresh = cli_main(
                    [
                        "--mock",
                        "--proxy",
                        "param_count",
                        "--num-particles",
                        "4",
                        "--max-iters",
                        "1",
                        "--output-dir",
                        str(empty_dir),
                        "--resume-if-exists",
                    ]
                )
            self.assertEqual(rc_fresh, 0)
            self.assertTrue((empty_dir / "search_result.json").is_file())

            # Dataset mismatch on resume must raise ValueError
            with self.assertRaises(ValueError):
                with contextlib.redirect_stdout(io.StringIO()):
                    cli_main(["--resume", str(empty_dir), "--dataset", "cifar100"])

            # Proxy mismatch on resume must raise ValueError
            with self.assertRaises(ValueError):
                with contextlib.redirect_stdout(io.StringIO()):
                    cli_main(["--resume", str(empty_dir), "--proxy", "zenscore"])


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current test interpreter")
class TestZenScorePyTorch(unittest.TestCase):
    def test_dead_convolutions_and_parallel_skips_do_not_inflate_score(self) -> None:
        from llm_pso_nas.search_space.network import InferCell

        zen = build_proxy_evaluator(
            "zenscore", resolution=16, init_channels=4, num_stack_cells=5,
            batch_size=4, repeat=2, device="cpu", deterministic_eval_seed=42,
        )
        n, s, c = "none", "skip_connect", "nor_conv_3x3"

        def score(*ops: str) -> float:
            return zen.evaluate(ops_to_arch_str(ops))

        direct = score(n, n, n, s, n, n)
        self.assertGreater(direct, zen.disconnected_score)
        # Dead ends reachable from the input and branches unreachable from the input.
        self.assertEqual(score(c, c, c, s, n, n), direct)
        self.assertEqual(score(n, n, c, s, c, c), direct)
        self.assertAlmostEqual(score(s, s, s, s, s, s), direct, delta=1e-3)
        # Parallel identity inputs to node 2 must be normalized before its outgoing BN.
        conv = score(n, s, n, n, n, c)
        self.assertAlmostEqual(score(s, s, s, n, n, c), conv, delta=1e-3)
        self.assertGreater(conv, direct)
        self.assertLess(score(s, s, s, s, s, c), score(c, c, c, c, c, c))

        # The benchmark network itself still sums all four paths.
        cell = InferCell((s,) * 6, 4, 4)
        x = torch.ones(1, 4, 2, 2)
        self.assertTrue(torch.equal(cell(x), 4 * x))

    def test_resume_refreshes_legacy_zen_scores_without_new_queries(self) -> None:
        def make_zen():
            return build_proxy_evaluator(
                "zenscore", resolution=16, init_channels=2, num_stack_cells=1,
                batch_size=2, repeat=1, device="cpu",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(pso=PSOConfig(
                num_particles=2, max_iters=1, output_dir=tmpdir, avoid_disconnected=True,
            ))
            original = LLMPSONASOptimizer(cfg, make_zen(), MockNASBench201Evaluator(), MockLLMClient())
            baseline = original.run()
            for filename in ("checkpoint.json", "search_result.json"):
                path = Path(tmpdir) / filename
                saved = json.loads(path.read_text())
                self.assertEqual(saved.pop("proxy_score_version"), 2)
                for key in ("evaluated_proxy_archive", "proxy_cache"):
                    if key in saved:
                        saved[key] = dict.fromkeys(saved[key], 9999.0)
                if "particles" in saved:
                    saved["particles"][0]["pbest"]["proxy_score"] = 9999.0
                    saved["gbest"]["proxy_score"] = 9999.0
                legacy = Path(tmpdir) / ("old_" + filename)
                legacy.write_text(json.dumps(saved))
                resumed = LLMPSONASOptimizer(cfg, make_zen(), MockNASBench201Evaluator(), MockLLMClient())
                result = resumed.run(resume_from=legacy)
                self.assertEqual(resumed.evaluated_proxy_archive, original.evaluated_proxy_archive)
                self.assertEqual(result.gbest_snapshot, baseline.gbest_snapshot)
                self.assertEqual(result.final_particles, baseline.final_particles)
                self.assertEqual(resumed.benchmark.total_val_query_calls, baseline.total_unique_true_queries)
            again = LLMPSONASOptimizer(cfg, make_zen(), MockNASBench201Evaluator(), MockLLMClient())
            again.run(resume=True)
            self.assertEqual(again.proxy.num_evaluations, 0)

    def test_zenscore_connected_vs_disconnected(self) -> None:
        zen = build_proxy_evaluator(
            "zenscore",
            resolution=32,
            num_classes=10,
            batch_size=4,
            repeat=2,
            device="cpu",
            deterministic_eval_seed=42,
        )
        disconnected = "|none~0|+|none~0|none~1|+|none~0|none~1|none~2|"
        rich_arch = (
            "|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+"
            "|skip_connect~0|nor_conv_1x1~1|nor_conv_3x3~2|"
        )
        light_arch = (
            "|skip_connect~0|+|none~0|skip_connect~1|+|skip_connect~0|none~1|none~2|"
        )

        s_disc = zen.evaluate(disconnected)
        s_rich = zen.evaluate(rich_arch)
        s_light = zen.evaluate(light_arch)

        self.assertEqual(s_disc, -1e9)
        self.assertGreater(s_rich, s_light)
        # Deterministic with cache cleared
        zen.clear_cache()
        self.assertAlmostEqual(s_rich, zen.evaluate(rich_arch), places=5)


if __name__ == "__main__":
    unittest.main()
