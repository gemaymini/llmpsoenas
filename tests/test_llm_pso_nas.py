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
from llm_pso_nas.llm.prompt import build_pso_batch_prompt, parse_llm_batch_proposals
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
        self.assertEqual(len(mut_diffs), 1)  # Minimal 1-hop mutation when neighbors are free


class TestLLMClientAndPrompt(unittest.TestCase):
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
            captured_req["url"] = req.full_url
            captured_req["headers"] = dict(req.header_items())
            captured_req["json"] = json.loads(req.data.decode("utf-8"))
            return DummyHTTPResponse()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client.generate("hello")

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

    def generate(self, user_prompt: str, system_prompt=None) -> LLMResponse:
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
                    "new_encoding": dup_arch,
                    "reason": long_explanation,
                }
            )
        return LLMResponse(content=json.dumps({"particles": items}, ensure_ascii=False))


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
    def test_dedup_splicing_and_prompt_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                proxy=ProxyConfig(proxy_name="param_count"),
                benchmark=BenchmarkConfig(backend="mock", dataset="cifar10"),
                pso=PSOConfig(
                    num_particles=4,
                    llm_batch_size=2,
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

            for p_text in scripted_llm.prompts_seen:
                self.assertIsNone(
                    re.search(r"[\u4e00-\u9fff]", p_text),
                    msg="Found unexpected non-English CJK characters in generated prompt!",
                )
                for heading in (
                    "## 1. Role Definition",
                    "## 2. Search Space Definition (NAS-Bench-201)",
                    "## 3. Chain-of-Thought Workflow",
                    "## 4. Output Format Constraints",
                    "## 5. Particle Mini-Batch [Particle Encoding, Inertia, Cognitive, Social]",
                    "## 6. Task",
                ):
                    self.assertIn(heading, p_text)

            # First round prompts must have empty inertia
            self.assertIn(
                "initial generation particle; no modification log from a previous iteration",
                scripted_llm.prompts_seen[0],
            )

            # Second round prompts must contain spliced deduplication log AND untruncated LLM reason
            round2_prompt = scripted_llm.prompts_seen[2]
            self.assertIn(
                "Complete and untruncated architectural modification rationale",
                round2_prompt,
            )
            self.assertIn("[System Deduplication Random Mutation Note]", round2_prompt)

            # Verify inertia encoding consistency on all particles
            for particle in result.final_particles:
                self.assertIsNotNone(particle.inertia)
                assert particle.inertia is not None
                self.assertEqual(particle.inertia.new_arch, particle.current.arch_str)
                self.assertTrue(particle.inertia.was_dedup_mutated)

            # Verify output artifact written
            self.assertTrue((Path(tmpdir) / "search_result.json").exists())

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
                    llm_batch_size=4,
                    max_iters=20,
                    enable_early_stopping=True,
                    warmup_iters=3,
                    early_stop_patience=2,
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
                    llm_batch_size=2,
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
                    llm_batch_size=2,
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
                "--llm-batch-size",
                "2",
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
            self.assertEqual(
                multi_102["queried_val_archive"],
                standalone_102["queried_val_archive"],
            )


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current test interpreter")
class TestZenScorePyTorch(unittest.TestCase):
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
