"""Search strategies, cognitive deadlock prevention, pbest restoration and crowding."""

import json
import re
import tempfile
import unittest
from unittest.mock import patch

from llm_pso_nas.benchmark import MockNASBench201Evaluator
from llm_pso_nas.config import ExperimentConfig, PSOConfig
from llm_pso_nas.llm.client import LLMResponse, MockLLMClient
from llm_pso_nas.llm.prompt import ParticleProposal, build_pso_prompt, parse_llm_proposal
from llm_pso_nas.llm.relocation import RelocationKnowledgeBase
from llm_pso_nas.optimizer import LLMPSONASOptimizer
from llm_pso_nas.optimizer.llm_pso import IterationSummary
from llm_pso_nas.particle import ArchSnapshot, InertiaRecord, Particle
from llm_pso_nas.proxies import build_proxy_evaluator
from llm_pso_nas.search_space import NAS_BENCH_201_OPS, has_active_path, ops_to_arch_str


def cell(digits):
    return ops_to_arch_str([NAS_BENCH_201_OPS[int(i)] for i in digits])


def proposal(pid, strategy, arch, direction="Favor 3x3 input filters."):
    return {
        "particle_id": pid, "strategy": strategy, "direction": direction,
        "reason": "Validation declined." if strategy == "cognitive" else "Explore more spatial paths.",
        "new_encoding": arch,
    }


def answer(*entries):
    return LLMResponse(json.dumps({"particles": entries}))


class TestStrategies(unittest.TestCase):
    def optimizer(self, n, iterations=2, **options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = ExperimentConfig(pso=PSOConfig(
            output_dir=tmp.name, num_particles=n, max_iters=iterations, **options,
        ))
        return LLMPSONASOptimizer(
            cfg, build_proxy_evaluator("param_count"), MockNASBench201Evaluator(), MockLLMClient(),
        )

    def test_explicit_strategy_direction_pbest_adoption_and_current_eq_pbest_ban(self):
        curr, best = cell("111111"), cell("331111")
        p = Particle(0, ArchSnapshot(curr, 1), ArchSnapshot(best, 2, 90))
        valid = proposal(0, "cognitive", cell("311211"))
        for entry in (
            {k: v for k, v in valid.items() if k != "strategy"},
            dict(valid, strategy="inertia+social"), dict(valid, direction=""),
            dict(valid, new_encoding=cell("211111")),
        ):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                parse_llm_proposal(answer(entry).content, p)
        move = parse_llm_proposal(answer(valid).content, p)
        self.assertFalse(move.restores(p))
        self.assertEqual(move.strategy, "cognitive")

        # Exact pbest restoration requires current != pbest
        full_restore = parse_llm_proposal(answer(proposal(0, "cognitive", best)).content, p)
        self.assertTrue(full_restore.restores(p))

        # When current == pbest, cognitive is disabled in prompt AND rejected in validator & restores()
        at_best = Particle(0, ArchSnapshot(best, 2, 90), ArchSnapshot(best, 2, 90))
        prompt_at_best = build_pso_prompt(at_best, at_best.pbest)
        self.assertIn("Allowed strategies: inertia, social.", prompt_at_best)
        self.assertIn("Cognitive disabled (`current == pbest`)", prompt_at_best)
        self.assertFalse(
            ParticleProposal(0, best, "noop", strategy="cognitive", direction="stay").restores(at_best)
        )
        with self.assertRaisesRegex(ValueError, "current == pbest"):
            parse_llm_proposal(answer(proposal(0, "cognitive", best)).content, at_best)
        with self.assertRaisesRegex(ValueError, "current == pbest"):
            parse_llm_proposal(answer(proposal(0, "cognitive", curr)).content, at_best)

    def test_social_claim_requires_samples_from_each_available_group(self):
        opt = self.optimizer(4)
        opt._initialize_swarm()
        p = opt.particles[0]
        candidate = cell("123321")
        self.assertNotIn(candidate, opt.benchmark.queried_val_archive)
        reads = []

        def reply(user_prompt, tools):
            reads.append(user_prompt)
            # First attempt only reads high_count=1, low_count=0 (missing low group);
            # second attempt reads low_count=1 so social evidence is complete.
            if len(reads) == 1:
                tools.knowledge.execute("query_social", json.dumps({
                    "particle_id": p.particle_id, "high_count": 1, "low_count": 0, "order": "nearest",
                }))
            else:
                tools.knowledge.execute("query_social", json.dumps({
                    "particle_id": p.particle_id, "high_count": 0, "low_count": 1, "order": "nearest",
                }))
            return answer(proposal(p.particle_id, "social", candidate))

        with patch.object(opt.llm, "generate", side_effect=reply):
            move = opt._request_particle_proposal(p, 1)
        self.assertEqual(len(reads), 2)
        self.assertIn("query_social results", reads[-1])
        self.assertEqual(move.strategy, "social")
        self.assertEqual(opt.benchmark.total_val_query_calls, 4)

    def test_cognitive_recovery_passes_old_current_and_forward_direction_to_after_restore(self):
        start, peer, low, other = map(cell, ("111111", "444444", "331111", "244444"))
        follow, other2, partial = map(cell, ("131211", "224444", "131111"))
        restore_dir = (
            "Lock in pbest operator on 0->1 (replacing it degraded validation), "
            "and depart from pbest next by adjusting mid/late convolutional branches."
        )
        for full in (True, False):
            with self.subTest(full=full):
                opt = self.optimizer(2)
                target = start if full else partial
                replies = [
                    # Iteration 1: P0 -> low, P1 -> other
                    answer(proposal(0, "inertia", low)),
                    answer(proposal(1, "inertia", other)),
                    # Iteration 2: P0 -> cognitive (full restore or partial)
                    answer(proposal(0, "cognitive", target, direction=restore_dir)),
                ]
                if full:
                    # Immediate follow-up `after_restore` for P0 before P1 runs
                    replies.append(answer(proposal(0, "inertia", follow, direction="Favor 3x3 input filters.")))
                replies.append(answer(proposal(1, "inertia", other2)))

                with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[start, peer]), \
                     patch.object(opt.llm, "generate", side_effect=replies) as generate, \
                     patch.object(opt.proxy, "evaluate", side_effect=[1, 1, 2, 2, 3, 3]) as evaluate, \
                     patch.object(opt.benchmark, "_query_validation_impl", side_effect=[90, 89, 60, 65, 91, 66]):
                    result = opt.run()
                self.assertEqual(evaluate.call_count, 6)
                self.assertEqual(opt.benchmark.total_val_query_calls, 6)
                self.assertEqual(result.history[-1].num_dedup_mutations_this_iter, 0)
                self.assertEqual(result.history[-1].strategy_counts, {
                    "inertia": 1 + int(full), "cognitive": 1, "social": 0, "fallback": 0,
                })
                self.assertEqual(generate.call_count, 4 + int(full))
                particle = result.final_particles[0]
                self.assertEqual(particle.current.arch_str, follow if full else partial)
                self.assertEqual(particle.inertia.prev_arch, start if full else low)
                self.assertEqual(particle.inertia.restored_from_arch, low if full else None)
                self.assertEqual(Particle.from_dict(particle.to_dict()), particle)
                self.assertEqual(result.gbest_snapshot.arch_str, particle.current.arch_str)
                if full:
                    after_trace = next(t for t in opt.llm_traces if t["phase"] == "after_restore")
                    self.assertEqual(after_trace["particle_id"], 0)
                    self.assertIn(f"**Current Encoding**: `{start}`", after_trace["prompt"])
                    self.assertIn(f"Previous Original Encoding: `{low}`", after_trace["prompt"])
                    self.assertIn(f"Macro direction: {restore_dir}", after_trace["prompt"])
                    self.assertIn("Allowed strategies: inertia, social.", after_trace["prompt"])
                    self.assertNotIn("### Particle ID: 1", after_trace["prompt"])
                # Next round particle improved pbest (`current == pbest`), so cognitive is disabled!
                next_prompt = build_pso_prompt(particle, result.gbest_snapshot, iteration=3)
                expected_dir = "Favor 3x3 input filters." if full else restore_dir
                self.assertIn(f"Macro direction: {expected_dir}", next_prompt)
                self.assertIn("Actual 3x3 conv count: " + ("0 -> 1" if full else "2 -> 1"), next_prompt)
                self.assertIn("Allowed strategies: inertia, social.", next_prompt)
                self.assertIn("Output operators", next_prompt)

    def test_second_restoration_never_recurses_and_at_pbest_rejects_cognitive(self):
        # 1. When current == pbest at start, choosing cognitive is rejected on both attempts -> fallback
        start, low = cell("111111"), cell("331111")
        opt = self.optimizer(1, iterations=1)
        bad_cog = answer(proposal(0, "cognitive", start))
        with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[start]), \
             patch.object(opt.llm, "generate", side_effect=[bad_cog, bad_cog]) as generate:
            result = opt.run()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result.history[0].strategy_counts["fallback"], 1)
        self.assertNotEqual(result.final_particles[0].current.arch_str, start)

        # 2. When current != pbest restores pbest in iter 2, `after_restore` rejects cognitive and never recurses
        opt2 = self.optimizer(1, iterations=2)
        with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[start]), \
             patch.object(opt2.proxy, "evaluate", side_effect=[10, 1, 1]), \
             patch.object(opt2.benchmark, "_query_validation_impl", side_effect=[90, 60]), \
             patch.object(opt2.llm, "generate", side_effect=[
                 answer(proposal(0, "inertia", low)),
                 bad_cog,  # Iter 2 propose: valid exact restore from `low` -> `start`
                 bad_cog,  # Iter 2 after_restore attempt 1: rejected (`After restoration...`)
                 bad_cog,  # Iter 2 after_restore attempt 2: rejected -> fallback mutation
             ]) as gen2:
            res2 = opt2.run()
        self.assertEqual(gen2.call_count, 4)
        self.assertEqual(res2.history[-1].strategy_counts, {
            "inertia": 0, "cognitive": 1, "social": 0, "fallback": 1,
        })
        self.assertNotEqual(res2.final_particles[0].current.arch_str, start)

    def crowded_run(self, score, limit):
        opt = self.optimizer(4, iterations=1, crowding_capacity=2, crowding_radius=1,
                             max_true_queries=limit)
        initial = list(map(cell, ("333333", "444444", "222222", "443322")))
        current = list(map(cell, ("111111", "211111", "311111", "411111")))
        generate = opt.llm.generate

        def choose(user_prompt, tools):
            if user_prompt.startswith("Relocate particle"):
                return generate(user_prompt, tools=tools)
            pid = int(re.search(r"### Particle ID:\s*(\d+)", user_prompt)[1])
            return answer(proposal(pid, "inertia", current[pid]))

        with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=initial), \
             patch.object(opt.llm, "generate", side_effect=choose), \
             patch.object(opt.proxy, "evaluate", side_effect=[100] * 4 + [1] * 4 + [score] * 2), \
             patch.object(opt.benchmark, "_query_validation_impl", side_effect=[90, 80, 70, 60, 95, 96]), \
             patch.object(opt, "_decide_true_query", wraps=opt._decide_true_query) as gate, \
             patch.object(opt.rng, "choices", wraps=opt.rng.choices) as roulette:
            result = opt.run()
        summary = result.history[0]
        self.assertEqual(IterationSummary.from_dict(vars(summary)), summary)
        self.assertEqual(roulette.call_count, len(summary.replacements))
        self.assertEqual(gate.call_count, 4 + len(summary.replacements))
        self.assertEqual(summary.strategy_counts["inertia"], 4)
        self.assertEqual(roulette.call_args_list[0].kwargs["weights"], [2] * 4)
        return opt, result, initial, current

    def test_roulette_resets_current_preserves_pbest_and_clears_direction(self):
        opt, result, initial, current = self.crowded_run(score=1, limit=10)
        records = result.history[0].replacements
        self.assertEqual(len(records), 2)
        traces = [t for t in opt.llm_traces if t["phase"] == "relocate"]
        self.assertEqual(len(traces), 2)
        for i, (trace, record) in enumerate(zip(traces, records)):
            calls = [c for r in trace["tool_rounds"] for c in r["calls"]]
            self.assertEqual({c["name"] for c in calls}, {
                "query_distribution", "query_social", "find_unexplored", "check_encodings",
            })
            dist = next(c["result"] for c in calls if c["name"] == "query_distribution")
            self.assertEqual(dist["visited"], 8 + i)
            self.assertEqual(dist["validated"], 4)
            self.assertEqual(trace["particle_id"], record["particle_id"])
            self.assertEqual(record["strategy"], "social")
            self.assertGreater(record["nearest_visited_distance"], opt.cfg.pso.crowding_radius)
            self.assertEqual(json.loads(trace["response_content"])["particles"][0]["new_encoding"],
                             record["current"])
        chosen = {r["particle_id"] for r in records}
        self.assertEqual(len(chosen), 2)
        self.assertEqual(opt.benchmark.total_val_query_calls, 4)
        self.assertEqual(result.history[0].num_true_queries_this_iter, 0)
        for i, p in enumerate(result.final_particles):
            self.assertEqual(p.pbest.arch_str, initial[i])
            self.assertIsNone(p.current.true_val_acc)
            if i in chosen:
                self.assertIsNone(p.inertia)
                self.assertNotIn(p.current.arch_str, initial + current)
                self.assertIn(p.current.arch_str, opt.proxy_only_archive)
                self.assertTrue(has_active_path(p.current.arch_str))
            else:
                self.assertEqual(p.current.arch_str, current[i])
                self.assertIsNotNone(p.inertia)
        self.assertEqual(self.crowded_run(1, 10)[1].history[0].replacements, records)

    def test_replacement_can_improve_bests_but_must_stop_at_budget(self):
        opt, result, _, _ = self.crowded_run(score=110, limit=5)
        summary = result.history[0]
        self.assertEqual(len(summary.replacements), 1)
        record = summary.replacements[0]
        self.assertTrue(record["queried"])
        self.assertTrue(record["pbest_updated"])
        self.assertEqual(summary.num_true_queries_this_iter, 1)
        self.assertEqual(summary.num_pbest_updates_this_iter, 1)
        self.assertEqual(opt.benchmark.total_val_query_calls, 5)
        self.assertEqual(result.gbest_snapshot.arch_str, record["current"])
        self.assertEqual(result.gbest_snapshot.true_val_acc, 95)

    def test_overlapping_neighborhoods_weight_shared_members_and_skip_distant_ones(self):
        opt = self.optimizer(6, crowding_capacity=2)
        opt._initialize_swarm()
        # Two three-member cliques share the central particle. The fifth peer is far away.
        for p, digits in zip(opt.particles, ("111111", "211111", "311111", "121111", "131111", "444444")):
            p.current = ArchSnapshot(cell(digits), 1.0)
        with patch.object(opt.rng, "choices", wraps=opt.rng.choices) as draw:
            records = opt._relieve_crowding()
        # The central neighborhood has excess 3, and the two cliques have excess 1 each.
        self.assertEqual(draw.call_args_list[0].kwargs["weights"], [5, 4, 4, 4, 4, 0])
        self.assertEqual(len(records), 3)
        self.assertNotIn(5, {r["particle_id"] for r in records})

    def test_recovery_can_use_social_tools_from_the_restored_current(self):
        opt = self.optimizer(4)
        opt._initialize_swarm()
        p = opt.particles[1]  # pid=1 + iter=1 -> odd -> MockLLMClient selects `inertia` unless pid=0 + iter=1 -> odd!
        p = opt.particles[0]
        restored = p.pbest.arch_str
        move = opt._request_particle_proposal(p, 1, max_parse_attempts=1, after_restore=True)
        trace = opt.llm_traces[-1]
        self.assertEqual(move.strategy, "social")
        self.assertIn("Allowed strategies: inertia, social.", trace["prompt"])
        self.assertIn("None (direction reset).", trace["prompt"])
        calls = [c for turn in trace["tool_rounds"] for c in turn["calls"]]
        self.assertIn("check_encodings", [c["name"] for c in calls])
        rows = next(c["result"] for c in calls if c["name"] == "query_social")
        self.assertTrue(rows["high"] and rows["low"])
        self.assertNotIn(restored, [row["encoding"] for row in rows["high"] + rows["low"]])
        self.assertEqual(opt.benchmark.total_val_query_calls, 4)

    def relocation_fixture(self):
        opt = self.optimizer(2, crowding_capacity=1)
        # The proxy-only cell and both measured cells are outside the swarm.
        opt.benchmark.queried_val_archive = {cell("333333"): 90., cell("444444"): 50.}
        opt.evaluated_proxy_archive = {
            cell("111111"): 2., cell("211111"): 3., cell("222222"): 999.,
            cell("333333"): 1., cell("444444"): 200.,
        }
        opt.gbest = ArchSnapshot(cell("333333"), 1., 90.)
        opt.particles = [
            Particle(i, ArchSnapshot(cell(a), i + 2.), opt.gbest)
            for i, a in enumerate(("111111", "211111"))
        ]
        return opt

    def test_distribution_unexplored_tools_and_exact_history_exclusion(self):
        opt = self.relocation_fixture()
        kb = RelocationKnowledgeBase(
            opt.benchmark.queried_val_archive, opt.evaluated_proxy_archive, opt.particles,
            opt.particles[0], opt.gbest, 2, opt._passes_proxy_gate_threshold, 1,
        )

        def call(name, **kwargs):
            return kb.execute(name, json.dumps(dict(particle_id=0, **kwargs)))

        self.assertIn("error", kb.execute("query_distribution", '{"particle_id":1}'))
        self.assertFalse(kb.distribution_read)
        dist = call("query_distribution")
        self.assertEqual(dist["neighbors_including_self"], {0: 2, 1: 2})
        self.assertEqual((dist["visited"], dist["validated"]), (5, 2))
        stats = dist["edge_statistics"]["0->1"]
        self.assertEqual(stats["nor_conv_3x3"]["mean_val_pct"], 90.)
        self.assertEqual(stats["nor_conv_3x3"]["lift_pp"], 5.)
        self.assertEqual(stats["nor_conv_1x1"]["swarm"], 1)
        self.assertIsNone(stats["nor_conv_1x1"]["mean_val_pct"])
        drafts = list(map(cell, ("333333", "222222", "333332", "222223", "111112", "000000", "314213")))
        checks = call("check_encodings", encodings=drafts)["checks"]
        self.assertEqual([c["reason"] for c in checks], [
            "already_queried", "already_proxy_evaluated", "occupied_neighborhood",
            "occupied_neighborhood", "occupied_neighborhood", "disconnected", None,
        ])
        for count in (True, 0, 9):
            self.assertIn("error", call("find_unexplored", edge="0->1", operator="any", count=count))
        entries = call("find_unexplored", edge="0->1", operator="nor_conv_3x3", count=4)["candidates"]
        self.assertEqual(len(entries), 4)
        for entry in entries:
            self.assertGreater(entry["nearest_visited_distance"], 1)
            self.assertTrue(entry["encoding"].startswith("|nor_conv_3x3~0|"))
            self.assertTrue(has_active_path(entry["encoding"]))
        self.assertEqual((opt.proxy.num_evaluations, opt.benchmark.total_val_query_calls), (0, 0))

    def test_model_can_design_its_own_region_and_repair_without_random_sampling(self):
        opt = self.relocation_fixture()
        invalid, fresh = cell("222223"), cell("314213")
        steps = []

        def turn(messages, options):
            steps.append(messages)
            schema = next(t["function"] for t in options["tools"] if t["function"]["name"] == "query_distribution")
            pid = schema["parameters"]["properties"]["particle_id"]["enum"][0]

            def tool(name, **kwargs):
                return {
                    "id": name, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(dict(particle_id=pid, **kwargs))},
                }

            if len(steps) == 1:
                template = json.loads(messages[0]["content"].splitlines()[-1])["particles"][0]
                self.assertEqual((template["particle_id"], template["strategy"]), (pid, "social"))
                self.assertNotIn(cell("444444"), messages[0]["content"])
                self.assertNotIn(fresh, messages[0]["content"])
                return LLMResponse("", tool_calls=[
                    tool("query_distribution"),
                    tool("query_social", high_count=1, low_count=1, order="performance"),
                ])
            if len(steps) == 2:
                return answer(proposal(pid, "social", invalid))
            if len(steps) == 3:
                self.assertIn("occupied_neighborhood", messages[-1]["content"])
                return LLMResponse("", tool_calls=[tool("check_encodings", encodings=[fresh])])
            self.assertFalse(json.loads(messages[-1]["content"])["checks"][0]["blocked"])
            return answer(proposal(pid, "social", fresh))

        with patch.object(opt.llm, "_mock_turn", side_effect=turn), \
             patch.object(opt.proxy, "evaluate", return_value=0.) as evaluate, \
             patch("llm_pso_nas.optimizer.llm_pso.sample_random_arch", side_effect=AssertionError):
            choices = opt._relieve_crowding()
        self.assertEqual(len(steps), 4)
        self.assertEqual(len(choices), 1)
        self.assertEqual(choices[0]["current"], fresh)
        self.assertNotIn(invalid, opt.evaluated_proxy_archive)
        evaluate.assert_called_once_with(fresh)
        self.assertEqual([t["attempt"] for t in opt.llm_traces], [1, 2])

    def test_no_tool_evidence_no_random_replacement_and_bounded_retry(self):
        opt = self.relocation_fixture()
        before = [p.to_dict() for p in opt.particles]
        direct = answer(*(proposal(i, "social", cell("314213")) for i in (0, 1)))
        with patch.object(opt.llm, "generate", return_value=direct) as generate:
            self.assertEqual(opt._relieve_crowding(), [])
            self.assertEqual(generate.call_count, 4)
        self.assertEqual([p.to_dict() for p in opt.particles], before)
        self.assertEqual((opt.proxy.num_evaluations, opt.benchmark.total_val_query_calls), (0, 0))

    def test_no_calls_when_tools_disabled_or_no_empty_neighborhood(self):
        opt = self.relocation_fixture()
        with patch.object(opt.llm, "generate", side_effect=AssertionError):
            opt.cfg.pso.social_max_per_group = 0
            self.assertEqual(opt._relieve_crowding(), [])
            opt.cfg.pso.social_max_per_group = 2
            opt.cfg.pso.crowding_radius = 5
            # Every possible first operator has been evaluated. No cell can be 6 edges away.
            opt.evaluated_proxy_archive[cell("011111")] = 1.
            self.assertEqual(opt._relieve_crowding(), [])
        self.assertEqual(opt.proxy.num_evaluations, 0)

    def test_configuration_and_legacy_state(self):
        from main import parse_args
        args = parse_args(["--crowding-radius", "2", "--crowding-capacity", "0"])
        self.assertEqual((args.crowding_radius, args.crowding_capacity), (2, 0))
        self.assertFalse(hasattr(args, "llm_batch_size"))
        self.assertFalse(hasattr(args, "gbest_update_mode"))
        for options in ({"crowding_radius": 6}, {"crowding_capacity": -1}):
            with self.assertRaises(ValueError):
                PSOConfig(**options)
        arch = cell("111111")
        old = InertiaRecord.from_dict(dict(
            prev_arch=arch, prev_proxy_score=1, new_arch=arch, new_proxy_score=2, modification_reason="",
        ))
        self.assertEqual(old.direction, "")
        self.assertIsNone(old.restored_from_arch)


if __name__ == "__main__":
    unittest.main()
