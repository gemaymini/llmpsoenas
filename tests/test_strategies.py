"""Search strategies, one-step recovery and crowding under the existing query gate."""

import json
import tempfile
import unittest
from unittest.mock import patch

from llm_pso_nas.benchmark import MockNASBench201Evaluator
from llm_pso_nas.config import ExperimentConfig, PSOConfig
from llm_pso_nas.llm.client import LLMResponse, MockLLMClient
from llm_pso_nas.llm.prompt import build_pso_batch_prompt, parse_llm_batch_proposals
from llm_pso_nas.llm.relocation import RelocationKnowledgeBase
from llm_pso_nas.optimizer import LLMPSONASOptimizer
from llm_pso_nas.optimizer.llm_pso import IterationSummary
from llm_pso_nas.particle import ArchSnapshot, InertiaRecord, Particle
from llm_pso_nas.proxies import build_proxy_evaluator
from llm_pso_nas.search_space import NAS_BENCH_201_OPS, has_active_path, ops_to_arch_str


def cell(digits):
    return ops_to_arch_str([NAS_BENCH_201_OPS[int(i)] for i in digits])


def proposal(pid, strategy, arch):
    return {
        "particle_id": pid, "strategy": strategy, "direction": "Favor 3x3 input filters.",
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
            output_dir=tmp.name, num_particles=n, llm_batch_size=n, max_iters=iterations, **options,
        ))
        return LLMPSONASOptimizer(
            cfg, build_proxy_evaluator("param_count"), MockNASBench201Evaluator(), MockLLMClient(),
        )

    def test_explicit_strategy_and_direction_and_real_pbest_adoption(self):
        curr, best = cell("111111"), cell("331111")
        p = Particle(0, ArchSnapshot(curr, 1), ArchSnapshot(best, 2, 90))
        valid = proposal(0, "cognitive", cell("311211"))
        for entry in (
            {k: v for k, v in valid.items() if k != "strategy"},
            dict(valid, strategy="inertia+social"), dict(valid, direction=""),
            dict(valid, new_encoding=cell("211111")),
        ):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                parse_llm_batch_proposals(answer(entry).content, [p])
        move = parse_llm_batch_proposals(answer(valid).content, [p])[0]
        self.assertFalse(move.restores(p))
        self.assertEqual(move.strategy, "cognitive")

    def test_social_claim_requires_samples_for_the_same_particle(self):
        opt = self.optimizer(4)
        opt._initialize_swarm()
        p, other = opt.particles[:2]
        candidate = cell("123321")
        self.assertNotIn(candidate, opt.benchmark.queried_val_archive)
        reads = []

        def reply(user_prompt, tools):
            reads.append(user_prompt)
            pid = other.particle_id if len(reads) == 1 else p.particle_id
            tools.knowledge.execute("query_social", json.dumps({
                "particle_id": pid, "high_count": 1, "low_count": 1, "order": "nearest",
            }))
            return answer(proposal(0, "social", candidate), proposal(1, "inertia", cell("123123")))

        with patch.object(opt.llm, "generate", side_effect=reply):
            moves = opt._request_batch_proposals([p, other], 1, 0)
        self.assertEqual(len(reads), 2)
        self.assertIn("query_social results", reads[-1])
        self.assertEqual(moves[0].strategy, "social")
        self.assertEqual(opt.benchmark.total_val_query_calls, 4)

    def test_cognitive_recovery_is_direct_without_after_restore_search(self):
        start, peer, low, other = map(cell, ("111111", "444444", "331111", "244444"))
        other2, partial = map(cell, ("224444", "131111"))
        for full in (True, False):
            with self.subTest(full=full):
                opt = self.optimizer(2, crowding_capacity=0)
                target = start if full else partial
                restore_dir = (
                    "Preserve pbest input skip connections that prevented validation drop, "
                    "and explore output conv refinements from pbest next round."
                )
                p0_iter2 = dict(
                    proposal(0, "cognitive", target),
                    direction=restore_dir if full else "Favor 3x3 input filters.",
                )
                replies = [
                    answer(proposal(0, "inertia", low), proposal(1, "inertia", other)),
                    answer(p0_iter2, proposal(1, "inertia", other2)),
                ]
                proxy_vals = [1, 1, 2, 2, 3] if full else [1, 1, 2, 2, 3, 3]
                val_vals = [90, 89, 60, 65, 66] if full else [90, 89, 60, 65, 91, 66]
                with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[start, peer]), \
                     patch.object(opt.llm, "generate", side_effect=replies) as generate, \
                     patch.object(opt.proxy, "evaluate", side_effect=proxy_vals) as evaluate, \
                     patch.object(opt.benchmark, "_query_validation_impl", side_effect=val_vals):
                    result = opt.run()
                # Exact pbest restore makes NO extra `after_restore` LLM call and consumes 0 new evaluations/queries!
                self.assertEqual(generate.call_count, 2)
                self.assertEqual([t["phase"] for t in opt.llm_traces], ["propose", "propose"])
                self.assertEqual(evaluate.call_count, 5 if full else 6)
                self.assertEqual(opt.benchmark.total_val_query_calls, 5 if full else 6)
                self.assertEqual(result.history[-1].num_dedup_mutations_this_iter, 0)
                self.assertEqual(result.history[-1].strategy_counts, {
                    "inertia": 1, "cognitive": 1, "social": 0, "fallback": 0,
                })
                particle = result.final_particles[0]
                self.assertEqual(particle.current.arch_str, start if full else partial)
                self.assertEqual(particle.inertia.prev_arch, low)
                self.assertEqual(particle.inertia.new_arch, start if full else partial)
                self.assertEqual(particle.inertia.restored_from_arch, low if full else None)
                self.assertEqual(Particle.from_dict(particle.to_dict()), particle)
                prompt = build_pso_batch_prompt([particle], result.gbest_snapshot)
                if full:
                    self.assertIn(f"Macro direction: {restore_dir}", prompt)
                    self.assertIn("Actual 3x3 conv count: 2 -> 0", prompt)
                    # Since current == pbest after exact restoration, cognitive MUST be disabled next round!
                    self.assertIn("Allowed strategies: inertia, social.", prompt)
                    self.assertIn("`cognitive` is forbidden for Particle 0 because current == pbest", prompt)
                    with self.assertRaisesRegex(ValueError, "forbidden for particle 0 because current == pbest"):
                        parse_llm_batch_proposals(answer(proposal(0, "cognitive", start)).content, [particle])
                else:
                    self.assertIn("Macro direction: Favor 3x3 input filters.", prompt)
                    self.assertIn("Actual 3x3 conv count: 2 -> 1", prompt)
                self.assertIn("Output operators", prompt)

    def test_second_restoration_never_recurses(self):
        start = cell("111111")
        opt = self.optimizer(1, iterations=1)
        twice = answer(proposal(0, "cognitive", start))
        with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=[start]), \
             patch.object(opt.llm, "generate", side_effect=[twice, twice]) as generate:
            result = opt.run()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result.history[0].strategy_counts["fallback"], 1)
        self.assertNotEqual(result.final_particles[0].current.arch_str, start)

    def crowded_run(self, score, limit, mode="per_batch", queries_per_iter=2):
        opt = self.optimizer(4, iterations=1, crowding_capacity=2, crowding_radius=1,
                             max_true_queries=limit, queries_per_iter=queries_per_iter,
                             query_diversity_weight=0.0, gbest_update_mode=mode)
        initial = list(map(cell, ("333333", "444444", "222222", "443322")))
        current = list(map(cell, ("111111", "211111", "311111", "411111")))
        moves = answer(*(proposal(i, "inertia", arch) for i, arch in enumerate(current)))
        generate = opt.llm.generate

        def choose(user_prompt, tools):
            if user_prompt.startswith("Relocate particle"):
                return generate(user_prompt, tools=tools)
            return moves

        with patch("llm_pso_nas.optimizer.llm_pso.sample_unique_population", return_value=initial), \
             patch.object(opt.llm, "generate", side_effect=choose), \
             patch.object(opt.proxy, "evaluate", side_effect=[100] * 4 + [10] * 4 + [score] * 2), \
             patch.object(opt.benchmark, "_query_validation_impl", side_effect=[90, 80, 70, 60, 95, 96]), \
             patch.object(opt, "_execute_iteration_quota_queries", wraps=opt._execute_iteration_quota_queries) as quota, \
             patch.object(opt.rng, "choices", wraps=opt.rng.choices) as roulette:
            result = opt.run()
        summary = result.history[0]
        self.assertEqual(IterationSummary.from_dict(vars(summary)), summary)
        self.assertEqual(roulette.call_count, len(summary.replacements))
        self.assertEqual(quota.call_count, 1)
        self.assertEqual(summary.strategy_counts["inertia"], 4)
        self.assertEqual(roulette.call_args_list[0].kwargs["weights"], [2] * 4)
        return opt, result, initial, current

    def test_roulette_resets_current_preserves_pbest_and_clears_direction(self):
        # With score=1 < 10 and queries_per_iter=0 (using limit=4 so 0 search queries remain after init),
        # relocated particles land in proxy_only_archive with inertia cleared.
        opt, result, initial, current = self.crowded_run(score=1, limit=10, queries_per_iter=2)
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
            self.assertEqual(trace["particle_ids"], [record["particle_id"]])
            self.assertEqual(record["strategy"], "social")
            self.assertGreater(record["nearest_visited_distance"], opt.cfg.pso.crowding_radius)
            self.assertEqual(json.loads(trace["response_content"])["particles"][0]["new_encoding"],
                             record["current"])
        chosen = {r["particle_id"] for r in records}
        self.assertEqual(len(chosen), 2)
        # Since relocated particles had proxy score 1 < 10 (non-relocated), Top-2 quota queried the 2 non-relocated cells
        self.assertEqual(opt.benchmark.total_val_query_calls, 6)
        self.assertEqual(result.history[0].num_true_queries_this_iter, 2)
        for i, p in enumerate(result.final_particles):
            if i in chosen:
                self.assertEqual(p.pbest.arch_str, initial[i])
                self.assertIsNone(p.current.true_val_acc)
                self.assertIsNone(p.inertia)
                self.assertNotIn(p.current.arch_str, initial + current)
                self.assertIn(p.current.arch_str, opt.proxy_only_archive)
                self.assertTrue(has_active_path(p.current.arch_str))
            else:
                self.assertEqual(p.current.arch_str, current[i])
                self.assertIsNotNone(p.inertia)
        self.assertEqual(self.crowded_run(1, 10, queries_per_iter=2)[1].history[0].replacements, records)

    def test_replacement_can_improve_bests_but_must_stop_at_budget(self):
        for mode in ("per_batch", "per_iteration"):
            opt, result, _, _ = self.crowded_run(score=110, limit=5, mode=mode, queries_per_iter=6)
            summary = result.history[0]
            self.assertEqual(len(summary.replacements), 2)
            queried_recs = [r for r in summary.replacements if r["queried"]]
            self.assertEqual(len(queried_recs), 1)
            record = queried_recs[0]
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
            records = opt._relieve_crowding([])
        # The central neighborhood has excess 3, and the two cliques have excess 1 each.
        self.assertEqual(draw.call_args_list[0].kwargs["weights"], [5, 4, 4, 4, 4, 0])
        self.assertEqual(len(records), 3)
        self.assertNotIn(5, {r["particle_id"] for r in records})

    def test_per_particle_validation_locks_valid_peer_and_retries_only_failed_particle(self):
        opt = self.optimizer(2)
        opt._initialize_swarm()
        p0, p1 = opt.particles
        valid_p0_arch = cell("123123")
        fixed_p1_arch = cell("321321")
        self.assertNotIn(valid_p0_arch, opt.benchmark.queried_val_archive)
        self.assertNotIn(fixed_p1_arch, opt.benchmark.queried_val_archive)

        # Attempt 1: P0 is valid, P1 illegally chooses cognitive when current == pbest!
        # Attempt 2: Only P1 is requested; even if LLM fails again on Attempt 2, ONLY P1 falls back while P0 stays locked!
        bad_p1 = proposal(p1.particle_id, "cognitive", cell("222222"))
        good_p0 = proposal(p0.particle_id, "inertia", valid_p0_arch)
        with patch.object(
            opt.llm,
            "generate",
            side_effect=[
                answer(good_p0, bad_p1),
                answer(proposal(p1.particle_id, "inertia", fixed_p1_arch)),
            ],
        ) as gen:
            moves = opt._request_batch_proposals([p0, p1], 1, 0)
        self.assertEqual(gen.call_count, 2)
        self.assertEqual(opt.llm_traces[-1]["particle_ids"], [p1.particle_id])
        self.assertIn(valid_p0_arch, opt.llm_traces[-1]["prompt"])  # Reserved peer noted
        self.assertEqual(moves[p0.particle_id].new_arch, valid_p0_arch)
        self.assertFalse(moves[p0.particle_id].is_fallback)
        self.assertEqual(moves[p1.particle_id].new_arch, fixed_p1_arch)
        self.assertFalse(moves[p1.particle_id].is_fallback)

        # If Attempt 2 also fails, ONLY P1 falls back; P0's locked valid proposal is 100% preserved!
        with patch.object(
            opt.llm,
            "generate",
            side_effect=[answer(good_p0, bad_p1), LLMResponse("unparseable garbage")],
        ):
            moves_fb = opt._request_batch_proposals([p0, p1], 2, 0)
        self.assertEqual(moves_fb[p0.particle_id].new_arch, valid_p0_arch)
        self.assertFalse(moves_fb[p0.particle_id].is_fallback)
        self.assertEqual(moves_fb[p0.particle_id].strategy, "inertia")
        self.assertTrue(moves_fb[p1.particle_id].is_fallback)
        self.assertEqual(moves_fb[p1.particle_id].strategy, "fallback")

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
            opt.particles[0], opt.gbest, 2, None, 1,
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
            choices = opt._relieve_crowding([])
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
            self.assertEqual(opt._relieve_crowding([]), [])
            self.assertEqual(generate.call_count, 4)
        self.assertEqual([p.to_dict() for p in opt.particles], before)
        self.assertEqual((opt.proxy.num_evaluations, opt.benchmark.total_val_query_calls), (0, 0))

    def test_no_calls_when_tools_disabled_or_no_empty_neighborhood(self):
        opt = self.relocation_fixture()
        with patch.object(opt.llm, "generate", side_effect=AssertionError):
            opt.cfg.pso.social_max_per_group = 0
            self.assertEqual(opt._relieve_crowding([]), [])
            opt.cfg.pso.social_max_per_group = 2
            opt.cfg.pso.crowding_radius = 5
            # Every possible first operator has been evaluated. No cell can be 6 edges away.
            opt.evaluated_proxy_archive[cell("011111")] = 1.
            self.assertEqual(opt._relieve_crowding([]), [])
        self.assertEqual(opt.proxy.num_evaluations, 0)

    def test_configuration_and_legacy_state(self):
        from main import parse_args
        args = parse_args(["--crowding-radius", "2", "--crowding-capacity", "0"])
        self.assertEqual((args.crowding_radius, args.crowding_capacity), (2, 0))
        for options in ({"crowding_radius": 6}, {"crowding_capacity": -1}):
            with self.assertRaises(ValueError):
                PSOConfig(**options)
        arch = cell("111111")
        old = InertiaRecord.from_dict(dict(
            prev_arch=arch, prev_proxy_score=1, new_arch=arch, new_proxy_score=2, modification_reason="",
        ))
        self.assertEqual(old.direction, "")
        self.assertIsNone(old.restored_from_arch)
