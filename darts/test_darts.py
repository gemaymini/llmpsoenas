import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from .benchmark import GIN, Records
from .network import Network, zen
from .prepare import DATA
from .proposals import DiscretePSO, Transcript, make_prompt, parse_response
from .report import select
from .search import Config, Search, probability
from .space import decode, distance, encode, genotype, mutate, sample


def setUpModule():
    torch.set_num_threads(1)


class EncodingTests(unittest.TestCase):
    def test_round_trip_and_mutation(self):
        rng = random.Random(3)
        for _ in range(100):
            key = sample(rng)
            edges = decode(key)
            reversed_pairs = [edges[i ^ 1] for i in range(16)]
            self.assertEqual(encode(reversed_pairs), key)
            self.assertEqual(len(genotype(key)["normal"]), 8)
            self.assertEqual(distance(key, key), 0)
            self.assertGreater(distance(key, mutate(key, rng)), 0)
        for bad in ("", "0"*23, "1"+"0"*23, "077"*8, "000300"+"0"*18):
            with self.assertRaises(ValueError):
                decode(bad)
        with self.assertRaises(ValueError):
            encode([(0, 1)]*16)

    def test_forward_and_isolated_zen(self):
        key = "022233033144044242145765"
        model = Network(key, channels=4)
        x = torch.randn(2, 3, 32, 32)
        self.assertEqual(tuple(model.features(x).shape), (2, 64, 8, 8))
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 10))
        logits.sum().backward()
        self.assertIsNotNone(model.stem[0].weight.grad)
        state = torch.get_rng_state()
        scores = [zen(key, channels=4, batch=2, repeats=1) for _ in range(2)]
        self.assertEqual(scores[0], scores[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), state))


class TinyOracle:
    sample = staticmethod(sample)

    @staticmethod
    def evaluate(key):
        return 80.0


class SearchTests(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(probability(110, 100, 120, .1), 1)
        self.assertEqual(probability(110, 100, 120, 0), 0)
        self.assertEqual(probability(85, 120, 100, 1), 0)
        self.assertAlmostEqual(probability(110, 120, 100, .2), .2 ** .35)
        self.assertLess(probability(90, 120, 100, .1), probability(90, 120, 100, .9))

    def test_dedup_and_early_fill(self):
        search = Search(TinyOracle(), lambda _: 10., Config(3, 12, 4, 2, 0, 1), 3)
        def duplicate(s, batch):
            return [s.best] * len(batch)
        self.assertEqual(search.run(duplicate), "early_stop")
        self.assertEqual(len(search.valid), 12)
        self.assertEqual(len(search.scores), 12)
        self.assertEqual(len([e for e in search.events if e["phase"] == "random_fill"]), 6)
        self.assertTrue(all(e["edits_to_landing"] > 0 for e in search.events if e["phase"] == "move"))

    def test_replay_and_mini_batch_boundary(self):
        cfg = Config(particles=4, budget=7, batch_size=4)
        first = Search(TinyOracle(), lambda _: 10., cfg, 5)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "proposals.jsonl"
            first.run(Transcript(log, DiscretePSO(5)))
            second = Search(TinyOracle(), lambda _: 10., cfg, 5)
            second.run(Transcript(log))
            self.assertEqual(first.events, second.events)
            self.assertEqual(len(first.valid), cfg.budget)
            with self.assertRaises(ValueError):
                Search(TinyOracle(), lambda _: 10., cfg, 6).run(Transcript(log))

    def test_zen_only_counts_toward_candidate_cap(self):
        cfg = Config(particles=2, budget=10, batch_size=2, max_architectures=3)
        values = iter([100., 100., 10.])
        search = Search(TinyOracle(), lambda _: next(values), cfg, 3)
        self.assertEqual(search.run(DiscretePSO(3)), "architectures")
        self.assertEqual((len(search.valid), len(search.scores)), (2, 3))
        random_run = Search(TinyOracle(), None, cfg, 3)
        self.assertEqual(random_run.run(None), "architectures")
        self.assertEqual(len(random_run.valid), 3)
    def test_prompt_and_parsing(self):
        search = Search(TinyOracle(), lambda _: 10., Config(2, 4), 2)
        search._initialize()
        prompt = make_prompt(search, search.swarm)
        self.assertIn(search.best, prompt)
        self.assertNotIn('"test"', prompt)
        rows = [dict(id=p.id, key=p.current) for p in search.swarm]
        self.assertEqual(parse_response(json.dumps(dict(proposals=rows[::-1])), search.swarm),
                         [p.current for p in search.swarm])
        with self.assertRaises(ValueError):
            parse_response(json.dumps(dict(proposals=rows[:1])), search.swarm)

    def test_prefix_never_uses_future_queries(self):
        events = [dict(key="a", explored=1, validation=92, zen=1),
                  dict(key="b", explored=2, validation=None, zen=2),
                  dict(key="c", explored=3, validation=90, zen=3),
                  dict(key="b", explored=3, validation=94, zen=2)]
        self.assertEqual(select(events, 2)[0]["key"], "a")
        self.assertEqual(select(events)[0]["key"], "b")

    def test_projection_uses_only_topology(self):
        key = "033"*8
        near, far = "034"+"033"*7, "044"*8
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "validation.json").write_text(json.dumps({near: 10, far: 99}))
            oracle = Records(Path(d))
            self.assertEqual(oracle.project(key, set(), random.Random(1)), near)
            self.assertEqual(oracle.project(key, {near}, random.Random(1)), far)

    @unittest.skipUnless((DATA / "gin-9.pt").exists(), "requires NAS-Bench-301 weights")
    def test_official_pyg_prediction(self):
        oracle = GIN(DATA)
        self.assertAlmostEqual(oracle.evaluate("064053353012016023465732"), 93.8749542, delta=.0001)

    @unittest.skipUnless((DATA / "validation.json").exists(), "requires NAS-Bench-301 records")
    def test_official_table(self):
        data = json.loads((DATA / "validation.json").read_text())
        self.assertEqual(len(data), 53558)
        self.assertAlmostEqual(data["032234143834044000034334"], 94.875)


if __name__ == "__main__":
    unittest.main()
