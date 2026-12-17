import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from darts.search import Config, Search
from darts.proposals import DiscretePSO
from .data import loader, split
from .runtime import load
from .search import Validation, search_inputs
from .supernet import Supernet, calibrate
from .train import train_epoch, train
from .evaluate import evaluate
from types import SimpleNamespace


def setUpModule():
    torch.set_num_threads(1)


def tiny_data():
    g = torch.Generator().manual_seed(13)
    return torch.randint(256, (60, 3, 32, 32), generator=g, dtype=torch.uint8), torch.arange(60) % 10


class SupernetTests(unittest.TestCase):
    def test_disjoint_data(self):
        labels = tiny_data()[1]
        a, b = split(labels, 20, 42)
        self.assertEqual((len(a), len(b)), (40, 20))
        self.assertFalse(set(a.tolist()) & set(b.tolist()))
        self.assertEqual(labels[b].bincount().tolist(), [2] * 10)
        self.assertTrue(torch.equal(a, split(labels, 20, 42)[0]))

    def test_inactive_paths_and_extraction(self):
        net = Supernet(4, 4)
        key = "034123443644" + "026132433653"
        images = torch.randn(4, 3, 32, 32)
        net(images, key).square().mean().backward()
        edge = net.cells[0].edges["0_2"]
        self.assertIsNotNone(next(edge[3].parameters()).grad)
        self.assertIsNone(next(edge[4].parameters()).grad)
        net.eval()
        subnet = net.extract(key)
        self.assertFalse(any(p.requires_grad for p in subnet.parameters()))
        torch.testing.assert_close(net(images, key), subnet(images))
        saved = {k: v.clone() for k, v in net.state_dict().items()}
        calibrate(subnet, [(images, None), (images + 2, None)], "cpu")
        self.assertEqual(subnet.stem[1].num_batches_tracked.item(), 2)
        for key, tensor in net.state_dict().items():
            self.assertTrue(torch.equal(saved[key], tensor), key)

    def test_cache_and_no_candidate_contamination(self):
        data = tiny_data()
        net = Supernet(4, 3).eval()
        a, b = split(data[1], 20, 42)
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            e = Validation(net, loader(data, a[:8], 4), loader(data, b, 5), "cpu", directory,
                           dict(channels=4, layers=3, batch=2, repeats=1))
            key = "033" * 8
            other = "044" * 8
            first = e.subnet(key)(data[0][:3].float())
            e.evaluate(other)
            second = e.subnet(key)(data[0][:3].float())
            torch.testing.assert_close(first, second)
            saved = e.evaluate(key)
            with patch.object(e, "subnet", side_effect=AssertionError("not cached")):
                self.assertEqual(e.evaluate(key), saved)

    def test_resume_and_two_stage_cli(self):
        import sys
        from .search import main as search
        data = tiny_data()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = SimpleNamespace(data=root, device="cpu", channels=4, layers=3,
                                   valid_size=10, seed=7, train_limit=24, batch_size=8,
                                   workers=0, epochs=2, out=root/"a", lr=.02,
                                   log_every=0, download=False, resume=True)
            with patch("darts_twostage.train.prepare"), patch("darts_twostage.train.read_cifar", return_value=data):
                train(args)
                args.out = root/"b"
                calls = 0

                def interrupt(*params):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise InterruptedError()
                    return train_epoch(*params)

                with patch("darts_twostage.train.train_epoch", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        train(args)
                self.assertFalse((args.out / "supernet.pt").exists())
                with self.assertRaises(ValueError):
                    search_inputs(SimpleNamespace(checkpoint=args.out / "last.pt"))
                train(args)
            models = [load(root / name / "supernet.pt") for name in ("a", "b")]
            for k in models[0]["weights"]:
                self.assertTrue(torch.equal(models[0]["weights"][k], models[1]["weights"][k]), k)
            output = root/"search"
            argv = ["search", "--device", "cpu", "--method", "pso", "--checkpoint",
                    str(args.out / "supernet.pt"), "--out", str(output), "--particles", "2",
                    "--budget", "4", "--bn-samples", "8", "--batch-size", "4",
                    "--zen-channels", "4", "--zen-layers", "3", "--zen-batch", "2",
                    "--zen-repeats", "1"]
            with patch.object(sys, "argv", argv), patch("darts_twostage.search.read_cifar", return_value=data) as read:
                search()
                self.assertNotIn("test", read.call_args.kwargs)
            report = json.loads((output/"42/result.json").read_text())
            self.assertEqual(report["summary"]["queries"], 4)
            self.assertNotIn("test", report["summary"])
            self.assertEqual(report["summary"]["validation"],
                             max(e["validation"] for e in report["events"] if e["validation"] is not None))
            with patch("darts_twostage.evaluate.read_cifar", return_value=data) as read_test:
                result = evaluate(output, root, "cpu", batch_size=10)
                read_test.assert_called_once_with(root, test=True)
            self.assertEqual(result["runs"][0]["best"], report["summary"]["best"])


if __name__ == "__main__":
    unittest.main()
