"""NAS-Bench-201 true performance oracle supporting official APIs, `.acc_cache.pkl`, JSON tables, and dry-run mock.

Follows the official NAS-Bench-201 evaluation protocol (Dong & Yang, ICLR 2020):
- During search: queries ONLY validation accuracy (`cifar10-valid` x-valid for CIFAR-10,
  `x-valid` for `cifar100` and `ImageNet16-120`).
- After search finishes: queries test accuracy (`cifar10` ori-test for CIFAR-10,
  `x-test` for `cifar100` and `ImageNet16-120`) ONLY for the best validation architecture.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from ..config import BenchmarkConfig, DATASET_NUM_CLASSES
from ..search_space.nasbench201 import arch_str_to_ops, has_active_path, normalize_arch_str


@dataclass
class FinalTestReport:
    """Final test evaluation result queried once search terminates."""

    arch_str: str
    dataset: str
    val_acc: float
    test_acc: float
    arch_index: Optional[int] = None
    extra_metrics: Dict[str, float] = field(default_factory=dict)


class BaseBenchmarkEvaluator(ABC):
    """Abstract oracle for querying ground-truth NAS-Bench-201 validation & test accuracies."""

    def __init__(self, dataset: str = "cifar10") -> None:
        if dataset not in DATASET_NUM_CLASSES:
            raise ValueError(
                f"Unsupported dataset '{dataset}'. Must be one of {list(DATASET_NUM_CLASSES)}"
            )
        self.dataset = dataset
        # Archive of all architectures whose true validation performance has been queried
        self.queried_val_archive: Dict[str, float] = {}
        self.total_val_query_calls: int = 0

    def reset_query_archive(self) -> None:
        """Reset per-run queried architecture archive and counters while retaining loaded benchmark data."""
        self.queried_val_archive = {}
        self.total_val_query_calls = 0

    @property
    def num_unique_queries(self) -> int:
        return len(self.queried_val_archive)

    def has_queried(self, arch_str: str) -> bool:
        return normalize_arch_str(arch_str) in self.queried_val_archive

    def query_validation(self, arch_str: str) -> float:
        """Query true validation accuracy (%) for `arch_str` and record in archive."""
        norm_arch = normalize_arch_str(arch_str)
        self.total_val_query_calls += 1
        if norm_arch in self.queried_val_archive:
            return self.queried_val_archive[norm_arch]
        val_acc = float(self._query_validation_impl(norm_arch))
        self.queried_val_archive[norm_arch] = val_acc
        return val_acc

    def query_final_test(self, arch_str: str) -> FinalTestReport:
        """Query final test set accuracy (%) for the selected architecture after search."""
        norm_arch = normalize_arch_str(arch_str)
        val_acc = (
            self.queried_val_archive[norm_arch]
            if norm_arch in self.queried_val_archive
            else float(self._query_validation_impl(norm_arch))
        )
        return self._query_test_impl(norm_arch, val_acc=val_acc)

    @abstractmethod
    def _query_validation_impl(self, norm_arch: str) -> float:
        """Backend-specific validation accuracy lookup."""

    @abstractmethod
    def _query_test_impl(self, norm_arch: str, val_acc: float) -> FinalTestReport:
        """Backend-specific final test accuracy lookup."""


class NASBench201Evaluator(BaseBenchmarkEvaluator):
    """Official NAS-Bench-201 (`nas_201_api`) and NATS-Bench (`nats_bench`) oracle."""

    def __init__(
        self,
        benchmark_path: str,
        dataset: str = "cifar10",
        hp: str = "200",
        backend: str = "auto",
        random_seed_during_search: bool = False,
    ) -> None:
        super().__init__(dataset=dataset)
        self.benchmark_path = benchmark_path
        self.hp = str(hp)
        self.random_seed_during_search = random_seed_during_search
        self._api_kind, self._api = self._load_api(benchmark_path, backend)

    @staticmethod
    def _load_api(benchmark_path: str, backend: str):
        path_obj = Path(benchmark_path)
        if not path_obj.exists():
            raise FileNotFoundError(
                f"NAS-Bench-201 benchmark file/directory not found at: {benchmark_path}"
            )

        if backend in ("auto", "nats_bench"):
            try:
                from nats_bench import create

                fast_mode = path_obj.is_dir()
                api = create(str(path_obj), "tss", fast_mode=fast_mode, verbose=False)
                return "nats_bench", api
            except ImportError:
                if backend == "nats_bench":
                    raise

        if backend in ("auto", "nasbench201"):
            try:
                from nas_201_api import NASBench201API

                api = NASBench201API(str(path_obj), verbose=False)
                return "nasbench201", api
            except ImportError:
                if backend == "nasbench201":
                    raise

        raise ImportError(
            "Neither `nats_bench` nor `nas_201_api` is installed. "
            "Install `pip install nats_bench` or `pip install nas-bench-201`, "
            "provide a `.acc_cache.pkl` cache (`backend='pkl_cache'`) or JSON table (`backend='json_table'`), "
            "or run with `--mock` for dry-run testing."
        )

    def _get_more_info(self, index: int, dataset_key: str, is_random: bool) -> dict:
        if self._api_kind == "nats_bench":
            return self._api.get_more_info(
                index, dataset_key, hp=self.hp, is_random=is_random
            )
        # nas_201_api compatibility across v1.0 / v2.0 signatures
        try:
            return self._api.get_more_info(
                index, dataset_key, iepoch=None, hp=self.hp, is_random=is_random
            )
        except TypeError:
            use_12epochs = self.hp == "12"
            return self._api.get_more_info(
                index,
                dataset_key,
                None,
                use_12epochs_result=use_12epochs,
                is_random=is_random,
            )

    def _query_validation_impl(self, norm_arch: str) -> float:
        index = self._api.query_index_by_arch(norm_arch)
        val_dataset = "cifar10-valid" if self.dataset in ("cifar10", "cifar10-valid") else self.dataset
        info = self._get_more_info(
            index=index,
            dataset_key=val_dataset,
            is_random=self.random_seed_during_search,
        )
        if "valid-accuracy" not in info:
            raise KeyError(
                f"'valid-accuracy' missing in NAS-Bench-201 info for {val_dataset}: keys={list(info.keys())}"
            )
        return float(info["valid-accuracy"])

    def _query_test_impl(self, norm_arch: str, val_acc: float) -> FinalTestReport:
        index = self._api.query_index_by_arch(norm_arch)
        extra: Dict[str, float] = {}
        if self.dataset == "cifar10":
            # Official CIFAR-10 test set accuracy from `cifar10` (`ori-test`), averaged across seeds
            c10_info = self._get_more_info(index=index, dataset_key="cifar10", is_random=False)
            test_acc = float(c10_info["test-accuracy"])
            c10v_info = self._get_more_info(
                index=index, dataset_key="cifar10-valid", is_random=False
            )
            if "test-accuracy" in c10v_info:
                extra["cifar10_valid_test_acc"] = float(c10v_info["test-accuracy"])
            if "valid-accuracy" in c10v_info:
                extra["cifar10_valid_mean_val_acc"] = float(c10v_info["valid-accuracy"])
        else:
            info = self._get_more_info(index=index, dataset_key=self.dataset, is_random=False)
            test_acc = float(info["test-accuracy"])
            if "valid-accuracy" in info:
                extra["mean_val_acc"] = float(info["valid-accuracy"])

        return FinalTestReport(
            arch_str=norm_arch,
            dataset=self.dataset,
            val_acc=val_acc,
            test_acc=test_acc,
            arch_index=int(index),
            extra_metrics=extra,
        )


class JSONTableBenchmarkEvaluator(BaseBenchmarkEvaluator):
    """Fast lookup evaluator backed by a pre-exported JSON table.

    Expected JSON schema (either flat for one dataset or keyed by dataset):
      {
        "|nor_conv_3x3~0|+...": {"valid_acc": 91.42, "test_acc": 94.37, "index": 1234}
      }
      OR
      {
        "|nor_conv_3x3~0|+...": {
          "cifar10": {"valid_acc": 91.42, "test_acc": 94.37},
          "cifar100": {"valid_acc": 73.10, "test_acc": 73.51}
        }
      }
    """

    def __init__(self, json_path: str, dataset: str = "cifar10") -> None:
        super().__init__(dataset=dataset)
        path_obj = Path(json_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"JSON benchmark table not found: {json_path}")
        raw = json.loads(path_obj.read_text(encoding="utf-8"))
        self._table: Dict[str, dict] = {
            normalize_arch_str(k): v for k, v in raw.items()
        }

    def _lookup_entry(self, norm_arch: str) -> dict:
        if norm_arch not in self._table:
            raise KeyError(f"Architecture not found in JSON benchmark table: {norm_arch}")
        entry = self._table[norm_arch]
        if self.dataset in entry and isinstance(entry[self.dataset], dict):
            return entry[self.dataset]
        if self.dataset == "cifar10-valid" and "cifar10" in entry:
            return entry["cifar10"]
        return entry

    def _query_validation_impl(self, norm_arch: str) -> float:
        entry = self._lookup_entry(norm_arch)
        for key in ("valid_acc", "val_acc", "valid-accuracy"):
            if key in entry:
                return float(entry[key])
        raise KeyError(f"No validation accuracy key found in JSON entry for {norm_arch}: {entry}")

    def _query_test_impl(self, norm_arch: str, val_acc: float) -> FinalTestReport:
        entry = self._lookup_entry(norm_arch)
        test_acc = None
        for key in ("test_acc", "test-accuracy"):
            if key in entry:
                test_acc = float(entry[key])
                break
        if test_acc is None:
            raise KeyError(f"No test accuracy key found in JSON entry for {norm_arch}: {entry}")
        arch_idx = entry.get("index")
        return FinalTestReport(
            arch_str=norm_arch,
            dataset=self.dataset,
            val_acc=val_acc,
            test_acc=test_acc,
            arch_index=int(arch_idx) if arch_idx is not None else None,
        )


class PickleCacheBenchmarkEvaluator(BaseBenchmarkEvaluator):
    """Fast lookup evaluator backed by a pre-extracted `.acc_cache.pkl` pickle cache.

    Supports the `NAS-Bench-201-*.acc_cache.pkl` schema:
      {
        "version": 1,
        "source": {"file": "NAS-Bench-201-v1_1-096897.pth", "size": 5003180601},
        "datasets": ["cifar10", "cifar100", "ImageNet16-120"],
        "valid": {"|nor_conv_3x3~0|+...": (c10_val, c100_val, img16_val), ...},
        "test":  {"|nor_conv_3x3~0|+...": (c10_test, c100_test, img16_test), ...},
      }

    Accuracies stored as `[0, 1]` ratios are automatically scaled by `100.0` to `[0, 100]`
    percentages (`%`) to match the NAS-Bench-201 evaluation protocol and prompt formatting.
    """

    def __init__(
        self,
        pkl_path: str,
        dataset: str = "cifar10",
        hp: str = "200",
        random_seed_during_search: bool = False,
        acc_scale: Optional[float] = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if str(hp) != "200":
            raise ValueError(
                f"PickleCacheBenchmarkEvaluator only supports hp='200' (got hp='{hp}'). "
                "Use the raw .pth benchmark for 12-epoch queries."
            )
        if random_seed_during_search:
            raise ValueError(
                "PickleCacheBenchmarkEvaluator stores seed-averaged accuracies and does not "
                "support random_seed_during_search=True. Use the raw .pth benchmark instead."
            )

        path_obj = Path(pkl_path)
        if not path_obj.is_file():
            raise FileNotFoundError(f"Pickle benchmark cache not found: {pkl_path}")

        with path_obj.open("rb") as fh:
            raw = pickle.load(fh)

        if not isinstance(raw, dict) or not {"datasets", "valid", "test"}.issubset(raw.keys()):
            raise ValueError(
                f"Unsupported pickle benchmark cache format in {pkl_path}: "
                "expected dict with keys ['datasets', 'valid', 'test'], got "
                f"{list(raw.keys()) if isinstance(raw, dict) else type(raw).__name__}"
            )

        datasets = list(raw["datasets"])
        if self.dataset in datasets:
            lookup_dataset = self.dataset
        elif self.dataset == "cifar10-valid" and "cifar10" in datasets:
            lookup_dataset = "cifar10"
        else:
            raise ValueError(
                f"Dataset '{self.dataset}' not found in pickle cache datasets {datasets}."
            )

        ds_idx = datasets.index(lookup_dataset)
        raw_valid = raw["valid"]
        raw_test = raw["test"]
        if not isinstance(raw_valid, dict) or not isinstance(raw_test, dict):
            raise ValueError(
                f"Invalid pickle benchmark cache in {pkl_path}: 'valid' and 'test' must be dicts."
            )

        self.pkl_path = str(path_obj)
        self.cache_version = raw.get("version")
        self.source_info = raw.get("source", {})

        val_map: Dict[str, float] = {}
        test_map: Dict[str, float] = {}
        checked_first = False

        for k, vals in raw_valid.items():
            if not checked_first or (" " in k or "\t" in k or "`" in k):
                norm_k = normalize_arch_str(k)
                checked_first = True
            else:
                norm_k = k
            val_map[norm_k] = float(vals[ds_idx])

        checked_first = False
        for k, vals in raw_test.items():
            if not checked_first or (" " in k or "\t" in k or "`" in k):
                norm_k = normalize_arch_str(k)
                checked_first = True
            else:
                norm_k = k
            test_map[norm_k] = float(vals[ds_idx])

        if acc_scale is not None:
            scale = float(acc_scale)
        elif val_map and test_map:
            max_obs = max(max(val_map.values()), max(test_map.values()))
            scale = 1.0 if max_obs > 1.0 + 1e-6 else 100.0
        else:
            scale = 100.0

        self.acc_scale = scale
        if scale != 1.0:
            self._val_table: Dict[str, float] = {k: v * scale for k, v in val_map.items()}
            self._test_table: Dict[str, float] = {k: v * scale for k, v in test_map.items()}
        else:
            self._val_table = val_map
            self._test_table = test_map

    def _query_validation_impl(self, norm_arch: str) -> float:
        if norm_arch not in self._val_table:
            raise KeyError(f"Architecture not found in pickle benchmark cache: {norm_arch}")
        return self._val_table[norm_arch]

    def _query_test_impl(self, norm_arch: str, val_acc: float) -> FinalTestReport:
        if norm_arch not in self._test_table:
            raise KeyError(
                f"Architecture not found in pickle benchmark cache (test split): {norm_arch}"
            )
        return FinalTestReport(
            arch_str=norm_arch,
            dataset=self.dataset,
            val_acc=val_acc,
            test_acc=self._test_table[norm_arch],
            arch_index=None,
        )


class MockNASBench201Evaluator(BaseBenchmarkEvaluator):
    """Deterministic synthetic NAS-Bench-201 simulator for dry runs & unit testing.

    Calibrated to empirical NAS-Bench-201 structural patterns:
    - Disconnected cells receive random-chance accuracy (100 / num_classes %).
    - `nor_conv_3x3` on feature extraction paths + `skip_connect` on `0->3` residual shortcut
      achieve top accuracies (~91.5% val / ~94.3% test on CIFAR-10), while excess pooling or
      missing shortcuts degrade accuracy, plus mild deterministic hash noise to mimic realistic
      proxy-vs-true rank imperfection.
    """

    _OP_SCORE = {
        "none": -1.8,
        "avg_pool_3x3": -0.7,
        "skip_connect": 0.6,
        "nor_conv_1x1": 1.4,
        "nor_conv_3x3": 2.6,
    }

    def _synthetic_scores(self, norm_arch: str) -> tuple[float, float]:
        num_classes = DATASET_NUM_CLASSES[self.dataset]
        random_guess = 100.0 / num_classes
        if not has_active_path(norm_arch):
            return random_guess, random_guess

        ops = arch_str_to_ops(norm_arch)
        base_ceiling = {
            "cifar10": (91.6, 94.4),
            "cifar10-valid": (91.6, 91.5),
            "cifar100": (73.5, 73.5),
            "ImageNet16-120": (46.8, 47.3),
        }[self.dataset]

        raw = sum(self._OP_SCORE[op] for op in ops)
        # Residual shortcut bonus on edge 0->3 (index 3) when paired with conv paths
        conv_count = sum(1 for op in ops if op in ("nor_conv_3x3", "nor_conv_1x1"))
        if ops[3] == "skip_connect" and conv_count >= 3:
            raw += 2.2
        elif ops[3] == "avg_pool_3x3":
            raw -= 1.2
        # Over-parameterization slight saturation when all 6 edges are 3x3 conv without skip
        if all(op == "nor_conv_3x3" for op in ops):
            raw -= 0.6

        # Normalize raw roughly from [-10, 16.5] into [0, 1]
        norm_quality = max(0.0, min(1.0, (raw + 8.0) / 23.5))
        digest = hashlib.sha256(norm_arch.encode("utf-8")).digest()
        val_jitter = ((digest[0] / 255.0) - 0.5) * 0.9
        test_jitter = ((digest[1] / 255.0) - 0.5) * 0.5

        span = base_ceiling[0] - (random_guess + 15.0)
        val_acc = round((random_guess + 15.0) + span * (norm_quality ** 0.55) + val_jitter, 2)
        test_offset = base_ceiling[1] - base_ceiling[0]
        test_acc = round(val_acc + test_offset + test_jitter, 2)
        val_acc = max(random_guess, min(base_ceiling[0], val_acc))
        test_acc = max(random_guess, min(base_ceiling[1], test_acc))
        return val_acc, test_acc

    def _query_validation_impl(self, norm_arch: str) -> float:
        val_acc, _ = self._synthetic_scores(norm_arch)
        return val_acc

    def _query_test_impl(self, norm_arch: str, val_acc: float) -> FinalTestReport:
        _, test_acc = self._synthetic_scores(norm_arch)
        return FinalTestReport(
            arch_str=norm_arch,
            dataset=self.dataset,
            val_acc=val_acc,
            test_acc=test_acc,
            arch_index=None,
            extra_metrics={"mock_oracle": 1.0},
        )


def build_benchmark_evaluator(cfg: BenchmarkConfig) -> BaseBenchmarkEvaluator:
    """Construct the configured NAS-Bench-201 true performance oracle."""
    if cfg.backend == "mock":
        return MockNASBench201Evaluator(dataset=cfg.dataset)

    if not cfg.benchmark_path:
        raise ValueError(
            "BenchmarkConfig.benchmark_path is required unless backend='mock'. "
            "Pass `--benchmark-path /path/to/NAS-Bench-201-v1_1-096897.acc_cache.pkl` "
            "(or `.pth` / `.json` lookup table), set `NASBENCH201_PATH`, "
            "or pass `--mock` for a dry-run test."
        )

    lower_path = cfg.benchmark_path.lower()

    if cfg.backend == "pkl_cache" or (
        cfg.backend == "auto" and lower_path.endswith((".pkl", ".pickle"))
    ):
        return PickleCacheBenchmarkEvaluator(
            pkl_path=cfg.benchmark_path,
            dataset=cfg.dataset,
            hp=cfg.hp,
            random_seed_during_search=cfg.random_seed_during_search,
        )

    if cfg.backend == "json_table" or (
        cfg.backend == "auto" and lower_path.endswith(".json")
    ):
        return JSONTableBenchmarkEvaluator(
            json_path=cfg.benchmark_path,
            dataset=cfg.dataset,
        )

    if (
        cfg.backend == "auto"
        and lower_path.endswith(".pth")
        and str(cfg.hp) == "200"
        and not cfg.random_seed_during_search
    ):
        sibling_cache = Path(os.path.splitext(cfg.benchmark_path)[0] + ".acc_cache.pkl")
        try:
            return NASBench201Evaluator(
                benchmark_path=cfg.benchmark_path,
                dataset=cfg.dataset,
                hp=cfg.hp,
                backend=cfg.backend,
                random_seed_during_search=cfg.random_seed_during_search,
            )
        except ImportError:
            if sibling_cache.is_file():
                return PickleCacheBenchmarkEvaluator(
                    pkl_path=str(sibling_cache),
                    dataset=cfg.dataset,
                    hp=cfg.hp,
                    random_seed_during_search=cfg.random_seed_during_search,
                )
            raise

    return NASBench201Evaluator(
        benchmark_path=cfg.benchmark_path,
        dataset=cfg.dataset,
        hp=cfg.hp,
        backend=cfg.backend,
        random_seed_during_search=cfg.random_seed_during_search,
    )
