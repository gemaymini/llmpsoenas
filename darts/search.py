"""DARTS adaptation of LLM-PSO-NAS. The search never receives test labels."""

from dataclasses import dataclass
from math import exp, isfinite
from random import Random

from .space import decode, distance, mutate


@dataclass(frozen=True)
class Config:
    particles: int = 10
    budget: int = 100
    iterations: int = 20
    batch_size: int = 2
    warmup: int = 12
    patience: int = 3
    mutation_rate: float = 1/16
    max_architectures: int | None = None

    def __post_init__(self):
        if not 1 <= self.particles <= self.budget:
            raise ValueError("Require 1 <= particles <= budget")
        if min(self.iterations, self.batch_size) < 1 or min(self.warmup, self.patience) < 0:
            raise ValueError("Invalid iteration, batch size or early-stop setting")
        if not 0 < self.mutation_rate <= 1:
            raise ValueError("Invalid mutation rate")
        if self.max_architectures is not None and self.max_architectures < self.particles:
            raise ValueError("Architecture cap must cover initialization")


@dataclass
class Particle:
    id: int
    current: str
    best: str
    previous: str | None = None
    duplicate: str | None = None


def probability(score, personal, global_, remaining):
    """Original dual-anchor gate, remaining is the unspent post-init fraction."""
    if remaining <= 0:
        return 0.
    if score > personal:
        return 1.
    base = remaining ** .35
    if score >= global_:
        return base
    low = min(personal, global_)
    floor = global_ - .15 * max(abs(global_), 1.)
    if not floor < score <= low:
        return 0.
    temp = .08 + .27 * remaining
    gap = (low - score) / (abs(low) + 1e-8) + (global_ - score) / (abs(global_) + 1e-8)
    return base * ((score - floor) / (low - floor)) ** .5 * exp(-gap / temp)


class Search:
    def __init__(self, oracle, proxy, cfg, seed):
        self.oracle, self.proxy, self.cfg = oracle, proxy, cfg
        self.rng = Random(seed)
        self.scores, self.valid = {}, {}
        self.swarm, self.events, self.history = [], [], []
        self.best = None
        self.iteration = 0
        if hasattr(oracle, "keys") and cfg.budget > len(oracle.keys):
            raise ValueError("Budget exceeds the recorded search space")

    def _rank(self, key):
        return self.valid[key], self.scores.get(key, 0.)

    def _limit(self):
        if len(self.valid) >= self.cfg.budget:
            return "budget"
        cap = self.cfg.max_architectures
        if cap is not None and max(len(self.scores), len(self.valid)) >= cap:
            return "architectures"
        return None

    def _score(self, key):
        if key not in self.scores:
            score = self.proxy(key)
            if not isfinite(score):
                raise ValueError("Non-finite proxy score")
            self.scores[key] = score
        return self.scores[key]

    def _query(self, key):
        if key in self.valid or len(self.valid) >= self.cfg.budget:
            raise RuntimeError("Repeated or over-budget query")
        value = self.oracle.evaluate(key)
        if not isfinite(value) or not 0 <= value <= 100:
            raise ValueError("Invalid validation accuracy")
        self.valid[key] = value
        if self.best is None or self._rank(key) > self._rank(self.best):
            self.best = key

    def _new_random(self):
        while True:
            key = self.oracle.sample(self.rng)
            if key not in self.scores and key not in self.valid:
                return key

    def _log(self, key, phase, **details):
        self.events.append(dict(step=self.iteration, phase=phase, key=key,
                                zen=self.scores.get(key), validation=self.valid.get(key),
                                queries=len(self.valid), explored=max(len(self.scores), len(self.valid)),
                                best_validation=self.valid[self.best], **details))

    def _initialize(self):
        for index in range(self.cfg.particles):
            key = self._new_random()
            self._score(key)
            self._query(key)
            self.swarm.append(Particle(index, key, key))
            self._log(key, "initial", particle=index)

    def _sync(self, p):
        if p.current in self.valid and self._rank(p.current) > self._rank(p.best):
            p.best = p.current

    def _probability(self, p, key):
        fraction = (self.cfg.budget - len(self.valid)) / max(1, self.cfg.budget - self.cfg.particles)
        return probability(self.scores[key], self.scores[p.best], self.scores[self.best], fraction)

    def forbidden(self, p):
        return set(self.valid) | {p.current} | {
            k for k in self.scores if k not in self.valid and self._probability(p, k) <= 0
        }

    def _move(self, p, proposal):
        decode(proposal)
        self._sync(p)
        blocked = self.forbidden(p)
        key = proposal
        if hasattr(self.oracle, "project"):
            key = self.oracle.project(key, blocked, self.rng)
        elif key in blocked:
            for _ in range(1000):
                key = mutate(key, self.rng, self.cfg.mutation_rate)
                if key not in blocked:
                    break
            else:
                key = self._new_random()

        score = self._score(key)
        prob = self._probability(p, key)
        if score > self.scores[p.best] or (prob > 0 and self.rng.random() < prob):
            self._query(key)
        p.previous, p.current = p.current, key
        p.duplicate = proposal if key != proposal else None
        self._sync(p)
        self._log(key, "move", particle=p.id, proposal=proposal, previous=p.previous,
                  probability=prob, edits_to_landing=distance(proposal, key))

    def _fill(self):
        pool = {k: s for k, s in self.scores.items() if k not in self.valid}
        rank = {s: i for i, s in enumerate(sorted(set(pool.values())), 1)}
        nearest = {k: min(distance(k, ref) for ref in self.valid) for k in pool}
        while not self._limit():
            if nearest:
                weights = [rank[pool[k]] * d for k, d in nearest.items()]
                key = self.rng.choices(list(nearest), weights)[0]
                del nearest[key]
                for other in nearest:
                    nearest[other] = min(nearest[other], distance(other, key))
                phase = "archive"
            else:
                key = self._new_random()
                self._score(key)
                phase = "random_fill"
            self._query(key)
            self._log(key, phase)
        for p in self.swarm:
            self._sync(p)

    def run(self, propose):
        if propose is None:
            while not self._limit():
                key = self._new_random()
                self._query(key)
                self._log(key, "random")
            return self._limit()

        self._initialize()
        stagnant = 0
        for step in range(1, self.cfg.iterations + 1):
            if reason := self._limit():
                return reason
            self.iteration = step
            previous = self.valid[self.best]
            for start in range(0, len(self.swarm), self.cfg.batch_size):
                batch = self.swarm[start:start + self.cfg.batch_size]
                for p in batch:
                    self._sync(p)
                proposals = propose(self, batch)
                if len(proposals) != len(batch):
                    raise ValueError("Expected one proposal per particle")
                for p, key in zip(batch, proposals):
                    self._move(p, key)
                    if self._limit():
                        break
                if self._limit():
                    break
            for p in self.swarm:
                self._sync(p)
            self.history.append(dict(iteration=step, queries=len(self.valid), explored=len(self.scores),
                                     best=self.best, validation=self.valid[self.best]))
            if reason := self._limit():
                return reason
            improved = self.valid[self.best] > previous + 1e-6
            stagnant = 0 if improved or step <= self.cfg.warmup else stagnant + 1
            if self.cfg.patience and stagnant >= self.cfg.patience:
                self._fill()
                return "early_stop"
        return "iterations"
