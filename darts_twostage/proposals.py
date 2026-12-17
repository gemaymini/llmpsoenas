"""Proposal sources for both interactive LLM experiments and unattended API runs."""

import json
import os
import random
from pathlib import Path

from .space import OPS, PAIRS, decode, distance, mutate


def make_prompt(search, batch):
    def snapshot(key):
        if not key:
            return None
        return {"key": key, "zen": search.scores.get(key), "validation": search.valid.get(key)}

    states = []
    for p in batch:
        tabu = [snapshot(k) for k in sorted(search.forbidden(p)) if distance(k, search.best) == 1]
        states.append(dict(id=p.id, current=snapshot(p.current), previous=snapshot(p.previous),
                           proposed_before_repair=snapshot(p.duplicate), pbest=snapshot(p.best),
                           gbest_one_edit_tabu=tabu))
    state = dict(iteration=search.iteration, max_iterations=search.cfg.iterations,
                 remaining=search.cfg.budget - len(search.valid),
                 gbest=snapshot(search.best), particles=states)
    dataset = getattr(search.oracle, "dataset", "cifar10")
    name = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "imagenet16-120": "ImageNet16-120"}[dataset]
    return f"""Propose the next DARTS positions for {name} as a discrete PSO optimizer.
Each key has 24 digits. First four triples are nodes 2..5 of the normal cell,
last four are the same in the reduction cell. Each triple is parent-pair index,
op for lower source, op for higher source. Indices start at 0.
Parent pairs by destination: {PAIRS}. Ops: {list(enumerate(OPS))}.
Sum incoming edges, concatenate all four nodes. Reduction downsamples inputs 0,1.
Use previous -> current feedback for inertia. Separate proposed and repaired moves.
Learn parts of pbest and gbest, keeping at least one difference from each.
Avoid current, previous, repaired-away proposals, listed tabu keys and batch duplicates.
Higher validation % wins. Zen is a noisy screening score only. null means unknown.
Return only JSON {{"proposals":[{{"id":0,"key":"<24 digits>"}},...]}} for these IDs.
{json.dumps(state, separators=(',', ':'))}"""


def parse_response(raw, batch):
    data = json.loads(raw)
    rows = data["proposals"]
    by_id = {item["id"]: item["key"] for item in rows}
    if len(rows) != len(batch) or set(by_id) != {p.id for p in batch}:
        raise ValueError("Invalid particle IDs")
    keys = [by_id[p.id] for p in batch]
    for key in keys:
        decode(key)
    return keys


class API:
    def __init__(self, model, base_url):
        from openai import OpenAI
        key = os.getenv("LLM_API_KEY")
        if not key:
            raise ValueError("Set LLM_API_KEY for the explicitly selected endpoint")
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=100, max_retries=2)
        self.model = model

    def __call__(self, search, batch):
        prompt = make_prompt(search, batch)
        for attempt in range(3):
            response = self.client.chat.completions.create(
                model=self.model, messages=[dict(role="user", content=prompt)],
                response_format={"type": "json_object"})
            try:
                return parse_response(response.choices[0].message.content, batch)
            except (ValueError, KeyError, TypeError) as exc:
                if attempt == 2:
                    raise ValueError("Invalid LLM response after 3 attempts") from exc
                prompt += "\nDouble-check every key, index and particle ID."
        raise AssertionError("Unreachable")


def expand(token, p, best):
    """Interactive shorthand. Example g0033 changes gbest node 0 to triple 033."""
    if token.isdigit():
        decode(token)
        return token
    bases = {"g": best, "p": p.best, "c": p.current}
    key = bases[token[0]]
    if len(token) < 5 or (len(token) - 1) % 4:
        raise ValueError("Use a full key or [gpc] followed by blocks of node ID + triple")
    for i in range(1, len(token), 4):
        n = 3 * int(token[i])
        key = key[:n] + token[i+1:i+4] + key[n+3:]
    decode(key)
    return key


def interactive(search, batch):
    print(make_prompt(search, batch), flush=True)
    while True:
        try:
            tokens = input("Positions in particle order: ").split()
            if len(tokens) == len(batch):
                return [expand(t, p, search.best) for t, p in zip(tokens, batch)]
        except (KeyError, ValueError) as exc:
            print(exc)


class DiscretePSO:
    """No-LLM ablation. Whole-node crossover preserves the two-parent constraint."""

    def __init__(self, seed):
        self.rng = random.Random(seed + 1000000)

    def __call__(self, search, batch):
        keys = []
        for p in batch:
            parts = [self.rng.choice((p.current, p.best, search.best))[i:i+3]
                     for i in range(0, 24, 3)]
            keys.append(mutate("".join(parts), self.rng, search.cfg.mutation_rate))
        return keys


class Transcript:
    """Log validated proposals immediately. Replay refuses a different particle context."""

    def __init__(self, path: Path, source=None):
        self.path, self.source = path, source
        self.lines = iter(path.read_text().splitlines() if path.exists() else [])

    def __call__(self, search, batch):
        context = [search.iteration, search.best, [[p.id, p.current, p.best] for p in batch]]
        line = next(self.lines, None)
        if line is not None:
            item = json.loads(line)
            if item["context"] != context:
                raise ValueError("Replay context mismatch. Check seed, proxy and batch settings.")
            return item["keys"]
        if self.source is None:
            raise ValueError("Incomplete replay transcript")
        keys = self.source(search, batch)
        with self.path.open("a") as f:
            f.write(json.dumps(dict(context=context, keys=keys), separators=(",", ":")) + "\n")
        return keys
