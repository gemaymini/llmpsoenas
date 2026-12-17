"""Canonical key = 8 triples of (parent-pair index, op on lower parent, op on higher)."""

from functools import lru_cache
from itertools import combinations
from random import Random

OPS = ("max_pool_3x3", "avg_pool_3x3", "skip_connect", "sep_conv_3x3",
       "sep_conv_5x5", "dil_conv_3x3", "dil_conv_5x5")
PAIRS = [list(combinations(range(dst), 2)) for dst in range(2, 6)]
NAMES = ("normal", "reduce")
Edge = tuple[int, int]  # source, operation ID


@lru_cache(maxsize=8192)
def decode(key: str) -> tuple[Edge, ...]:
    if len(key) != 24 or not key.isascii() or not key.isdigit():
        raise ValueError("Need eight three-digit nodes")
    edges = []
    for i in range(8):
        p, a, b = map(int, key[3*i:3*i+3])
        pairs = PAIRS[i % 4]
        if p >= len(pairs) or max(a, b) >= len(OPS):
            raise ValueError(f"Illegal parent pair or op at node {i} in {key}")
        lo, hi = pairs[p]
        edges.extend(((lo, a), (hi, b)))
    return tuple(edges)


def encode(edges: list[Edge]) -> str:
    if len(edges) != 16:
        raise ValueError("Expected eight edges per cell")
    triples = []
    for i in range(8):
        (lo, a), (hi, b) = sorted(edges[2*i:2*i+2])
        p = PAIRS[i % 4].index((lo, hi))
        triples.append(f"{p}{a}{b}")
    key = "".join(triples)
    decode(key)
    return key


def genotype(key: str) -> dict:
    edges = decode(key)
    result = {}
    for j, name in enumerate(NAMES):
        result[name] = [(OPS[op], src) for src, op in edges[8*j:8*j+8]]
        result[name + "_concat"] = [2, 3, 4, 5]
    return result


def sample(rng: Random) -> str:
    return "".join(f"{rng.randrange(len(pairs))}{rng.randrange(7)}{rng.randrange(7)}"
                   for pairs in PAIRS * 2)


def mutate(key: str, rng: Random, rate: float = 1/16) -> str:
    """Condition the binomial mutation on a non-empty, non-trivial change."""
    if not 0 < rate <= 1:
        raise ValueError("mutation rate must be in (0, 1]")
    while True:
        edges = list(decode(key))
        for i, (src, op) in enumerate(edges):
            if rng.random() >= rate:
                continue
            choices = [s for s in range(2 + i // 2 % 4) if s not in (src, edges[i ^ 1][0])]
            if choices and rng.random() < .5:
                edges[i] = (rng.choice(choices), op)
            else:
                edges[i] = (src, (op + rng.randint(1, 6)) % 7)
        if (alt := encode(edges)) != key:
            return alt


@lru_cache(maxsize=8192)
def features(key: str) -> frozenset[int]:
    # Edge identity includes cell, destination, source and op. Swapping the
    # two incoming edges leaves both the key and this distance unchanged.
    return frozenset(35*(i//2) + 7*src + op for i, (src, op) in enumerate(decode(key)))


def distance(a: str, b: str) -> int:
    return 16 - len(features(a) & features(b))
