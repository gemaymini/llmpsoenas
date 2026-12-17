"""NAS-Bench-301 v1.0 CIFAR-10 backends. Only the recorded subset has test labels."""

import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from .space import decode, features, sample


class Records:
    def __init__(self, data: Path):
        self.valid = json.loads((data / "validation.json").read_text())
        self.keys = sorted(self.valid)
        self.matrix = np.zeros((280, len(self.keys)), dtype=np.uint8)
        for j, key in enumerate(self.keys):
            self.matrix[list(features(key)), j] = 1

    def sample(self, rng: Random):
        return rng.choice(self.keys)

    def project(self, key, forbidden, rng):
        """Nearest eligible recorded genotype, with uniform tie-breaking by seed."""
        if key in self.valid and key not in forbidden:
            return key
        scores = self.matrix[list(features(key))].sum(axis=0, dtype=np.int16)
        for score in range(int(scores.max()), -1, -1):
            ties = [self.keys[i] for i in np.flatnonzero(scores == score)
                    if self.keys[i] not in forbidden]
            if ties:
                return rng.choice(ties)
        raise ValueError("No unseen records left")

    def evaluate(self, key):
        return self.valid[key]


def graph(key):
    """Reproduce automl/nasbench301 gnn_utils.py, including its two edge orders."""
    edges = decode(key)
    links, types = [], []
    for cell in range(2):
        offset = 7 * cell
        part = edges[8*cell:8*cell+8]
        # Official np.nonzero(adj) scans by source, whereas attributes come
        # from the config's edge IDs in destination order. Keep both orders.
        links.extend(sorted((offset + src, offset + 2 + i // 2)
                            for i, (src, _) in enumerate(part)))
        types.extend(op + 1 for _, op in part)
        links.extend((offset + i, offset + 6) for i in range(2, 6))
        types.extend([0]*4)
    links.extend([(6, 6), (6, 7), (6, 8), (13, 0), (13, 1)])
    types.extend([0]*5)
    adjacency = torch.zeros(14, 14, dtype=torch.bool)
    src, dst = torch.tensor(links).T
    adjacency[src, dst] = True
    degree = (adjacency | adjacency.T).sum(dim=1)
    return src, dst, torch.tensor(types), degree


class GIN:
    """Tensorized 10-member virtual-node GIN ensemble, no PyG dependency or noise."""

    sample = staticmethod(sample)

    def __init__(self, data: Path):
        models = [torch.load(data / f"gin-{i}.pt", map_location="cpu", weights_only=True)
                  for i in range(10)]
        self.w = {k: torch.stack([model[k] for model in models]) for k in models[0]}
        self.node_types = torch.tensor([0, 1, 2, 2, 2, 2, 3] * 2)

    def _linear(self, x, path):
        return x.bmm(self.w[path + ".weight"].transpose(1, 2)) + self.w[path + ".bias"][:, None]

    def _bn(self, x, path):
        params = self.w
        scale = params[path + ".weight"] / (params[path + ".running_var"] + 1e-5).sqrt()
        return ((x - params[path + ".running_mean"][:, None]) * scale[:, None]
                + params[path + ".bias"][:, None])

    def _mlp(self, x, path):
        hidden = self._bn(self._linear(x, path + ".0"), path + ".1").relu()
        return self._linear(hidden, path + ".3")

    @torch.inference_mode()
    def predict_members(self, key):
        src, dst, ops, degrees = graph(key)
        x = (self.w["node_encoder.type_encoder.weight"][:, self.node_types]
             + self.w["node_encoder.attribute_encoder.weight"][:, degrees])
        virtual = self.w["gnn_node.virtualnode_embedding.weight"]
        for layer in range(8):
            path = f"gnn_node.convs.{layer}"
            x = x + virtual
            msg = (x[:, src] + self.w[path + ".edge_encoder.weight"][:, ops]).relu()
            agg = torch.zeros_like(x).index_add_(1, dst, msg)
            z = (1 + self.w[path + ".eps"][:, None]) * x + agg
            h = self._bn(self._mlp(z, path + ".mlp"), f"gnn_node.batch_norms.{layer}")
            if layer < 7:
                vpath = f"gnn_node.mlp_virtualnode_list.{layer}"
                v = self._mlp(x.sum(1, keepdim=True) + virtual, vpath)
                virtual = self._bn(v, vpath + ".4").relu()
                h = h.relu()
            x = h
        y = self._linear(x.mean(1, keepdim=True), "graph_pred_linear")
        return y.flatten().sigmoid() * 100

    def evaluate(self, key):
        return float(self.predict_members(key).mean())
