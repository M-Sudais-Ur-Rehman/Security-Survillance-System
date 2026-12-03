"""Compact ST-GCN (Yan et al., AAAI 2018) for COCO-17 skeletons from YOLO-pose.

* Action task: one 17-joint skeleton.
* Interaction task: both people form one 34-joint graph, with extra edges between their heads,
  hands and torsos/hips, so the network can learn person-to-person contact (handshake, hug,
  push, fight), not just two separate poses.

Input (N, C=5, T=32, V, 1) from windows.stgcn_input. Runs on CUDA / ROCm / DirectML / CPU
(see devices.py). Two widths: "base" (~1.2M parameters, used on a GPU) and "small" (~0.3M, used
when training on a CPU so a retrain still finishes in a few minutes).
"""
from __future__ import annotations

import logging
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .windows import FLIP_INDEX, V, stgcn_input

log = logging.getLogger(__name__)

COCO_EDGES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
              (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
# person A joint -> person B joint (and mirrored) for the two-person graph
CROSS_EDGES = [(0, 0), (9, 5), (9, 6), (10, 5), (10, 6), (9, 9), (10, 10), (11, 11), (12, 12), (15, 11), (16, 12)]


def graph(num_person: int) -> tuple[int, list[tuple[int, int]]]:
    edges = list(COCO_EDGES)
    if num_person == 2:
        edges += [(a + V, b + V) for a, b in COCO_EDGES]
        edges += [(a, b + V) for a, b in CROSS_EDGES] + [(a + V, b) for a, b in CROSS_EDGES]
    return V * num_person, edges


def adjacency(num_nodes: int, edges: list[tuple[int, int]], center: int = 0) -> np.ndarray:
    """ST-GCN 'spatial' partitioning: (3, V, V) = root, centripetal, centrifugal."""
    adj = np.eye(num_nodes)
    for i, j in edges:
        adj[i, j] = adj[j, i] = 1
    hop = np.full((num_nodes, num_nodes), np.inf)
    reach = [np.linalg.matrix_power(adj, d) for d in range(2)]
    for d in (1, 0):
        hop[reach[d] > 0] = d
    # hop distance of every node to the centre (BFS)
    dist = np.full(num_nodes, np.inf)
    dist[center] = 0
    frontier = [center]
    while frontier:
        nxt = []
        for u in frontier:
            for v in np.nonzero(adj[u])[0]:
                if dist[v] == np.inf:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    deg = adj.sum(0)
    norm = adj / deg[None, :]
    a_root, a_close, a_far = (np.zeros_like(adj) for _ in range(3))
    for i in range(num_nodes):
        for j in range(num_nodes):
            if hop[j, i] == 0:
                a_root[j, i] = norm[j, i]
            elif hop[j, i] == 1:
                if dist[j] == dist[i]:
                    a_root[j, i] = norm[j, i]
                elif dist[j] > dist[i]:
                    a_close[j, i] = norm[j, i]
                else:
                    a_far[j, i] = norm[j, i]
    return np.stack([a_root, a_close, a_far]).astype(np.float32)


PREDICT_BATCH = 128


class GraphConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(cin, cout * k, 1)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.k, -1, t, v)  # (n,k,c,t,v)
        x = x.permute(0, 2, 3, 1, 4).reshape(n, -1, t, self.k * v)  # (n,c,t,k*v)
        return torch.matmul(x, A.reshape(self.k * v, v))  # matmul (not einsum) so DirectML works


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, dropout: float = 0.0, residual: bool = True) -> None:
        super().__init__()
        self.gcn = GraphConv(cin, cout, k)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)), nn.BatchNorm2d(cout), nn.Dropout(dropout),
        )
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        r = 0 if self.res is None else self.res(x)
        return F.relu(self.tcn(self.gcn(x, A)) + r)


class STGCN(nn.Module):
    def __init__(self, num_class: int, num_person: int = 1, in_channels: int = 5,
                 channels=(64, 64, 128, 128, 256), strides=(1, 1, 2, 1, 2), dropout: float = 0.25) -> None:
        super().__init__()
        nodes, edges = graph(num_person)
        self.register_buffer("A", torch.from_numpy(adjacency(nodes, edges)))
        k = self.A.shape[0]
        self.data_bn = nn.BatchNorm1d(in_channels * nodes)
        blocks, cin = [], in_channels
        for i, (c, s) in enumerate(zip(channels, strides)):
            blocks.append(Block(cin, c, k, s, dropout if i else 0.0, residual=i > 0))
            cin = c
        self.blocks = nn.ModuleList(blocks)
        self.importance = nn.ParameterList([nn.Parameter(torch.ones_like(self.A)) for _ in blocks])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, num_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V*M) - persons are already merged into one graph
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t)).view(n, v, c, t).permute(0, 2, 3, 1)
        for blk, imp in zip(self.blocks, self.importance):
            x = blk(x, self.A * imp)
        return self.fc(self.drop(x.mean(dim=(2, 3))))


def to_graph_input(x: np.ndarray) -> np.ndarray:
    """(N, C, T, V, M) -> (N, C, T, V*M): person m's joints become nodes m*17..m*17+16."""
    n, c, t, v, m = x.shape
    return np.ascontiguousarray(x.transpose(0, 1, 2, 4, 3).reshape(n, c, t, m * v))


def _augment(x: torch.Tensor, num_person: int) -> torch.Tensor:
    """Random mirror, scale, rotation, noise and joint dropout on a (N,C,T,V) batch."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    if flip.any():
        idx = torch.tensor([j + p * V for p in range(num_person) for j in FLIP_INDEX], device=x.device)
        xf = x[flip][:, :, :, idx].clone()
        xf[:, 0] *= -1
        xf[:, 3] *= -1
        x = x.clone()
        x[flip] = xf
    s = (0.85 + 0.3 * torch.rand(n, 1, 1, device=x.device))
    ang = (torch.rand(n, 1, 1, device=x.device) - 0.5) * (math.pi / 9)
    cos, sin = torch.cos(ang), torch.sin(ang)
    out = x.clone()
    for cx, cy in ((0, 1), (3, 4)):
        out[:, cx] = s * (cos * x[:, cx] - sin * x[:, cy])
        out[:, cy] = s * (sin * x[:, cx] + cos * x[:, cy])
    out[:, :2] += 0.02 * torch.randn_like(out[:, :2])
    keep = (torch.rand(n, 1, 1, out.shape[-1], device=x.device) > 0.05).float()
    return out * keep


WIDTHS = {"base": (64, 64, 128, 128, 256), "small": (32, 32, 64, 64, 128)}


class STGCNClassifier:
    arch = "stgcn"

    def __init__(self, classes: list[str] | None = None, num_person: int = 1, device_pref: str = "auto") -> None:
        self.classes = list(classes or [])
        self.num_person = num_person
        self.device_pref = device_pref
        self.model: STGCN | None = None
        self.device = None
        self.channels = WIDTHS["base"]
        self.train_info: dict = {}

    # ----- training -----
    def fit(self, windows: list[dict], labels: list[str], weights: np.ndarray, epochs: int = 80,
            min_steps: int = 600) -> "STGCNClassifier":
        from .devices import device_name, torch_device

        dev = torch_device(self.device_pref)
        self.min_steps = min_steps
        try:
            self._fit_on(dev, windows, labels, weights, epochs)
        except RuntimeError as e:  # e.g. an op missing on DirectML: retry on CPU rather than failing the retrain
            if str(dev) == "cpu":
                raise
            log.warning("ST-GCN training failed on %s (%s); retrying on CPU", device_name(dev), e)
            torch.manual_seed(0)
            self._fit_on(torch.device("cpu"), windows, labels, weights, epochs)
        return self

    def _fit_on(self, dev, windows, labels, weights, epochs) -> None:
        from .devices import device_name

        t0 = time.time()
        self.classes = sorted(set(labels))
        y = np.array([self.classes.index(l) for l in labels])
        X = torch.from_numpy(to_graph_input(np.stack([stgcn_input(w) for w in windows])))
        Y = torch.from_numpy(y).long()
        W = torch.from_numpy(np.asarray(weights, dtype=np.float32))
        counts = np.bincount(y, minlength=len(self.classes)).astype(np.float32)
        cls_w = torch.from_numpy(len(y) / (len(self.classes) * np.maximum(counts, 1))).float().to(dev)

        torch.manual_seed(0)
        self.channels = WIDTHS["small" if str(dev) == "cpu" else "base"]
        model = STGCN(len(self.classes), self.num_person, channels=self.channels).to(dev)
        bs = 64 if len(X) >= 256 else 32
        steps_per_epoch = max(1, math.ceil(len(X) / bs))
        epochs = max(epochs, math.ceil(self.min_steps / steps_per_epoch))  # small datasets still get enough updates
        epochs = min(epochs, 400)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per_epoch)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), bs):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                xb = _augment(X[b].to(dev), self.num_person)
                loss = F.cross_entropy(model(xb), Y[b].to(dev), weight=cls_w, reduction="none")
                loss = (loss * W[b].to(dev)).sum() / W[b].to(dev).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        model.eval()
        self.model, self.device = model, dev
        self.train_info = {"device": device_name(dev), "epochs": epochs, "width": "small" if self.channels == WIDTHS["small"] else "base",
                           "seconds": round(time.time() - t0, 1)}

    # ----- inference -----
    @torch.no_grad()
    def predict_proba(self, windows: list[dict]) -> np.ndarray:
        """Average of the window and its mirror image (test-time augmentation)."""
        from .windows import mirror

        x = to_graph_input(np.stack([stgcn_input(w) for w in windows] + [stgcn_input(mirror(w)) for w in windows]))
        # in chunks: evaluating a whole holdout set in one batch needs >1.6 GB of activations (8 GB GPUs run out)
        p = np.concatenate([F.softmax(self.model(torch.from_numpy(x[i:i + PREDICT_BATCH]).to(self.device)), dim=1).float().cpu().numpy()
                            for i in range(0, len(x), PREDICT_BATCH)])
        n = len(windows)
        return (p[:n] + p[n:]) / 2

    def save(self, folder) -> None:
        torch.save({"state": {k: v.cpu() for k, v in self.model.state_dict().items()}, "classes": self.classes,
                    "num_person": self.num_person, "channels": list(self.channels), "train_info": self.train_info},
                   folder / "model.pt")

    @classmethod
    def load(cls, folder, device_pref: str = "auto") -> "STGCNClassifier":
        from .devices import torch_device

        ck = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
        self = cls(ck["classes"], ck["num_person"], device_pref)
        self.train_info = ck.get("train_info", {})
        self.channels = tuple(ck.get("channels", WIDTHS["base"]))
        model = STGCN(len(self.classes), self.num_person, channels=self.channels)
        model.load_state_dict(ck["state"])
        dev = torch_device(device_pref)
        try:
            model.to(dev).eval()
            with torch.no_grad():
                model(torch.zeros(1, 5, 32, V * self.num_person, device=dev))
        except RuntimeError:
            dev = torch.device("cpu")
            model.to(dev).eval()
        self.model, self.device = model, dev
        return self
