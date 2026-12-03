from __future__ import annotations
import gzip
import struct
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pruning.paths import BASELINE_CACHE, CHECKPOINTS
from pruning.models.base import TorchProblem
from pruning.evaluation import classification_metrics, supervised_losses, tensor_batches
from pruning.nnprune.canonicalize.mlp import canonicalize_linear_chain
DATA = BASELINE_CACHE / "berman/mnist"
CHECKPOINT = CHECKPOINTS / "berman/simplenn_mnist_official.pt"


class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 10))

    def forward(self, x):
        return self.net(x.flatten(1))


def _idx(path, images):
    with gzip.open(path, "rb") as stream:
        if images:
            _, n, h, w = struct.unpack(">IIII", stream.read(16))
            value = torch.frombuffer(bytearray(stream.read()), dtype=torch.uint8)
            return value.reshape(n, 1, h, w).float().div_(255).sub_(.1307).div_(.3081)
        _, n = struct.unpack(">II", stream.read(8))
        return torch.frombuffer(bytearray(stream.read()), dtype=torch.uint8).long()


def mnist():
    train = (_idx(DATA / "train-images-idx3-ubyte.gz", True),
             _idx(DATA / "train-labels-idx1-ubyte.gz", False))
    test = (_idx(DATA / "t10k-images-idx3-ubyte.gz", True),
            _idx(DATA / "t10k-labels-idx1-ubyte.gz", False))
    return train, test


def model(device):
    net = SimpleNN().to(device)
    net.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    return net.eval().requires_grad_(False)


def linears(net):
    return net.net[0], net.net[2], net.net[4]


def nonzero(net):
    return sum(int(torch.count_nonzero(p)) for p in net.parameters())


@torch.inference_mode()
def canonicalize(net):
    canonicalize_linear_chain(linears(net), (torch.relu, torch.relu))


def test_splits(cfg, count):
    """Disjoint selection, validation and reporting indices into the MNIST test set."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(cfg.benchmark.validation_split_seed))
    a, b = cfg.benchmark.validation_a, cfg.benchmark.validation_b
    return {"selection": order[:a], "validation": order[a:a + b], "reporting": order[a + b:]}


class MnistProblem(TorchProblem):
    dataset_name = "MNIST"

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.runtime.device)
        super().__init__(model(self.device))
        self.train, test = mnist()
        self.splits = {name: tensor_batches((test[0][ids], test[1][ids]), cfg.benchmark.batch_size)
                       for name, ids in test_splits(cfg, len(test[0])).items()}
        self.total = sum(value.numel() for value in self.model.parameters())
        self.initial_nonzero = nonzero(self.model)

    def remaining(self):
        if "pruned_coordinates" in self.extra:
            return self.masked_remaining()
        return self.total - self.initial_nonzero + nonzero(self.model)

    def fisher_data(self, count, seed):
        generator = torch.Generator(device=self.train[0].device).manual_seed(seed)
        indices = torch.randperm(len(self.train[0]), generator=generator, device=self.train[0].device)[:count]
        return tuple(value[indices].to(self.device) for value in self.train)

    def inference_inputs(self, batch_size):
        loader = DataLoader(self.splits["reporting"].dataset, batch_size=batch_size,
                            generator=torch.Generator().manual_seed(0))
        x, _ = next(iter(loader))
        return (x,), {}

    def losses(self, split):
        estimation = self.cfg.branch.get("estimation", {})
        return supervised_losses(self.model, self.splits[split], self.device, self.cfg.benchmark.batch_size,
                                 likelihood=estimation.get("likelihood", "auto"), variance=estimation.get("variance", 1.))

    def metrics(self, split):
        if self.cfg.branch.get("estimation", {}).get("likelihood", "auto") == "gaussian":
            return {}
        return classification_metrics(self.model, self.splits[split], self.device)

    def split_metadata(self, split):
        return {"dataset": self.dataset_name, "split": split, "count": len(self.splits[split].dataset),
                "seed": self.cfg.benchmark.validation_split_seed}
