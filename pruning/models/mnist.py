from __future__ import annotations
import gzip
import struct
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pruning.paths import BASELINE_CACHE, CHECKPOINTS, ROOT
from pruning.models.base import TorchProblem
from pruning.evaluation import classification_metrics, supervised_losses, tensor_batches
DATA = BASELINE_CACHE / "berman/mnist"
CHECKPOINT = CHECKPOINTS / "berman/simplenn_mnist_official.pt"


class SimpleNN(nn.Module):
    def __init__(self, hidden_sizes=(64, 64), bias=True):
        super().__init__()
        first, second = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(784, first, bias=bias), nn.ReLU(), nn.Linear(first, second, bias=bias), nn.ReLU(),
            nn.Linear(second, 10, bias=bias))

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


def nonzero(net):
    return sum(int(torch.count_nonzero(p)) for p in net.parameters())


def test_splits(benchmark, count):
    """Disjoint selection, validation and reporting indices into the MNIST test set."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(benchmark.validation_split_seed))
    a, b = benchmark.validation_a, benchmark.validation_b
    return {"selection": order[:a], "validation": order[a:a + b], "reporting": order[a + b:]}


class MnistProblem(TorchProblem):
    dataset_name = "MNIST"

    def __init__(self, benchmark, *, device, likelihood="auto", variance=1.):
        self.benchmark, self.likelihood, self.variance = benchmark, likelihood, variance
        self.device = torch.device(device)
        net = SimpleNN(benchmark.get("hidden_sizes", (64, 64)), benchmark.get("bias", True)).to(self.device)
        if benchmark.name == "mnist_chita":
            checkpoint = torch.load(ROOT / benchmark.checkpoint, map_location=self.device, weights_only=False)
            state = {f"net.{2 * index}.weight": checkpoint["model_state_dict"][f"module.fc{index + 1}._layer.weight"]
                     for index in range(3)}
        else:
            state = torch.load(CHECKPOINT, map_location=self.device, weights_only=True)
        net.load_state_dict(state)
        super().__init__(net.eval().requires_grad_(False))
        data = BASELINE_CACHE / "chita/MNIST/raw" if benchmark.name == "mnist_chita" else DATA
        self.train = (_idx(data / "train-images-idx3-ubyte.gz", True),
                      _idx(data / "train-labels-idx1-ubyte.gz", False))
        test = (_idx(data / "t10k-images-idx3-ubyte.gz", True),
                _idx(data / "t10k-labels-idx1-ubyte.gz", False))
        self.splits = {name: tensor_batches((test[0][ids], test[1][ids]), benchmark.batch_size)
                       for name, ids in test_splits(benchmark, len(test[0])).items()}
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
        return supervised_losses(self.model, self.splits[split], self.device, self.benchmark.batch_size,
                                 likelihood=self.likelihood, variance=self.variance)

    def metrics(self, split):
        if self.likelihood == "gaussian":
            return {}
        return classification_metrics(self.model, self.splits[split], self.device)

    def split_metadata(self, split):
        return {"dataset": self.dataset_name, "split": split, "count": len(self.splits[split].dataset),
                "seed": self.benchmark.validation_split_seed}
