from __future__ import annotations

from pathlib import Path
import torch


class Store:
    """Tensors kept in memory, or spilled to a scratch directory when a model's factors exceed memory."""
    def __init__(self, directory: Path | None = None):
        self.directory, self.items = directory, {}

    def __setitem__(self, key, value):
        if self.directory is None:
            self.items[key] = value
        else:
            path = self.items.get(key, self.directory / f"{len(self.items)}.pt")
            torch.save(value, path)
            self.items[key] = path

    def get(self, key, device):
        value = self.items[key]
        return value if self.directory is None else torch.load(value, map_location=device, weights_only=True)

    def __contains__(self, key):
        return key in self.items


def kth(chunks, rank, *, chunk_size=8_000_000):
    """Smallest threshold whose count of finite values reaches `rank`.

    `chunks()` yields score tensors and is called once per radix pass, so the scores can
    live on disk; the histogram lives on the device of the first chunk. Float64 bits become order-preserving
    unsigned keys: positives flip the sign bit, negatives flip all."""
    prefix, sign, device = 0, -(1 << 63), None
    for shift in range(56, -1, -8):
        histogram = None
        for values in chunks():
            device = device or values.device
            histogram = torch.zeros(256, dtype=torch.int64, device=device) if histogram is None else histogram
            for value in values.flatten().split(chunk_size):
                bits = value.to(device=device, dtype=torch.float64).view(torch.int64)
                keys = bits ^ ((bits >> 63) | sign)
                eligible = value.to(device).isfinite()
                if shift < 56:
                    eligible &= ((keys >> (shift + 8)) & ((1 << (56 - shift)) - 1)) == (prefix >> (shift + 8))
                histogram += torch.bincount((keys[eligible] >> shift) & 255, minlength=256)
        cumulative = (histogram if histogram is not None else torch.zeros(256, dtype=torch.int64)).cumsum(0)
        if rank > int(cumulative[-1]):
            raise ValueError("Requested removal exceeds the eligible candidates")
        bucket = int(torch.searchsorted(cumulative, cumulative.new_tensor(rank)))
        rank -= int(cumulative[bucket - 1]) if bucket else 0
        prefix |= bucket << shift
    key = prefix - (1 << 64) if prefix >= 1 << 63 else prefix
    return float(torch.tensor(key ^ sign if key < 0 else ~key, dtype=torch.int64).view(torch.float64))
