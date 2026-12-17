"""CIFAR-10 binary files, reproducible class-balanced splits, training-only augmentation."""

import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ARCHIVE = "cifar-10-binary.tar.gz"
URL = "https://www.cs.toronto.edu/~kriz/" + ARCHIVE
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
DIR = "cifar-10-batches-bin"
MEAN = torch.tensor([.4914, .4822, .4465])[:, None, None]
STD = torch.tensor([.2470, .2435, .2616])[:, None, None]


def checksum(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(root: Path, download=False):
    """Unpack only the six known regular files, never external archive paths."""
    files = [f"data_batch_{i}.bin" for i in range(1, 6)] + ["test_batch.bin"]
    target = root / DIR
    if all((target / f).is_file() and (target / f).stat().st_size == 30730000 for f in files):
        return
    archive = root / ARCHIVE
    if not archive.is_file() and download:
        root.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".download")
        print(f"Downloading {URL}", flush=True)
        urllib.request.urlretrieve(URL, part)
        if checksum(part, "md5") != MD5:
            raise ValueError("CIFAR-10 archive did not pass the published MD5 check")
        os.replace(part, archive)
    if not archive.is_file():
        raise FileNotFoundError(f"Put {ARCHIVE} in {root} or use train --download")
    if checksum(archive, "md5") != MD5:
        raise ValueError("Corrupted CIFAR-10 archive")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if name in files and m.isfile() and m.size == 30730000:
                part = target / (name + ".part")
                with tar.extractfile(m) as source:
                    part.write_bytes(source.read())
                os.replace(part, target / name)
                files.remove(name)
    if files:
        raise ValueError(f"Incomplete CIFAR-10 archive, missing {files}")


def read_cifar(root: Path, test=False):
    """Support the official binary release and an existing torchvision CIFAR-10 directory."""
    if (root / "cifar-10-batches-py").is_dir() and not (root / DIR).is_dir():
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(root=str(root), train=not test, download=False)
        return (torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(),
                torch.tensor(ds.targets, dtype=torch.long))
    names = ["test_batch.bin"] if test else [f"data_batch_{i}.bin" for i in range(1, 6)]
    data = np.empty((len(names) * 10000, 3073), dtype=np.uint8)
    for i, name in enumerate(names):
        data[i*10000:(i+1)*10000] = np.fromfile(root / DIR / name, dtype=np.uint8).reshape(10000, 3073)
    rows = torch.from_numpy(data)
    return rows[:, 1:].reshape(-1, 3, 32, 32), rows[:, 0].long()


def split(labels, nvalid, seed, train_limit=None):
    if nvalid < 10 or nvalid % 10 or nvalid >= len(labels):
        raise ValueError("Validation size must be a positive multiple of ten smaller than train set")
    gen = torch.Generator().manual_seed(seed)
    train, valid = [], []
    for c in range(10):
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=gen)]
        valid.append(idx[:nvalid // 10])
        train.append(idx[nvalid // 10:])
    train, valid = torch.cat(train), torch.cat(valid)
    train = train[torch.randperm(len(train), generator=gen)]
    valid = valid[torch.randperm(len(valid), generator=gen)]
    if train_limit is not None:
        if not 1 <= train_limit <= len(train):
            raise ValueError("Invalid training subset size")
        train = train[:train_limit]
    return train, valid


class Images(Dataset):
    def __init__(self, data, indices, augment):
        self.images, self.labels = data
        self.indices = indices
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        idx = self.indices[index]
        image = self.images[idx].float().div_(255)
        if self.augment:
            i, j = torch.randint(0, 9, (2,)).tolist()
            image = F.pad(image, (4, 4, 4, 4), mode="reflect")[:, i:i+32, j:j+32]
            if torch.rand(()) < .5:
                image = image.flip(2)
        return (image - MEAN) / STD, self.labels[idx]


def loader(data, indices, batch_size, workers=0, augment=False, seed=0):
    return DataLoader(Images(data, indices, augment), batch_size=batch_size, shuffle=augment,
                      num_workers=workers, generator=torch.Generator().manual_seed(seed),
                      persistent_workers=bool(workers and not augment), drop_last=False)
