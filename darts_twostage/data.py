"""CIFAR and ImageNet16 batches, reproducible class-balanced splits, training-only augmentation."""

import hashlib
import os
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

DIR = "cifar-10-batches-bin"
CLASSES = {"cifar10": 10, "cifar100": 100, "imagenet16-120": 120}
STATS = {
    "cifar10": ((.4914, .4822, .4465), (.2470, .2435, .2616)),
    "cifar100": ((.5071, .4867, .4408), (.2675, .2565, .2761)),
    "imagenet16-120": ((.4811, .4575, .4079), (.2479, .2402, .2552)),
}
# Original downsampled ImageNet16 batches, as distributed for xautodl.
VAL_MD5 = "3410e3017fdaefba8d5073aaa65e4bd6"
IMAGENET_MD5 = [
    "27846dcaa50de8e21a7d1a35f30f0e91", "c7254a054e0e795c69120a5727050e3f",
    "4333d3df2e5ffb114b05d2ffc19b1e87", "1620cdf193304f4a92677b695d70d10f",
    "348b3c2fdbb3940c4e9e834affd3b18d", "6e765307c242a1b3d7d5ef9139b48945",
    "564926d8cbf8fc4818ba23d2faac7564", "f4755871f718ccb653440b9dd0ebac66",
    "bb6dd660c38c58552125b1a92f86b5d4", "8f03f34ac4b42271a294f91bf480f29b",
]


def checksum(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(root: Path, download=False, dataset="cifar10"):
    if dataset == "imagenet16-120":
        return
    if dataset == "cifar100":
        filename = "cifar-100-binary.tar.gz"
        md5 = "03b5dce01913d631647c71ecec9e9cb8"
        target = root / "cifar-100-binary"
        files = {"train.bin": 50000*3074, "test.bin": 10000*3074}
    else:
        filename = "cifar-10-binary.tar.gz"
        md5 = "c32a1d4ab5d03f1284b67883e8d87530"
        target = root / DIR
        files = {f"data_batch_{i}.bin": 30730000 for i in range(1, 6)}
        files["test_batch.bin"] = 30730000
    url = "https://www.cs.toronto.edu/~kriz/" + filename
    if dataset == "cifar10" and (root / "cifar-10-batches-py").is_dir() and not target.exists():
        return
    if dataset == "cifar100" and (root / "cifar-100-python").is_dir() and not target.exists():
        return
    if all((target / f).is_file() and (target / f).stat().st_size == size for f, size in files.items()):
        return
    archive = root / filename
    if not archive.is_file() and download:
        root.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".download")
        print(f"Downloading {url}", flush=True)
        urllib.request.urlretrieve(url, part)
        if checksum(part, "md5") != md5:
            raise ValueError("CIFAR archive did not pass the published MD5 check")
        os.replace(part, archive)
    if not archive.is_file():
        raise FileNotFoundError(f"Put {filename} in {root} or use train --download")
    if checksum(archive, "md5") != md5:
        raise ValueError("Corrupted CIFAR archive")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if name in files and m.isfile() and m.size == files[name]:
                part = target / (name + ".part")
                with tar.extractfile(m) as source:
                    part.write_bytes(source.read())
                os.replace(part, target / name)
                del files[name]
    if files:
        raise ValueError(f"Incomplete CIFAR archive, missing {files}")


def read_imagenet16(root, test):
    folder = root / "ImageNet16" if (root / "ImageNet16").is_dir() else root
    files = [(f"train_data_batch_{i}", h) for i, h in enumerate(IMAGENET_MD5, 1)]
    if test:
        files = [("val_data", VAL_MD5)]
    images, targets = [], []
    for name, md5 in files:
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"Provide the original ImageNet16 batches. Missing {path}")
        if checksum(path, "md5") != md5:
            raise ValueError(f"Unexpected ImageNet16 batch checksum for {path}")
        with path.open("rb") as source:
            batch = pickle.load(source, encoding="latin1")
        labels = np.asarray(batch["labels"], dtype=np.int64)
        keep = (labels >= 1) & (labels <= 120)
        images.append(batch["data"][keep].reshape(-1, 3, 16, 16))
        targets.append(labels[keep] - 1)
    return torch.from_numpy(np.concatenate(images)), torch.from_numpy(np.concatenate(targets))


def read_data(root, dataset, test=False):
    if dataset == "imagenet16-120":
        return read_imagenet16(root, test)
    if dataset == "cifar100":
        folder = root / "cifar-100-binary"
        if not folder.exists() and (root / "cifar-100-python").is_dir():
            from torchvision.datasets import CIFAR100
            ds = CIFAR100(root=str(root), train=not test, download=False)
            return (torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(),
                    torch.tensor(ds.targets, dtype=torch.long))
        path = folder / ("test.bin" if test else "train.bin")
        rows = torch.from_numpy(np.fromfile(path, dtype=np.uint8).reshape(-1, 3074))
        return rows[:, 2:].reshape(-1, 3, 32, 32), rows[:, 1].long()
    if dataset != "cifar10":
        raise ValueError(dataset)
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


def split(labels, nvalid, seed, train_limit=None, classes=10):
    if nvalid < classes or nvalid % classes or nvalid >= len(labels):
        raise ValueError("Validation size must be a positive multiple of the class count smaller than train set")
    gen = torch.Generator().manual_seed(seed)
    train, valid = [], []
    for c in range(classes):
        idx = (labels == c).nonzero().flatten()
        if len(idx) <= nvalid // classes:
            raise ValueError(f"Not enough training examples for class {c}")
        idx = idx[torch.randperm(len(idx), generator=gen)]
        valid.append(idx[:nvalid // classes])
        train.append(idx[nvalid // classes:])
    train, valid = torch.cat(train), torch.cat(valid)
    train = train[torch.randperm(len(train), generator=gen)]
    valid = valid[torch.randperm(len(valid), generator=gen)]
    if train_limit is not None:
        if not 1 <= train_limit <= len(train):
            raise ValueError("Invalid training subset size")
        train = train[:train_limit]
    return train, valid


class Images(Dataset):
    def __init__(self, data, indices, augment, dataset):
        self.mean, self.std = [torch.tensor(x)[:, None, None] for x in STATS[dataset]]
        self.images, self.labels = data
        self.indices = indices
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        idx = self.indices[index]
        image = self.images[idx].float().div_(255)
        if self.augment:
            side = image.size(-1)
            pad = side // 8
            i, j = torch.randint(0, 2*pad+1, (2,)).tolist()
            image = F.pad(image, (pad,)*4, mode="reflect")[:, i:i+side, j:j+side]
            if torch.rand(()) < .5:
                image = image.flip(2)
        return (image - self.mean) / self.std, self.labels[idx]


def loader(data, indices, batch_size, workers=0, augment=False, seed=0, dataset="cifar10"):
    return DataLoader(Images(data, indices, augment, dataset), batch_size=batch_size, shuffle=augment,
                      num_workers=workers, generator=torch.Generator().manual_seed(seed),
                      persistent_workers=bool(workers and not augment), drop_last=False)
