"""The scenario's datasets: downloaded into a cache directory, pinned by size and sha256.

A file whose size or checksum differs from the pin is an error, never data: a changed file
must not move the numbers (the images are pinned by digest for the same reason). A download
stops one byte past the pinned size, so a longer file fails the pin without filling the disk.

* SIFT1M, 128 d: the texmex corpus' sift.tar.gz, from FalkorDB's bucket beside the perf VMs:
  a copy, byte for byte, of the corpus' own (ftp://ftp.irisa.fr/local/texmex/corpus/), which
  its publisher serves over plain FTP only. Its authors waived all rights to it (CC0 1.0, on
  http://corpus-texmex.irisa.fr/). base (1,000,000, in the corpus' order), learn (100,000:
  the vectors written after the load), query (10,000).
* Cohere 1M, 768 d: VectorDBBench's cohere_medium_1m, from its publisher's S3 bucket over
  HTTPS: no license for it was found, so FalkorDB keeps no copy. shuffle_train.parquet
  (1,000,000, the order VectorDBBench loads), test.parquet (1,000 queries). Its checks only
  measure recall, so it needs no learn set. The checksums are from the downloads behind
  #4030's measurements; on 2026-12-17 test.parquet's was checked again and shuffle_train's
  1,000,000 rows of `emb` were read from its footer.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BUCKET_URL = "https://storage.googleapis.com/falkordb-benchmark-datasets/vector/"
COHERE_URL = "https://s3.us-west-2.amazonaws.com/assets.zilliz.com/benchmark/cohere_medium_1m/"


class DataError(RuntimeError):
    """A download failed, or a file is not the pinned one."""


@dataclass(frozen=True)
class File:
    url: str
    size: int
    sha256: str

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[1]


@dataclass(frozen=True)
class Dataset:
    name: str
    dim: int
    files: tuple[File, ...]


DATASETS = {
    "sift": Dataset(
        "sift",
        128,
        (
            File(
                BUCKET_URL + "sift.tar.gz",
                168_280_445,
                "92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a",
            ),
        ),
    ),
    "cohere": Dataset(
        "cohere",
        768,
        (
            File(
                COHERE_URL + "shuffle_train.parquet",
                3_134_418_448,
                "023b16f7abafecda7c790a25f6eb3837367070f6ea8837be1f986fbd302ccf21",
            ),
            File(
                COHERE_URL + "test.parquet",
                3_133_165,
                "a2ec76c907da22e5533ce31c1105e4fd4d3c4597915a7771d5e41897a95ecbed",
            ),
        ),
    ),
}


@dataclass
class Vectors:
    base: np.ndarray  # (n, d) float32, loaded in this order
    extra: np.ndarray  # (m, d) float32, never in the load: the writes after it
    queries: np.ndarray  # (q, d) float32


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


TRIES = 3


def copy(src, dst, most: int) -> None:
    """`src` into `dst`, `most` bytes at most."""
    while most > 0 and (chunk := src.read(min(1 << 20, most))):
        dst.write(chunk)
        most -= len(chunk)


def fetch(file: File, cache: Path) -> Path:
    """The pinned file in `cache`, downloaded once; checked every time it is used. A download
    goes to a file of its own and takes the cached name only once it matches the pin; a cached
    file that does not match is fetched again."""
    path = cache / file.name
    if path.is_file() and pinned(path, file) is None:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=cache, prefix=f"{file.name}.", suffix=".part")
    part = Path(name)
    try:
        for attempt in range(TRIES):  # a stalled read times out, then tries again from the start
            try:
                with urllib.request.urlopen(file.url, timeout=60) as src, part.open("wb") as dst:
                    copy(src, dst, file.size + 1)  # one byte past the pin tells a longer file
                break
            except OSError as exc:
                if attempt == TRIES - 1:
                    raise DataError(f"downloading {file.url} failed {TRIES} times: {exc}") from exc
                time.sleep(10)
        if (why := pinned(part, file)) is not None:
            raise DataError(f"{file.url}: {why}")
        part.replace(path)
    finally:
        os.close(fd)
        part.unlink(missing_ok=True)
    return path


def pinned(path: Path, file: File) -> str | None:
    """None when the file is the pinned one; else what it is instead."""
    size, digest = path.stat().st_size, sha256(path)
    if (size, digest) != (file.size, file.sha256):
        return f"{size} B sha256 {digest}, pinned {file.size} B {file.sha256}"
    return None


def fvecs(raw: bytes, dim: int) -> np.ndarray:
    """texmex's .fvecs: per vector an int32 dimension, then that many float32."""
    words = np.frombuffer(raw, dtype="<i4").reshape(-1, dim + 1)
    if not (words[:, 0] == dim).all():
        raise DataError(f"an .fvecs row is not {dim}-dimensional")
    return words[:, 1:].copy().view("<f4")


def parquet(path: Path, dim: int) -> np.ndarray:
    import pyarrow.parquet as pq  # the vector group's; only Cohere needs it

    column = pq.read_table(path, columns=["emb"]).column("emb").combine_chunks()
    values = column.values.to_numpy(zero_copy_only=False).astype("<f4", copy=False)
    if values.size != len(column) * dim:
        raise DataError(f"{path.name}: not {len(column)} rows of {dim}")
    return values.reshape(len(column), dim)


def load(name: str, cache: Path) -> Vectors:
    dataset = DATASETS[name]
    paths = [fetch(f, cache) for f in dataset.files]
    if name == "sift":
        with tarfile.open(paths[0]) as tar:
            part = {
                m: tar.extractfile(f"sift/sift_{m}.fvecs").read()
                for m in ("base", "learn", "query")
            }
        return Vectors(*(fvecs(part[m], dataset.dim) for m in ("base", "learn", "query")))
    base, queries = (parquet(p, dataset.dim) for p in paths)
    return Vectors(base, np.empty((0, dataset.dim), "<f4"), queries)
