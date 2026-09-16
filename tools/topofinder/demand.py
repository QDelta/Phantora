"""Traffic demand. AllReduce pairs are relabelable; model-parallel pairs are not."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["AllReduceGroup", "Demand"]


@dataclass(frozen=True)
class AllReduceGroup:

    members: tuple[int, ...]
    bytes_per_host: float

    @property
    def group_size(self) -> int:
        return len(self.members)

    @property
    def wire_bytes(self) -> float:
        g = self.group_size
        if g < 2:
            return 0.0
        return 2.0 * (g - 1) * self.bytes_per_host


@dataclass
class Demand:

    nhosts: int
    allreduce: list[AllReduceGroup] = field(default_factory=list)
    mp: np.ndarray | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.mp is None:
            self.mp = np.zeros((self.nhosts, self.nhosts), dtype=float)
        else:
            self.mp = np.asarray(self.mp, dtype=float)
            if self.mp.shape != (self.nhosts, self.nhosts):
                raise ValueError(
                    f"mp matrix must be {self.nhosts}x{self.nhosts}, "
                    f"got {self.mp.shape}"
                )
            np.fill_diagonal(self.mp, 0.0)

        for grp in self.allreduce:
            for m in grp.members:
                if not 0 <= m < self.nhosts:
                    raise ValueError(
                        f"AllReduce member {m} is outside 0..{self.nhosts - 1}"
                    )

    @property
    def allreduce_wire_bytes(self) -> float:
        return sum(g.wire_bytes for g in self.allreduce)

    @property
    def mp_wire_bytes(self) -> float:
        return float(self.mp.sum())

    @property
    def mp_over_allreduce(self) -> float:
        ar = self.allreduce_wire_bytes
        if ar == 0.0:
            return float("inf") if self.mp_wire_bytes > 0 else 0.0
        return self.mp_wire_bytes / ar

    def allreduce_by_group_size(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for g in self.allreduce:
            out[g.group_size] = out.get(g.group_size, 0.0) + g.wire_bytes
        return out

    def to_json(self) -> dict:
        return {
            "nhosts": self.nhosts,
            "source": self.source,
            "allreduce": [
                {"members": list(g.members), "bytes_per_host": g.bytes_per_host}
                for g in self.allreduce
            ],
            "mp": [
                {"src": int(s), "dst": int(d), "bytes": float(self.mp[s, d])}
                for s, d in zip(*np.nonzero(self.mp))
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Demand":
        raw = json.loads(Path(path).read_text())
        n = raw["nhosts"]
        mp = np.zeros((n, n), dtype=float)
        for e in raw.get("mp", []):
            mp[e["src"], e["dst"]] = e["bytes"]
        return cls(
            nhosts=n,
            allreduce=[
                AllReduceGroup(tuple(g["members"]), g["bytes_per_host"])
                for g in raw.get("allreduce", [])
            ],
            mp=mp,
            source=raw.get("source", ""),
        )

    @classmethod
    def data_parallel(cls, nhosts: int, model_bytes: float) -> "Demand":
        return cls(
            nhosts=nhosts,
            allreduce=[AllReduceGroup(tuple(range(nhosts)), model_bytes)],
            source=f"synthetic data-parallel, {model_bytes:.3g} B model",
        )

    @classmethod
    def with_uniform_alltoall(
        cls, nhosts: int, model_bytes: float, alltoall_bytes_per_pair: float
    ) -> "Demand":
        mp = np.full((nhosts, nhosts), float(alltoall_bytes_per_pair))
        np.fill_diagonal(mp, 0.0)
        return cls(
            nhosts=nhosts,
            allreduce=[AllReduceGroup(tuple(range(nhosts)), model_bytes)],
            mp=mp,
            source=(
                f"synthetic data-parallel + uniform all-to-all, "
                f"{model_bytes:.3g} B model, {alltoall_bytes_per_pair:.3g} B/pair"
            ),
        )

    @classmethod
    def with_expert_parallel(
        cls,
        nhosts: int,
        model_bytes: float,
        ep_group_size: int,
        alltoall_bytes_per_pair: float,
    ) -> "Demand":
        if nhosts % ep_group_size != 0:
            raise ValueError(
                f"ep_group_size {ep_group_size} does not divide nhosts {nhosts}"
            )
        mp = np.zeros((nhosts, nhosts), dtype=float)
        for start in range(0, nhosts, ep_group_size):
            grp = slice(start, start + ep_group_size)
            mp[grp, grp] = float(alltoall_bytes_per_pair)
        np.fill_diagonal(mp, 0.0)
        return cls(
            nhosts=nhosts,
            allreduce=[AllReduceGroup(tuple(range(nhosts)), model_bytes)],
            mp=mp,
            source=(
                f"synthetic data-parallel + expert-parallel all-to-all, "
                f"{model_bytes:.3g} B model, EP group {ep_group_size}, "
                f"{alltoall_bytes_per_pair:.3g} B/pair"
            ),
        )
