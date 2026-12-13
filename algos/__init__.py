"""Algorithm registry for causal bar-by-bar trading algorithms."""

from __future__ import annotations

from typing import Any

from algos.base import BarAlgo
from algos.renko_mtrend import RenkoBarResult, RenkoMtrendState

ALGOS: dict[str, type[BarAlgo]] = {
    "renko_mtrend": RenkoMtrendState,
}


def register_algo(name: str, cls: type[BarAlgo]) -> None:
    """Register a new algorithm class under ``name``."""
    ALGOS[name] = cls


def get_algo(name: str, **kwargs: Any) -> BarAlgo:
    """Instantiate a registered algorithm by name."""
    if name not in ALGOS:
        available = ", ".join(sorted(ALGOS))
        raise KeyError(f"Unknown algo {name!r}. Available: {available}")
    return ALGOS[name](**kwargs)


def list_algos() -> list[str]:
    """Return sorted names of all registered algorithms."""
    return sorted(ALGOS)


__all__ = [
    "ALGOS",
    "BarAlgo",
    "RenkoBarResult",
    "RenkoMtrendState",
    "get_algo",
    "list_algos",
    "register_algo",
]
