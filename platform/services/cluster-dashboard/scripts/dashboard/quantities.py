"""Kubernetes quantities (CPU, memory, plain numbers) as numbers."""
from __future__ import annotations


def cpu_m(s) -> int:
    """Kubernetes CPU quantity -> millicores (0 if unparseable)."""
    s = str(s or "0").strip()
    try:
        if s.endswith("m"):
            return int(float(s[:-1]))
        if s.endswith("n"):
            return int(float(s[:-1]) / 1e6)
        if s.endswith("u"):
            return int(float(s[:-1]) / 1e3)
        return int(float(s) * 1000)
    except ValueError:
        return 0


def mem_mi(s) -> int:
    """Kubernetes memory quantity -> MiB (0 if unparseable)."""
    s = str(s or "0").strip()
    for u, f in (("Ki", 1 / 1024), ("Mi", 1.0), ("Gi", 1024.0), ("Ti", 1048576.0),
                 ("K", 0.000953674), ("M", 0.953674), ("G", 953.674)):
        if s.endswith(u):
            try:
                return int(float(s[:-len(u)]) * f)
            except ValueError:
                return 0
    try:
        return int(float(s) / 1048576)
    except ValueError:
        return 0


def quantity(q) -> float:
    """Kubernetes quantity such as '144', '900m' -> float (0.0 if unparseable)."""
    s = str(q if q is not None else "0").strip()
    try:
        if s.endswith("m"):
            return float(s[:-1]) / 1000.0
        return float(s)
    except ValueError:
        return 0.0


def _int_or(value, default):
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default
