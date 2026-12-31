"""Synthetic screenshot generators for offline tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def make_pattern_png(path: Path, kind: str, size: int = 64) -> Path:
    """Create a deterministic, visually distinct PNG image for testing visual metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:size, 0:size]
    arr = np.zeros((size, size, 3), dtype=np.uint8)

    if kind == "start":
        arr[:, :] = (20, 40, 120)
        arr[8:24, 8:56] = (230, 230, 230)
    elif kind == "menu":
        arr[:, :] = (240, 240, 240)
        arr[:, 0:22] = (30, 30, 30)
        arr[12:18, 28:58] = (180, 40, 40)
    elif kind == "branch_a":
        mask = ((x // 8) + (y // 8)) % 2 == 0
        arr[mask] = (250, 200, 30)
        arr[~mask] = (30, 60, 40)
    elif kind == "branch_b":
        mask = (y // 6) % 2 == 0
        arr[mask] = (40, 180, 220)
        arr[~mask] = (90, 20, 110)
    elif kind == "confirm":
        arr[:, :] = (245, 245, 245)
        arr[20:44, 14:50] = (20, 150, 60)
        arr[28:36, 22:42] = (255, 255, 255)
    elif kind == "goal":
        mask = ((x - size // 2) ** 2 + (y - size // 2) ** 2) <= (size // 3) ** 2
        arr[:, :] = (20, 20, 25)
        arr[mask] = (40, 220, 90)
    elif kind == "detour_1":
        mask = (x // 6) % 2 == 0
        arr[mask] = (220, 50, 50)
        arr[~mask] = (250, 240, 180)
    elif kind == "detour_2":
        mask = (np.abs(x - y) < 8) | (np.abs((size - 1 - x) - y) < 8)
        arr[:, :] = (100, 30, 140)
        arr[mask] = (255, 255, 255)
    elif kind == "outlier":
        arr[:, :] = (180, 110, 20)
        arr[0:32, 0:32] = (10, 10, 10)
        arr[32:64, 32:64] = (240, 240, 240)
    else:
        raise ValueError(f"Unknown pattern kind: {kind}")

    Image.fromarray(arr, mode="RGB").save(path)
    return path


def write_trace_dir(base_dir: Path, name: str, patterns: list[str]) -> Path:
    """Write a trace folder containing step_0.png .. step_{k-1}.png."""
    trace_dir = base_dir / name
    trace_dir.mkdir(parents=True, exist_ok=True)
    for idx, kind in enumerate(patterns):
        make_pattern_png(trace_dir / f"step_{idx}.png", kind)
    return trace_dir
