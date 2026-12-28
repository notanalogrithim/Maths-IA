"""Meeting-place utilities for the Maths IA.

This module implements the two main objective functions discussed in the IA:

1. Min-sum objective: the geometric median minimises total travel distance.
2. Min-max objective: the minimax point minimises the greatest distance to any friend.

The implementation intentionally avoids SciPy so it runs in a basic Python setup.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def as_points(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Convert a list-like of 2D points to a float NumPy array."""
    arr = np.asarray(list(points), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Expected a list of 2D points like [(x, y), ...].")
    if arr.shape[0] == 0:
        raise ValueError("At least one point is required.")
    return arr


def geometric_median(points: Iterable[Sequence[float]], tol: float = 1e-10, max_iter: int = 1000) -> np.ndarray:
    """Return the geometric median using the Weiszfeld algorithm.

    This is the exact point that minimises the sum of Euclidean distances to all points.
    """
    pts = as_points(points)
    x = pts.mean(axis=0)

    for _ in range(max_iter):
        distances = np.linalg.norm(pts - x, axis=1)
        mask = distances > tol

        if not np.any(mask):
            return x

        weights = np.where(mask, 1.0 / distances, 0.0)
        new_x = (weights[:, None] * pts).sum(axis=0) / weights.sum()

        if np.linalg.norm(new_x - x) < tol:
            return new_x

        x = new_x

    return x


def minimax_point(points: Iterable[Sequence[float]], grid_size: int = 400) -> np.ndarray:
    """Approximate the minimax point over a dense grid in the bounding box."""
    pts = as_points(points)

    min_x = pts[:, 0].min()
    max_x = pts[:, 0].max()
    min_y = pts[:, 1].min()
    max_y = pts[:, 1].max()

    xs = np.linspace(min_x, max_x, grid_size)
    ys = np.linspace(min_y, max_y, grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))

    distances = np.linalg.norm(grid[:, None, :] - pts[None, :, :], axis=2)
    max_distances = distances.max(axis=1)
    best_index = int(np.argmin(max_distances))
    return grid[best_index]


def distance_table(points: Iterable[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Return distances from the min-sum and min-max points to each friend."""
    pts = as_points(points)
    min_sum = geometric_median(pts)
    min_max = minimax_point(pts)
    return np.linalg.norm(pts - min_sum, axis=1), np.linalg.norm(pts - min_max, axis=1)


def compare_meeting_points(points: Iterable[Sequence[float]]) -> dict[str, np.ndarray | float]:
    """Summarise both meeting-point objectives for a dataset."""
    pts = as_points(points)
    min_sum = geometric_median(pts)
    min_max = minimax_point(pts)

    min_sum_distances = np.linalg.norm(pts - min_sum, axis=1)
    min_max_distances = np.linalg.norm(pts - min_max, axis=1)

    return {
        "points": pts,
        "min_sum": min_sum,
        "min_max": min_max,
        "min_sum_distances": min_sum_distances,
        "min_max_distances": min_max_distances,
        "total_min_sum_cost": float(min_sum_distances.sum()),
        "max_min_max_cost": float(min_max_distances.max()),
    }


if __name__ == "__main__":
    sample_points = np.array([
        (1.0, 3.0),
        (2.0, 1.0),
        (3.0, 2.0),
        (4.0, 2.0),
        (1.5, 2.0),
    ], dtype=float)

    result = compare_meeting_points(sample_points)
    print("Sample friends:")
    for i, p in enumerate(result["points"], start=1):
        print(f"P{i}: {tuple(np.round(p, 4))}")

    print(f"\nMin-sum point: {np.round(result['min_sum'], 4)}")
    print(f"Min-max point: {np.round(result['min_max'], 4)}")
    print(f"Total min-sum cost: {result['total_min_sum_cost']:.4f}")
    print(f"Max min-max cost: {result['max_min_max_cost']:.4f}")

    print("\nDistances from each point:")
    for i, (d_sum, d_max) in enumerate(zip(result["min_sum_distances"], result["min_max_distances"]), start=1):
        print(f"P{i}: min-sum = {d_sum:.4f}, min-max = {d_max:.4f}")
 
