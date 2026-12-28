import matplotlib.pyplot as plt
import numpy as np


startingPoints = np.array([
    (1, 3),
    (2, 1),
    (3, 2),
    (4, 2),
    (1.5, 2),
], dtype=float)


def euclidean_distance(a, b):
    return np.linalg.norm(a - b)


def min_sum_point(points, tol=1e-10, max_iter=1000):
    """Approximate the geometric median using the Weiszfeld algorithm."""
    x = points.mean(axis=0)

    for _ in range(max_iter):
        distances = np.linalg.norm(points - x, axis=1)
        mask = distances > tol

        if not np.any(mask):
            return x

        weights = np.where(mask, 1.0 / distances, 0.0)
        new_x = np.sum(weights[:, None] * points, axis=0) / np.sum(weights)

        if np.linalg.norm(new_x - x) < tol:
            return new_x

        x = new_x

    return x


def min_max_point(points, grid_size=400):
    """Approximate the minimax point by searching a dense grid over the bounding box."""
    min_x = points[:, 0].min()
    max_x = points[:, 0].max()
    min_y = points[:, 1].min()
    max_y = points[:, 1].max()

    xs = np.linspace(min_x, max_x, grid_size)
    ys = np.linspace(min_y, max_y, grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))

    distances = np.linalg.norm(grid[:, None, :] - points[None, :, :], axis=2)
    max_distances = distances.max(axis=1)
    best_index = np.argmin(max_distances)

    return grid[best_index]


min_sum = min_sum_point(startingPoints)
min_max = min_max_point(startingPoints)

fig, ax = plt.subplots(figsize=(8, 8))

ax.scatter(startingPoints[:, 0], startingPoints[:, 1], s=80, color='blue', label='People')
for i, point in enumerate(startingPoints):
    ax.text(point[0] + 0.08, point[1] + 0.08, f'P{i+1}', fontsize=10)

ax.scatter(*min_sum, s=120, color='green', marker='X', label='Min-sum point')
ax.scatter(*min_max, s=120, color='red', marker='D', label='Min-max point')

ax.set_title('Meeting Point on a Cartesian Plane')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.grid(True, alpha=0.3)
ax.axhline(0, color='black', lw=0.5, alpha=0.3)
ax.axvline(0, color='black', lw=0.5, alpha=0.3)
ax.set_aspect('equal', adjustable='box')
ax.legend()

# Distance table for comparison
min_sum_distances = np.linalg.norm(startingPoints - min_sum, axis=1)
min_max_distances = np.linalg.norm(startingPoints - min_max, axis=1)

print('Distance comparison table')
print('Person | Min-sum distance | Min-max distance')
for i in range(len(startingPoints)):
    print(f'P{i+1:>2}   | {min_sum_distances[i]:>15.4f} | {min_max_distances[i]:>15.4f}')

print(f'\nMin-sum point = {min_sum}')
print(f'Min-max point = {min_max}')
print(f'Total min-sum cost = {min_sum_distances.sum():.4f}')
print(f'Max min-max cost = {min_max_distances.max():.4f}')

plt.tight_layout()
plt.show()