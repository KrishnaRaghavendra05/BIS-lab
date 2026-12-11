# Program 6: Parallel Cellular Algorithm - Minimization of f(x, y) = x^2 + y^2
# Subject to -10 <= x, y <= 10. Expected minimum value is 0 at x = 0, y = 0.
# Cells sit on a 5 x 5 grid; each cell is a candidate solution and learns only
# from its Moore neighbourhood (the 8 surrounding cells, grid wraps around).
# All cells are updated at the same time (synchronously), i.e. in parallel.
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(6)


# Step 1: Define the problem
def objective(pos):
    return pos[..., 0] ** 2 + pos[..., 1] ** 2


# Step 2: Initialise parameters
GRID = 5                  # grid size 5 x 5 -> 25 cells
MAX_ITER = 100
LOW, HIGH = -10.0, 10.0
LEARN = 0.5               # how far a cell moves toward its best neighbour
NOISE = 0.3               # small random exploration, shrinks over time

# Step 3: Initialise population - 25 cells with random (x, y)
cells = np.random.uniform(LOW, HIGH, (GRID, GRID, 2))
MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
history = []

for it in range(MAX_ITER):
    # Step 4: Evaluate fitness of every cell
    fit = objective(cells)
    new_cells = cells.copy()
    scale = NOISE * (1 - it / MAX_ITER)

    # Step 5: Update state of each cell from the best cell in its neighbourhood
    for i in range(GRID):
        for j in range(GRID):
            nbrs = [((i + di) % GRID, (j + dj) % GRID) for di, dj in MOORE]
            bi, bj = min(nbrs, key=lambda p: fit[p])
            candidate = (cells[i, j]
                         + LEARN * np.random.rand(2) * (cells[bi, bj] - cells[i, j])
                         + scale * np.random.randn(2))
            candidate = np.clip(candidate, LOW, HIGH)
            if objective(candidate) < fit[i, j]:      # keep only improvements
                new_cells[i, j] = candidate
    cells = new_cells                                  # parallel (synchronous) update

    fit = objective(cells)
    history.append(fit.min())
    if (it + 1) % 20 == 0:
        print("Iteration %3d | Best fitness: %.10f" % (it + 1, fit.min()))

# Step 6: Output
bi, bj = np.unravel_index(np.argmin(objective(cells)), (GRID, GRID))
print("\nParallel Cellular Algorithm")
print("Best Position  :", cells[bi, bj])
print("Minimum Fitness:", objective(cells[bi, bj]))

plt.figure(figsize=(7, 4))
plt.plot(range(1, MAX_ITER + 1), history, color="tab:green")
plt.title("Parallel Cellular Algorithm")
plt.xlabel("Iterations")
plt.ylabel("Fitness Value")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("p6_pca_convergence.png", dpi=120)
plt.show()
