# Program 4: Cuckoo Search - Optimal WiFi Router Placement in a Building
# Each nest = positions of 3 routers (x1, y1, x2, y2, x3, y3) in a 30 m x 20 m floor.
# Objective: maximise F = a*C - b*I - g*K
#   C = WiFi coverage percentage (area with acceptable signal / total area)
#   I = interference penalty (area covered by more than one router)
#   K = router installation cost,  a, b, g = weighting factors
import math
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(4)

# Building, router and Cuckoo Search parameters
WIDTH, HEIGHT = 30.0, 20.0
N_ROUTERS = 3
P0 = -20.0               # signal strength (dBm) at 1 m from a router
PATH_LOSS = 3.0          # indoor path loss exponent
THRESHOLD = -49.0        # acceptable WiFi signal (dBm)
A, B, G = 1.0, 0.1, 0.01
COST_PER_ROUTER = 1.0

N_NESTS = 25
MAX_ITER = 100
PA = 0.25                # probability a nest is abandoned
STEP = 1.0               # Levy flight step size
LAMBDA = 1.5             # Levy exponent

# 1 m grid of test points across the floor
gx, gy = np.meshgrid(np.arange(0.5, WIDTH, 1.0), np.arange(0.5, HEIGHT, 1.0))
LOWER = np.tile([0.0, 0.0], N_ROUTERS)
UPPER = np.tile([WIDTH, HEIGHT], N_ROUTERS)


def signal_map(nest):
    # signal from every router at every grid point (dBm)
    maps = []
    for r in range(N_ROUTERS):
        d = np.sqrt((gx - nest[2 * r]) ** 2 + (gy - nest[2 * r + 1]) ** 2)
        maps.append(P0 - 10 * PATH_LOSS * np.log10(np.maximum(d, 1.0)))
    return np.array(maps)


def evaluate(nest):
    s = signal_map(nest)
    covered_by = (s >= THRESHOLD).sum(axis=0)
    C = np.mean(covered_by >= 1)          # coverage fraction
    I = np.mean(covered_by >= 2)          # overlapping coverage -> interference
    K = N_ROUTERS * COST_PER_ROUTER
    return A * C - B * I - G * K, C


def levy_flight(dim):
    # Mantegna's algorithm for Levy distributed steps
    sigma = (math.gamma(1 + LAMBDA) * math.sin(math.pi * LAMBDA / 2) /
             (math.gamma((1 + LAMBDA) / 2) * LAMBDA * 2 ** ((LAMBDA - 1) / 2))) ** (1 / LAMBDA)
    u = np.random.normal(0, sigma, dim)
    v = np.random.normal(0, 1, dim)
    return u / np.abs(v) ** (1 / LAMBDA)


# Initialise nests = random router positions
nests = np.random.uniform(LOWER, UPPER, (N_NESTS, 2 * N_ROUTERS))
fitness = np.array([evaluate(n)[0] for n in nests])
initial_coverage = evaluate(nests[0])[1]     # a random (unoptimised) placement
best = nests[np.argmax(fitness)].copy()

for it in range(1, MAX_ITER + 1):
    # Generate new solutions by Levy flights around the current best
    for i in range(N_NESTS):
        new = nests[i] + STEP * levy_flight(2 * N_ROUTERS) * (nests[i] - best)
        new = np.clip(new + 0.01 * np.random.randn(2 * N_ROUTERS), LOWER, UPPER)
        f_new = evaluate(new)[0]
        j = np.random.randint(N_NESTS)          # compare with a random nest
        if f_new > fitness[j]:
            nests[j], fitness[j] = new, f_new

    # Abandon a fraction PA of the worse nests and build new ones
    order = np.argsort(fitness)
    for k in order[:int(PA * N_NESTS)]:
        nests[k] = np.random.uniform(LOWER, UPPER)
        fitness[k] = evaluate(nests[k])[0]

    # Keep current best nest
    b = np.argmax(fitness)
    if fitness[b] > evaluate(best)[0]:
        best = nests[b].copy()
    if it % 20 == 0:
        print("Iteration %3d | Best fitness: %.4f | Coverage: %.1f%%"
              % (it, evaluate(best)[0], evaluate(best)[1] * 100))

best_fit, best_cov = evaluate(best)
print("\nCuckoo Search - WiFi Router Placement")
print("Initial Coverage   : %.1f%%" % (initial_coverage * 100))
print("Optimized Coverage : %.1f%%" % (best_cov * 100))
print("Best Fitness (aC - bI - gK): %.4f" % best_fit)
print("\nOptimal Router Positions:")
for r in range(N_ROUTERS):
    print("Router %d  X: %5.2f  Y: %5.2f" % (r + 1, best[2 * r], best[2 * r + 1]))

# Coverage heatmap of the best placement
strength = signal_map(best).max(axis=0)
plt.figure(figsize=(7, 4.6))
plt.imshow(strength, origin="lower", extent=[0, WIDTH, 0, HEIGHT], cmap="viridis")
plt.colorbar(label="Signal strength (dBm)")
plt.contour(gx, gy, strength, levels=[THRESHOLD], colors="white", linewidths=1)
plt.scatter(best[0::2], best[1::2], c="red", marker="^", s=90, label="Router")
plt.title("WiFi Coverage Heatmap (Cuckoo Search)")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig("p4_wifi_heatmap.png", dpi=120)
plt.show()
