# Program 2: Particle Swarm Optimization - Optimal Mobile Phone Battery Usage
# x = normalised screen brightness, y = normalised background application activity
# F(x, y) = 0.6x^2 + 0.4y^2 + 10*max(0, 0.4 - x)^2 + 5*max(0, 0.2 - y)^2
# A lower fitness value means lower battery consumption cost (better).
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)


def battery_cost(pos):
    x, y = pos
    return (0.6 * x ** 2 + 0.4 * y ** 2
            + 10 * max(0.0, 0.4 - x) ** 2
            + 5 * max(0.0, 0.2 - y) ** 2)


# i) Initialise PSO parameters
N_PARTICLES = 30
MAX_ITER = 100
W = 0.7          # inertia weight
C1 = 1.5         # cognitive coefficient
C2 = 1.5         # social coefficient
LOW, HIGH = 0.0, 1.0   # brightness and activity are between 0% and 100%

# ii) Initialise particles with random positions and velocities
positions = np.random.uniform(LOW, HIGH, (N_PARTICLES, 2))
velocities = np.random.uniform(-0.1, 0.1, (N_PARTICLES, 2))

# iii) Evaluate fitness, set personal best and global best
pbest = positions.copy()
pbest_cost = np.array([battery_cost(p) for p in positions])
g = np.argmin(pbest_cost)
gbest, gbest_cost = pbest[g].copy(), pbest_cost[g]

history = []
for it in range(MAX_ITER):
    for i in range(N_PARTICLES):
        # iv) Update velocity and position using pbest and gbest
        r1, r2 = np.random.rand(2), np.random.rand(2)
        velocities[i] = (W * velocities[i]
                         + C1 * r1 * (pbest[i] - positions[i])
                         + C2 * r2 * (gbest - positions[i]))
        positions[i] = np.clip(positions[i] + velocities[i], LOW, HIGH)

        cost = battery_cost(positions[i])
        if cost < pbest_cost[i]:
            pbest[i], pbest_cost[i] = positions[i].copy(), cost
            if cost < gbest_cost:
                gbest, gbest_cost = positions[i].copy(), cost
    history.append(gbest_cost)
    if (it + 1) % 10 == 0:
        print("Iteration %3d | Best cost: %.5f" % (it + 1, gbest_cost))

# v) Output
print("\nOptimal Mobile Battery Usage")
print("Optimal Screen Brightness : %.2f%%" % (gbest[0] * 100))
print("Background App Activity   : %.2f%%" % (gbest[1] * 100))
print("Minimum Battery Consumption Cost : %.5f" % gbest_cost)

# Graph: PSO convergence graph
plt.figure(figsize=(7, 4))
plt.plot(range(1, MAX_ITER + 1), history, color="tab:blue")
plt.title("PSO Convergence Graph")
plt.xlabel("Iteration")
plt.ylabel("Battery Consumption Cost")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("p2_pso_convergence.png", dpi=120)
plt.show()
