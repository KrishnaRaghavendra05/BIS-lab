# Program 5: Grey Wolf Optimizer - Minimization of f(x, y) = x^2 + y^2
# Subject to -10 <= x, y <= 10. Expected minimum value is 0 at x = 0, y = 0.
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(5)


# Step 1: Define the problem
def objective(pos):
    return pos[0] ** 2 + pos[1] ** 2


# Step 2: Initialise parameters
N_WOLVES = 20
MAX_ITER = 100
DIM = 2
LOW, HIGH = -10.0, 10.0

# Step 3: Initialise population - 20 wolves at random in the search space
wolves = np.random.uniform(LOW, HIGH, (N_WOLVES, DIM))

alpha = np.zeros(DIM); alpha_score = float("inf")
beta = np.zeros(DIM); beta_score = float("inf")
delta = np.zeros(DIM); delta_score = float("inf")
history = []

for t in range(MAX_ITER):
    # Step 4: Evaluate fitness and find alpha, beta and delta wolves
    for w in wolves:
        f = objective(w)
        if f < alpha_score:
            delta, delta_score = beta.copy(), beta_score
            beta, beta_score = alpha.copy(), alpha_score
            alpha, alpha_score = w.copy(), f
        elif f < beta_score:
            delta, delta_score = beta.copy(), beta_score
            beta, beta_score = w.copy(), f
        elif f < delta_score:
            delta, delta_score = w.copy(), f

    a = 2 - t * (2 / MAX_ITER)       # a decreases linearly from 2 to 0

    # Step 5: Update positions using the alpha, beta and delta wolves
    for i in range(N_WOLVES):
        new_pos = []
        for leader in (alpha, beta, delta):
            r1, r2 = np.random.rand(DIM), np.random.rand(DIM)
            A = 2 * a * r1 - a
            C = 2 * r2
            D = np.abs(C * leader - wolves[i])
            new_pos.append(leader - A * D)          # X1, X2, X3
        wolves[i] = np.clip(sum(new_pos) / 3, LOW, HIGH)   # X(t+1) = (X1+X2+X3)/3

    history.append(alpha_score)
    if (t + 1) % 20 == 0:
        print("Iteration %3d | Best fitness: %.6e" % (t + 1, alpha_score))

# Step 6: Output
print("\nGrey Wolf Optimizer")
print("Best Position :", alpha)
print("Minimum Fitness:", alpha_score)

plt.figure(figsize=(7, 4))
plt.plot(range(1, MAX_ITER + 1), history, color="tab:gray")
plt.title("Grey Wolf Optimizer - Convergence")
plt.xlabel("Iteration")
plt.ylabel("Fitness Value")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("p5_gwo_convergence.png", dpi=120)
plt.show()
