# Program 3: Ant Colony Optimization - Hospital Department Navigation
# Find the shortest route for a staff member who starts at Reception, visits every
# department exactly once and returns to Reception (a travelling salesman tour).
import random
import numpy as np

random.seed(7)
np.random.seed(7)

departments = ["Reception", "Pharmacy", "Emergency", "Radiology", "Laboratory", "Billing"]
n = len(departments)

# Walking distance (in tens of metres) between departments
dist = np.array([
    #  Rec    Pha    Eme    Rad    Lab    Bil
    [0.00,  4.25,  7.80,  9.60,  8.90,  5.30],   # Reception
    [4.25,  0.00,  3.90,  7.40,  8.20,  7.10],   # Pharmacy
    [7.80,  3.90,  0.00,  5.12,  7.90,  9.40],   # Emergency
    [9.60,  7.40,  5.12,  0.00,  4.36,  8.60],   # Radiology
    [8.90,  8.20,  7.90,  4.36,  0.00,  4.75],   # Laboratory
    [5.30,  7.10,  9.40,  8.60,  4.75,  0.00],   # Billing
])

# ii) Initialise ACO parameters
N_ANTS = 10
N_ITER = 50
ALPHA = 1.0      # importance of pheromone
BETA = 3.0       # importance of heuristic information (1/distance)
RHO = 0.5        # pheromone evaporation rate
Q = 10.0         # pheromone deposit constant
pheromone = np.ones((n, n))          # initial pheromone value
heuristic = 1 / (dist + np.eye(n))   # visibility = 1 / distance


def route_length(route):
    return sum(dist[route[i], route[(i + 1) % n]] for i in range(n))


# iii) Construct a solution: each ant starts at Reception and picks the next
# department with probability proportional to pheromone^alpha * (1/d)^beta
def construct_route():
    route = [0]
    while len(route) < n:
        cur = route[-1]
        options = [j for j in range(n) if j not in route]
        weights = [(pheromone[cur, j] ** ALPHA) * (heuristic[cur, j] ** BETA) for j in options]
        total = sum(weights)
        route.append(random.choices(options, [w / total for w in weights])[0])
    return route


best_route, best_len = None, float("inf")
for it in range(1, N_ITER + 1):
    routes = [construct_route() for _ in range(N_ANTS)]
    lengths = [route_length(r) for r in routes]

    # iv) Update pheromones: evaporate, then deposit (shorter route -> more pheromone)
    pheromone *= (1 - RHO)
    for r, L in zip(routes, lengths):
        for i in range(n):
            a, b = r[i], r[(i + 1) % n]
            pheromone[a, b] += Q / L
            pheromone[b, a] += Q / L

    k = int(np.argmin(lengths))
    if lengths[k] < best_len:
        best_route, best_len = routes[k], lengths[k]
    if it % 10 == 0:
        print("Iteration %2d | Best distance so far: %.2f" % (it, best_len))

# A tour and its reverse have the same length; print it with Pharmacy first
if best_route[1] != 1:
    best_route = [0] + best_route[1:][::-1]

# v) Output
print("\nHospital Department Navigation")
print("Optimal Route:")
print(" -> ".join(departments[i] for i in best_route + [0]))
print("Minimum Distance: %.2f" % best_len)
