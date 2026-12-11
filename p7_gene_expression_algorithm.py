# Program 7: Optimizing a two-variable function with a Gene Expression Algorithm
# Minimize f(x, y) = (x - 3)^2 + (y + 2)^2, with -10 <= x, y <= 10.
# True minimum is f = 0 at x = 3, y = -2.
import random

random.seed(11)

# i) Define the problem
LOW, HIGH = -10.0, 10.0


def f(x, y):
    return (x - 3) ** 2 + (y + 2) ** 2


# ii) Initialise parameters
POP_SIZE = 20
BITS = 10                 # bits per variable -> each chromosome has 20 genes
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02
GENERATIONS = 20


# iii) Initialise the population: 20 random 20-bit binary strings
def random_chromosome():
    return [random.randint(0, 1) for _ in range(2 * BITS)]


# iv) Gene expression (decode): split into two 10-bit genes, first for x and
# second for y; value = low + D * (high - low) / (2^10 - 1)
def express(chrom):
    def decode(bits):
        D = int("".join(map(str, bits)), 2)
        return LOW + D * (HIGH - LOW) / (2 ** BITS - 1)
    return decode(chrom[:BITS]), decode(chrom[BITS:])


# v) Evaluate fitness = 1 / (1 + f(x, y))
def fitness(chrom):
    x, y = express(chrom)
    return 1 / (1 + f(x, y))


# vi) Selection: tournament selection picks the better of two chromosomes
def select(pop):
    a, b = random.sample(pop, 2)
    return a if fitness(a) > fitness(b) else b


# vii) Crossover and mutation produce offspring
def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, 2 * BITS - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


def mutate(chrom):
    return [1 - g if random.random() < MUTATION_RATE else g for g in chrom]


population = [random_chromosome() for _ in range(POP_SIZE)]
best = max(population, key=fitness)

print("Gene Expression Algorithm: minimize f(x, y) = (x - 3)^2 + (y + 2)^2")
for gen in range(1, GENERATIONS + 1):
    new_pop = [best[:]]                      # elitism: keep the best chromosome
    while len(new_pop) < POP_SIZE:
        c1, c2 = crossover(select(population), select(population))
        new_pop.append(mutate(c1))
        if len(new_pop) < POP_SIZE:
            new_pop.append(mutate(c2))
    population = new_pop
    best = max(population, key=fitness)
    x, y = express(best)
    print("Generation %2d | x = %7.4f  y = %7.4f | f(x,y) = %.6f | fitness = %.6f"
          % (gen, x, y, f(x, y), fitness(best)))

x, y = express(best)
print("\nBest chromosome :", "".join(map(str, best)))
print("Gene for x      :", "".join(map(str, best[:BITS])))
print("Gene for y      :", "".join(map(str, best[BITS:])))
print("Best solution   : x = %.4f, y = %.4f" % (x, y))
print("Minimum f(x, y) : %.6f" % f(x, y))
print("Fitness         : %.6f" % fitness(best))
