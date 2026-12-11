# Program 1: Genetic Algorithm for Optimization - Feature Selection
# Each chromosome is a binary string: bit i = 1 means feature i is selected.
# Fitness = cross-validated accuracy of a classifier on the selected features,
# with a small penalty on the number of features (smaller model is better).
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

random.seed(42)
np.random.seed(42)

# 1. Load dataset (any labelled classification dataset)
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
N_FEATURES = X.shape[1]

# 2. GA parameters
POP_SIZE = 20
GENERATIONS = 15
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.05
PENALTY = 0.002          # cost per selected feature

cache = {}


def accuracy(chrom):
    key = tuple(chrom)
    if key not in cache:
        cols = [i for i, bit in enumerate(chrom) if bit == 1]
        if not cols:
            cache[key] = 0.0
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            cache[key] = cross_val_score(model, X[:, cols], y, cv=3).mean()
    return cache[key]


def fitness(chrom):
    # model performance minus a small cost for every feature kept
    return accuracy(chrom) - PENALTY * sum(chrom)


# 3. Generate initial population (random binary chromosomes)
def create_population():
    return [[random.randint(0, 1) for _ in range(N_FEATURES)] for _ in range(POP_SIZE)]


# 4. Selection: tournament selection picks the better of 3 random chromosomes
def selection(population, scores):
    group = random.sample(range(len(population)), 3)
    best = max(group, key=lambda i: scores[i])
    return population[best][:]


# 5. Crossover: single point crossover combines features of two parents
def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, N_FEATURES - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


# 6. Mutation: flip a bit = add or remove a feature
def mutation(chrom):
    return [1 - bit if random.random() < MUTATION_RATE else bit for bit in chrom]


population = create_population()
all_features = [1] * N_FEATURES
print("Genetic Algorithm for Feature Selection")
print("Dataset: Breast Cancer (%d samples, %d features)" % X.shape)
print("Accuracy with all %d features: %.4f\n" % (N_FEATURES, accuracy(all_features)))

best_chrom, best_score = None, -1
for gen in range(1, GENERATIONS + 1):
    scores = [fitness(c) for c in population]
    i = int(np.argmax(scores))
    if scores[i] > best_score:
        best_score, best_chrom = scores[i], population[i][:]
    print("Generation %2d | Best fitness: %.4f | Accuracy: %.4f | Features: %d"
          % (gen, best_score, accuracy(best_chrom), sum(best_chrom)))

    # 7. Create the next generation (elitism keeps the best chromosome)
    new_population = [best_chrom[:]]
    while len(new_population) < POP_SIZE:
        parent1 = selection(population, scores)
        parent2 = selection(population, scores)
        child1, child2 = crossover(parent1, parent2)
        new_population.append(mutation(child1))
        if len(new_population) < POP_SIZE:
            new_population.append(mutation(child2))
    population = new_population

# 8. Output best feature subset
selected = [feature_names[i] for i, bit in enumerate(best_chrom) if bit == 1]
print("\nBest chromosome :", "".join(map(str, best_chrom)))
print("Features selected: %d out of %d" % (len(selected), N_FEATURES))
print("Accuracy with selected features: %.4f" % accuracy(best_chrom))
print("Selected features:")
for name in selected:
    print("  -", name)
