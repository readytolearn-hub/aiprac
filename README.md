# Practical Code

All practical programs from two Colab notebooks in one place. The code is unchanged; only explanatory comments were added.

- Notebook 1 (AI search and ML programs): https://colab.research.google.com/drive/15prHyqpwJt00vpg0BWYeVQNFlc439UMv?usp=sharing
- Notebook 2 (Bayesian Network): https://colab.research.google.com/drive/1K1puIuLX0cHXsKlrYPo-mc3R9hQSE5bt?usp=sharing

## Contents

**Notebook 1**
1. 8-Puzzle using BFS
2. Travelling Salesman Problem using Backtracking
3. A* Search
4. AO* Search
5. Steepest-Ascent Hill Climbing for TSP
6. K-Nearest Neighbors (Iris)
7. Decision Tree (Iris)
8. Backward Chaining

**Notebook 2**
9. Bayesian Network for heart disease prediction

---

## Notebook 1

### 1. 8-Puzzle Problem using BFS

BFS explores every board state level by level, so the first time it reaches the target it has used the fewest moves.

```python
# 8-Puzzle Problem using BFS
# Idea: treat each board arrangement as a node and slide the blank (0) to get neighbours.
# BFS visits states level by level, so it finds the solution with the fewest moves.

import numpy as np
import pandas as pd
import os

def bfs(src, target):
    queue = [src]        # FIFO queue of states still to explore
    visited = [src]      # states already seen, so we never repeat one

    while queue:
        state = queue.pop(0)   # take the oldest state (front of the queue)
        print(state)           # show the state being explored

        # Goal check: stop when the current board equals the target board
        if state == target:
            print("success")
            return

        b = state.index(0)     # position of the blank tile in the flat 3x3 list
        moves = []             # positions the blank can swap with

        # Board indexes:  0 1 2 / 3 4 5 / 6 7 8
        if b >= 3:
            moves.append(b - 3)  # Up
        if b < 6:
            moves.append(b + 3)  # Down
        if b % 3 != 0:
            moves.append(b - 1)  # Left
        if b % 3 != 2:
            moves.append(b + 1)  # Right

        # Generate each neighbouring state by swapping blank with the tile at m
        for m in moves:
            new = state.copy()                  # copy so the original state is untouched
            new[b], new[m] = new[m], new[b]     # swap blank and tile

            # Only add states we have not seen before
            if new not in visited:
                queue.append(new)
                visited.append(new)

    # Queue ran out without reaching the target
    print("No solution")

# Input
src = [1,2,3,4,5,6,0,7,8]      # start board (0 is the blank)
target = [1,2,3,4,5,6,7,8,0]   # goal board

bfs(src, target)
```

Output:

```
[1, 2, 3, 4, 5, 6, 0, 7, 8]
[1, 2, 3, 0, 5, 6, 4, 7, 8]
[1, 2, 3, 4, 5, 6, 7, 0, 8]
[0, 2, 3, 1, 5, 6, 4, 7, 8]
[1, 2, 3, 5, 0, 6, 4, 7, 8]
[1, 2, 3, 4, 0, 6, 7, 5, 8]
[1, 2, 3, 4, 5, 6, 7, 8, 0]
success
```

### 2. Travelling Salesman Problem using Backtracking

Tries every possible tour and keeps the cheapest one.

```python
# Travelling Salesman Problem (TSP) using Backtracking
# Idea: try every possible order of visiting cities, remember the cheapest full tour.

# graph[i][j] = distance from city i to city j (symmetric, 0 on the diagonal)
graph = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]

n = 4                       # number of cities
min_cost = float('inf')     # best tour cost found so far (starts as infinity)
min_path = []               # best tour found so far

def tsp(city, path, cost):
    global min_cost, min_path

    # Base case: all cities visited, so return to the start city 0
    if len(path) == n:
        cost += graph[city][0]       # add the cost of the return trip

        # Keep this tour if it is cheaper than the best so far
        if cost < min_cost:
            min_cost = cost
            min_path = path + [0]
        return

    # Try every city that has not been visited yet
    for i in range(n):
        if i not in path:
            # Move to city i, extend the path, and add the travel cost
            tsp(i, path + [i], cost + graph[city][i])

# Start from city 0 with a path containing only city 0 and zero cost
tsp(0, [0], 0)

print("Minimum cost:", min_cost)
print("Minimum cost path:", min_path)
```

Output:

```
Minimum cost: 80
Minimum cost path: [0, 1, 3, 2, 0]
```

### 3. A* Search Algorithm

Expands the node with the lowest f = g + h, where g is the cost so far and h is the heuristic estimate to the goal.

```python
# A* Search Algorithm
# Idea: always expand the node with the lowest f = g + h
#   g = actual cost from the start, h = estimated cost to the goal.

import heapq    # priority queue (always pops the smallest item)

# Weighted directed graph: node -> {neighbour: edge cost}
graph = {
    'A': {'B': 1, 'C': 3},
    'B': {'D': 3, 'E': 1},
    'C': {'F': 5},
    'D': {},
    'E': {'F': 2},
    'F': {}
}

# Heuristic h(n): estimated distance from each node to the goal F
h = {'A': 6, 'B': 4, 'C': 5,
     'D': 3, 'E': 2, 'F': 0}

def astar(start, goal):
    # Queue items: (f, g, node, path so far)
    queue = [(h[start], 0, start, [start])]
    visited = set()     # nodes already expanded

    while queue:
        # Pop the entry with the smallest f value
        f, g, node, path = heapq.heappop(queue)

        # Goal reached: return the path and its total cost
        if node == goal:
            return path, g

        # Skip nodes we have already expanded
        if node in visited:
            continue

        visited.add(node)

        # Push every unvisited neighbour with its updated costs
        for n, cost in graph[node].items():
            if n not in visited:
                new_g = g + cost         # cost from the start to the neighbour
                new_f = new_g + h[n]     # f = g + h

                heapq.heappush(queue,
                    (new_f, new_g, n, path + [n]))

    # No route exists
    return None, float('inf')

path, cost = astar('A', 'F')

print("Optimal Path:", path)
print("Total Cost:", cost)
```

Output:

```
Optimal Path: ['A', 'B', 'E', 'F']
Total Cost: 4
```

### 4. AO* Search Algorithm

Search on an AND-OR graph. Each inner list is an alternative (OR), and the nodes inside one list must all be solved together (AND).

```python
# AO* Search Algorithm
# Idea: search on an AND-OR graph.
#   Outer list  = OR  choices (pick one alternative)
#   Inner list  = AND group   (all nodes in the group must be solved)

# node -> list of alternatives; each alternative is a list of (child, edge cost)
graph = {
    'A': [[('B', 1), ('C', 1)], [('D', 1)]],
    'B': [[('E', 1)], [('F', 1)]],
    'C': [[('G', 1)]],
    'D': [[('H', 1)]]
}

# Heuristic estimate of the cost to solve each node (0 = terminal/solved)
h = {'A': 10, 'B': 6, 'C': 4, 'D': 2,
     'E': 0, 'F': 0, 'G': 0, 'H': 0}

solution = {}    # final chosen children for each solved node

def ao_star(node):
    # Leaf nodes (no children in the graph) need no further work
    if node not in graph:
        return

    while True:
        # Pick the cheapest alternative: sum of (edge cost + child heuristic)
        best = min(graph[node],
            key=lambda group: sum(c + h[n] for n, c in group))

        # Cost of that alternative before updating the children
        old_cost = sum(c + h[n] for n, c in best)

        # Solve every child in the chosen AND group first
        for n, c in best:
            ao_star(n)

        # Update this node's heuristic using the children's updated values
        h[node] = sum(c + h[n] for n, c in best)

        # If the cost did not change, the choice is stable: record it and stop
        if h[node] == old_cost:
            solution[node] = [n for n, c in best]
            break

ao_star('A')

print("Optimal Solution Graph:")

# Print the chosen solution tree starting from a node
def show(node):
    if node in solution:
        print(node, "->", solution[node])
        for n in solution[node]:
            show(n)

show('A')
```

Output:

```
Optimal Solution Graph:
A -> ['D']
D -> ['H']
```

### 5. Steepest-Ascent Hill Climbing for TSP

A local search that keeps moving to the best neighbouring tour until no neighbour is better.

```python
# Steepest-Ascent Hill Climbing for TSP
# Idea: start with any tour, look at ALL neighbours (swap two cities),
# move to the best one, and stop when no neighbour is better.

import random

# Distance matrix between 4 cities
graph = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]

# Total length of a closed tour (path[i-1] for i=0 wraps back to the last city)
def cost(path):
    total = 0
    for i in range(len(path)):
        total += graph[path[i-1]][path[i]]
    return total

path = [1, 3, 0, 2]    # starting tour

print("Initial path:", path, "Cost:", cost(path))

while True:
    best = path.copy()    # best neighbour found in this round

    # Neighbours: swap every pair of cities (position 0 stays fixed)
    for i in range(1, len(path)):
        for j in range(i+1, len(path)):
            new = path.copy()
            new[i], new[j] = new[j], new[i]

            # Keep the cheapest neighbour (steepest improvement)
            if cost(new) < cost(best):
                best = new

    # No neighbour is better: we reached a local optimum, so stop
    if cost(best) >= cost(path):
        break

    # Otherwise move to the best neighbour and repeat
    path = best
    print("Moving to:", path, "Cost:", cost(path))

print("Final Best Path:", path, "Cost:", cost(path))
```

Output:

```
Initial path: [1, 3, 0, 2] Cost: 95
Moving to: [1, 3, 2, 0] Cost: 80
Final Best Path: [1, 3, 2, 0] Cost: 80
```

### 6. K-Nearest Neighbors (KNN) using Iris Dataset

Classifies a flower by the majority class among its 5 closest training samples.

```python
# K-Nearest Neighbors (KNN) using Iris Dataset
# Idea: classify a flower by the majority class among its k closest training samples.

from sklearn.datasets import load_iris                  # built-in Iris dataset
from sklearn.model_selection import train_test_split    # split data into train/test
from sklearn.neighbors import KNeighborsClassifier      # KNN model

iris = load_iris()    # 150 flowers, 4 features, 3 species

# 70% of the data for training, 30% for testing; random_state makes the split repeatable
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42)

model = KNeighborsClassifier(n_neighbors=5)   # look at the 5 nearest neighbours
model.fit(X_train, y_train)                   # KNN just stores the training data

pred = model.predict(X_test)                  # predict species for the test flowers

print("=== Predictions ===")

# Compare each prediction with the actual label and print the result
for p, a in zip(pred, y_test):
    result = "Correct" if p == a else "Wrong"
    print(result, "Predicted =", iris.target_names[p],
          "Actual =", iris.target_names[a])
```

Output: one line per test flower, for example `Correct Predicted = versicolor Actual = versicolor`.

### 7. Decision Tree Classifier using Iris Dataset

Builds a tree of yes/no questions on the features, splitting by information gain (entropy).

```python
# Decision Tree Classifier using Iris Dataset
# Idea: build a tree of yes/no questions on the features; each split reduces entropy
# (uncertainty) the most.

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

iris = load_iris()

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42)

# criterion='entropy' splits using information gain
model = DecisionTreeClassifier(criterion='entropy',
                               random_state=42)
model.fit(X_train, y_train)     # learn the tree from the training data

pred = model.predict(X_test)    # predict on unseen test data

# Evaluation: accuracy, confusion matrix (rows = actual, columns = predicted),
# and precision / recall / f1 for each class
print("Accuracy:", model.score(X_test, y_test))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred,
      target_names=iris.target_names))

# Visualize Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True)
plt.show()

# Predict new sample (sepal length, sepal width, petal length, petal width)
sample = [[5.1, 3.5, 1.4, 0.2]]
print("Prediction:", iris.target_names[model.predict(sample)[0]])
```

Output:

```
Accuracy: 1.0
Confusion Matrix:
 [[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00         9
   virginica       1.00      1.00      1.00        11

    accuracy                           1.00        30
   macro avg       1.00      1.00      1.00        30
weighted avg       1.00      1.00      1.00        30

Prediction: setosa
```

### 8. Backward Chaining Algorithm

Starts from the goal and works backwards, checking whether its conditions can be proved from the known facts.

```python
# Backward Chaining Algorithm
# Idea: start from the GOAL and work backwards, checking whether every condition
# needed for it can be proved from the known facts.

# rule: goal -> list of conditions that must all be true to prove it
rules = {
    "cold": ["fever"],
    "fever": ["infection"],
    "infection": ["virus", "bacteria"],
    "headache": ["fever"]
}

# Facts we already know to be true
facts = ["virus", "bacteria"]

def backward_chaining(goal):
    # Base case: the goal is already a known fact
    if goal in facts:
        print(goal, "is a known fact")
        return True

    # If a rule exists for this goal, try to prove all of its conditions
    if goal in rules:
        print("Trying to prove:", goal)

        for condition in rules[goal]:
            # If any single condition fails, the goal cannot be proved
            if not backward_chaining(condition):
                return False

        # All conditions were proved, so the goal is proved
        print(goal, "is proved")
        return True

    # No fact and no rule for this goal
    return False

goal = "cold"    # what we want to prove

if backward_chaining(goal):
    print("Goal", goal, "can be proved")
else:
    print("Goal cannot be proved")
```

Output:

```
Trying to prove: cold
Trying to prove: fever
Trying to prove: infection
virus is a known fact
bacteria is a known fact
infection is proved
fever is proved
cold is proved
Goal cold can be proved
```

---

## Notebook 2

### 9. Bayesian Network: Heart Disease Prediction

Uses the Cleveland heart disease dataset. Run the three cells below in order in Google Colab.

Cell 1: install the library.

```python
# Install the pgmpy library (Bayesian Networks) at a fixed version
!pip install pgmpy==0.1.25
```

Cell 2: upload the dataset.

```python
# Opens a file picker in Colab; upload Cleveland_hd.csv here
from google.colab import files
uploaded = files.upload()
```

Cell 3: build, train and query the model.

```python
# Bayesian Network for heart disease prediction
# Idea: model how factors (age, cholesterol, chest pain...) probabilistically
# influence heart disease, then ask questions like "P(disease | high cholesterol)".

import pandas as pd
from pgmpy.models import BayesianNetwork                      # the network structure
from pgmpy.estimators import MaximumLikelihoodEstimator       # learns probabilities from data
from pgmpy.inference import VariableElimination               # answers probability queries
from sklearn.preprocessing import KBinsDiscretizer            # turns numbers into categories

# Load dataset (the file uploaded in the previous cell)
df = pd.read_csv(next(iter(uploaded)))

# Keep only the columns used in the model
data = df[['age', 'gender', 'cp', 'chol',
           'trestbps', 'fbs', 'target']].copy()

# Convert target into binary: 0 = no disease, 1 = disease (any value > 0)
data['target'] = (data['target'] > 0).astype(int)
data = data.rename(columns={'target': 'heart_disease'})

# Discretization: Bayesian Networks need categories, so split each continuous
# column into 3 equal-width bins (0 = low, 1 = medium, 2 = high)
cols = ['age', 'chol', 'trestbps']
data[cols] = KBinsDiscretizer(
    n_bins=3, encode='ordinal',
    strategy='uniform').fit_transform(data[cols])

# Create Bayesian Network: each pair (A, B) means "A influences B"
model = BayesianNetwork([
    ('age', 'trestbps'),             # age affects blood pressure
    ('age', 'chol'),                 # age affects cholesterol
    ('gender', 'heart_disease'),
    ('cp', 'heart_disease'),         # cp = chest pain type
    ('trestbps', 'heart_disease'),   # resting blood pressure
    ('chol', 'heart_disease'),
    ('fbs', 'heart_disease')         # fbs = fasting blood sugar
])

# Train model: estimate all conditional probability tables from the data
model.fit(data, estimator=MaximumLikelihoodEstimator)

# Inference engine used to ask probability questions
infer = VariableElimination(model)

# P(heart_disease | cholesterol is in the highest bin)
print("High Cholesterol:")
print(infer.query(['heart_disease'], evidence={'chol': 2}))

# P(heart_disease | chest pain type 2 and high fasting blood sugar)
print("Chest Pain and High FBS:")
print(infer.query(['heart_disease'],
                  evidence={'cp': 2, 'fbs': 1}))
```

Output:

```
High Cholesterol:
+------------------+----------------------+
| heart_disease    |   phi(heart_disease) |
+==================+======================+
| heart_disease(0) |               0.5132 |
+------------------+----------------------+
| heart_disease(1) |               0.4868 |
+------------------+----------------------+
```

The second query's output was cut off in the notebook data I could read, so only the first result is shown (for "Chest Pain and High FBS" it began with `heart_disease(0) = 0.6120`).
