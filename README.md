# aiprac
pracai

Here is all the code, one program at a time.

**Notebook 1**

```python
# 8-Puzzle Problem using BFS

import numpy as np
import pandas as pd
import os

def bfs(src, target):
    queue = [src]
    visited = [src]

    while queue:
        state = queue.pop(0)
        print(state)

        if state == target:
            print("success")
            return

        b = state.index(0)
        moves = []

        if b >= 3:
            moves.append(b - 3)  # Up
        if b < 6:
            moves.append(b + 3)  # Down
        if b % 3 != 0:
            moves.append(b - 1)  # Left
        if b % 3 != 2:
            moves.append(b + 1)  # Right

        for m in moves:
            new = state.copy()
            new[b], new[m] = new[m], new[b]

            if new not in visited:
                queue.append(new)
                visited.append(new)

    print("No solution")

# Input
src = [1,2,3,4,5,6,0,7,8]
target = [1,2,3,4,5,6,7,8,0]

bfs(src, target)
```

```python
# Travelling Salesman Problem (TSP) using Backtracking

graph = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]

n = 4
min_cost = float('inf')
min_path = []

def tsp(city, path, cost):
    global min_cost, min_path

    if len(path) == n:
        cost += graph[city][0]

        if cost < min_cost:
            min_cost = cost
            min_path = path + [0]
        return

    for i in range(n):
        if i not in path:
            tsp(i, path + [i], cost + graph[city][i])

tsp(0, [0], 0)

print("Minimum cost:", min_cost)
print("Minimum cost path:", min_path)
```

```python
# A* Search Algorithm

import heapq

graph = {
    'A': {'B': 1, 'C': 3},
    'B': {'D': 3, 'E': 1},
    'C': {'F': 5},
    'D': {},
    'E': {'F': 2},
    'F': {}
}

h = {'A': 6, 'B': 4, 'C': 5,
     'D': 3, 'E': 2, 'F': 0}

def astar(start, goal):
    queue = [(h[start], 0, start, [start])]
    visited = set()

    while queue:
        f, g, node, path = heapq.heappop(queue)

        if node == goal:
            return path, g

        if node in visited:
            continue

        visited.add(node)

        for n, cost in graph[node].items():
            if n not in visited:
                new_g = g + cost
                new_f = new_g + h[n]

                heapq.heappush(queue,
                    (new_f, new_g, n, path + [n]))

    return None, float('inf')

path, cost = astar('A', 'F')

print("Optimal Path:", path)
print("Total Cost:", cost)
```

```python
# AO* Search Algorithm

graph = {
    'A': [[('B', 1), ('C', 1)], [('D', 1)]],
    'B': [[('E', 1)], [('F', 1)]],
    'C': [[('G', 1)]],
    'D': [[('H', 1)]]
}

h = {'A': 10, 'B': 6, 'C': 4, 'D': 2,
     'E': 0, 'F': 0, 'G': 0, 'H': 0}

solution = {}

def ao_star(node):
    if node not in graph:
        return

    while True:
        best = min(graph[node],
            key=lambda group: sum(c + h[n] for n, c in group))

        old_cost = sum(c + h[n] for n, c in best)

        for n, c in best:
            ao_star(n)

        h[node] = sum(c + h[n] for n, c in best)

        if h[node] == old_cost:
            solution[node] = [n for n, c in best]
            break

ao_star('A')

print("Optimal Solution Graph:")

def show(node):
    if node in solution:
        print(node, "->", solution[node])
        for n in solution[node]:
            show(n)

show('A')
```

```python
# Steepest-Ascent Hill Climbing for TSP

import random

graph = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]

def cost(path):
    total = 0
    for i in range(len(path)):
        total += graph[path[i-1]][path[i]]
    return total

path = [1, 3, 0, 2]

print("Initial path:", path, "Cost:", cost(path))

while True:
    best = path.copy()

    for i in range(1, len(path)):
        for j in range(i+1, len(path)):
            new = path.copy()
            new[i], new[j] = new[j], new[i]

            if cost(new) < cost(best):
                best = new

    if cost(best) >= cost(path):
        break

    path = best
    print("Moving to:", path, "Cost:", cost(path))

print("Final Best Path:", path, "Cost:", cost(path))
```

```python
# K-Nearest Neighbors (KNN) using Iris Dataset

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("=== Predictions ===")

for p, a in zip(pred, y_test):
    result = "Correct" if p == a else "Wrong"
    print(result, "Predicted =", iris.target_names[p],
          "Actual =", iris.target_names[a])
```

```python
# Decision Tree Classifier using Iris Dataset

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(criterion='entropy',
                               random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", model.score(X_test, y_test))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred,
      target_names=iris.target_names))

# Visualize Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True)
plt.show()

# Predict new sample
sample = [[5.1, 3.5, 1.4, 0.2]]
print("Prediction:", iris.target_names[model.predict(sample)[0]])
```

```python
# Backward Chaining Algorithm

rules = {
    "cold": ["fever"],
    "fever": ["infection"],
    "infection": ["virus", "bacteria"],
    "headache": ["fever"]
}

facts = ["virus", "bacteria"]

def backward_chaining(goal):
    if goal in facts:
        print(goal, "is a known fact")
        return True

    if goal in rules:
        print("Trying to prove:", goal)

        for condition in rules[goal]:
            if not backward_chaining(condition):
                return False

        print(goal, "is proved")
        return True

    return False

goal = "cold"

if backward_chaining(goal):
    print("Goal", goal, "can be proved")
else:
    print("Goal cannot be proved")
```

**Notebook 2: Bayesian Network**

```python
!pip install pgmpy==0.1.25
```

```python
from google.colab import files
uploaded = files.upload()
```

```python
import pandas as pd
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
from sklearn.preprocessing import KBinsDiscretizer

# Load dataset
df = pd.read_csv(next(iter(uploaded)))

data = df[['age', 'gender', 'cp', 'chol',
           'trestbps', 'fbs', 'target']].copy()

# Convert target into binary
data['target'] = (data['target'] > 0).astype(int)
data = data.rename(columns={'target': 'heart_disease'})

# Discretization
cols = ['age', 'chol', 'trestbps']
data[cols] = KBinsDiscretizer(
    n_bins=3, encode='ordinal',
    strategy='uniform').fit_transform(data[cols])

# Create Bayesian Network
model = BayesianNetwork([
    ('age', 'trestbps'),
    ('age', 'chol'),
    ('gender', 'heart_disease'),
    ('cp', 'heart_disease'),
    ('trestbps', 'heart_disease'),
    ('chol', 'heart_disease'),
    ('fbs', 'heart_disease')
])

# Train model
model.fit(data, estimator=MaximumLikelihoodEstimator)

# Inference
infer = VariableElimination(model)

print("High Cholesterol:")
print(infer.query(['heart_disease'], evidence={'chol': 2}))

print("Chest Pain and High FBS:")
print(infer.query(['heart_disease'],
                  evidence={'cp': 2, 'fbs': 1}))
```
