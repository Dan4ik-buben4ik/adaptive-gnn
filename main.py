import numpy as np
import numpy.random

from src.util import *

X = np.array([
    [0.70, 0.30],
    [0.55, 0.45],
    [0.65, 0.35],
    [0.45, 0.55],
    [0.35, 0.65],
    [0.45, 0.55],
    [0.30, 0.70],
    [0.55, 0.45]
])



A = np.zeros((8, 8))
edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (3, 4)
]

for i, j in edges:
    A[i, j] = 1
    A[j, i] = 1


# Ground truth: nodes 0–3 are class 0; nodes 4–7 are class 1
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

train_mask = np.array([
    True, False, True, False,
    True, False, True, False
])
test_mask = ~train_mask

Y = np.eye(2)[y]
print("Target")
print(Y)

hidden_dim = 8

attention_vector = np.random.randn(hidden_dim * 2)
W0 = np.random.randn(X.shape[1], hidden_dim)



A_tilte = A + np.eye(A.shape[0])

def connection_score(h_i, h_j, attention):
    pair = np.concatenate([h_i, h_j])
    return leaky_relu(pair @ attention)



def forward():
    global W0, X, attention_vector

    N = X.shape[0]

    H = X @ W0

    E = np.full((N, N), -np.inf)

    for i in range(N):
        for j in range(N):
            E[i, j] = connection_score(H[i], H[j], attention_vector)

    ALPHA = softmax(E)

    H_new = elu(ALPHA @ H)
    return H_new


print(forward())