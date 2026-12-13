import numpy as np
import numpy.random
import matplotlib.pyplot as plt

from util import *


RNG = np.random.default_rng()
X = np.array([
    [0.70, 0.30],
    [0.55, 0.45],
    [0.65, 0.35],
    [0.45, 0.55],
    [0.35, 0.65],
    [0.45, 0.55],
    [0.30, 0.70],
    [0.55, 0.45]
], dtype=float)

A = np.zeros((8, 8), dtype=float)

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



N, input_dim = X.shape
hidden_dim = 8
output_dim = 2

W0 = RNG.normal(0, 0.1, (2 * input_dim, hidden_dim))
W1 = RNG.normal(0, 0.1, (2 * hidden_dim, output_dim))






def mean_aggregator(H, A):
    degree = A.sum(axis=1, keepdims=True)
    degree = np.maximum(degree, 1)
    return (A @ H) / degree

def graphsage_layer(H, A, W, activation=True):
    neighbour_mean = mean_aggregator(H, A)

    # keep each nodes representation with it's neighbours
    combined = np.concatenate([H, neighbour_mean], axis=1)

    output = combined @ W

    if activation:
        output = relu(output)

    return output, combined


def forward(X, A, W0, W1):
    H1, C1 = graphsage_layer(X, A, W0)
    logits, C2 = graphsage_layer(H1, A, W1, activation=False)

    P = softmax(logits)
    return P, [H1, C1, logits, C2]



def graphsage_backward(dZ, output, combined, W, A, activation=True):
    if activation:
        dZ = dZ * relu_prime(output)
    dW = combined.T @ dZ
    dC = dZ @ W.T

    dim = dC.shape[1] // 2
    dH = dC[:, :dim]
    dH_neighbour = A.T @ (dC[:, dim:] / A.sum(axis=1, keepdims=True))
    return dH, dW, dH_neighbour

def backward(true_vals, prediction, mask, cache, learning_rate=0.01):
    global X, A, W0, W1
    dZ = np.zeros_like(prediction)
    dZ[mask] = (prediction[mask] - true_vals[mask]) / np.sum(mask)

    dH1, dW1, dH_neighbour_1 = graphsage_backward(dZ, cache[2], cache[3], W1, A, activation=False)
    dH1 += dH_neighbour_1
    _, dW0, dH_neighbour_0 = graphsage_backward(dH1, cache[0], cache[1], W0, A)

    W0 -= learning_rate * dW0
    W1 -= learning_rate * dW1


epochs = 1000
loss_history = []
for epoch in range(epochs):
    prob, cache = forward(X, A, W0, W1)
    loss = cross_entropy_loss(prob, Y, train_mask)
    loss_history.append(loss)
    backward(Y, prob, train_mask, cache)

prob, cache = forward(X, A, W0, W1)
print(prob.argmax(axis=1))
print(prob)


plt.figure(figsize=(7, 4))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training cross-entropy")
plt.title("GAT training loss")
plt.tight_layout()
plt.show()