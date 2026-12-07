import numpy as np
import numpy.random

import networkx as nx
import matplotlib.pyplot as plt


np.random.seed(42)
G = nx.Graph()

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

for i in range(len(X[:, 0])):
    G.add_node(i, name=f"node {i}")


A = np.zeros((8, 8))
edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (3, 4)
]

for i, j in edges:
    A[i, j] = 1
    A[j, i] = 1
    G.add_edge(i, j)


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

def normalise_adjacency(adjacency):
    adjacency_tilte = adjacency + np.eye(adjacency.shape[0]) # self loops
    degree = np.sum(adjacency_tilte, axis=1)
    D_inv_root = np.diag(np.power(degree, -0.5))
    A_hat = D_inv_root @ adjacency_tilte @ D_inv_root
    return A_hat

A_hat = normalise_adjacency(A)

def relu(x):
    return np.maximum(x, 0)

def relu_prime(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

hidden_dim = 8
W0 = np.random.randn(2, hidden_dim)
W1 = np.random.randn(hidden_dim, 2)



def forward(a_hat, x, w0, w1):
    s = a_hat @ x @ w0
    h = relu(s)
    z = a_hat @ h @ w1
    p = softmax(z)
    return p, h, s


# P, H, S = forward(A_hat, X, W0, W1)
# print("Probability")
# print(P)

def cross_entropy_loss(p, y, mask):
    eps = 1e-12
    p = np.clip(p, eps, 1-eps)
    loss = -np.sum(y[mask] * np.log(p[mask])) / np.sum(mask)
    return loss

# loss = cross_entropy_loss(Y, P, test_mask)
# print("Loss")
# print(loss)

def backward(y, p, mask, h, a_hat, x, w1, s):
    dz = np.zeros_like(p)
    dz[mask] = (p[mask] - y[mask]) / np.sum(mask)

    dw1 = h.T @ a_hat.T @ dz

    dh = a_hat.T @ dz @ w1.T
    ds = dh * relu_prime(s)

    dw0 = x.T @ a_hat.T @ ds
    return dw0, dw1

# dW0, dW1 = backward(Y, P, train_mask, H, A_hat, X, W1)


learning_rate = 0.05
epochs = 500

for epoch in range(epochs):
    P, H, S = forward(A_hat, X, W0, W1)
    # print("Probability")
    # print(P)

    loss = cross_entropy_loss(Y, P, train_mask)
    # print("Loss")
    # print(loss)

    dW0, dW1 = backward(Y, P, train_mask, H, A_hat, X, W1, S)

    W0 -= learning_rate * dW0
    W1 -= learning_rate * dW1

    if epoch % 50 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

# Fresh predictions using the final weights
P, H, S = forward(A_hat, X, W0, W1)
print(P)
predictions = np.argmax(P, axis=1)

test_accuracy = np.mean(
    predictions[test_mask] == y[test_mask]
)

print("Predictions:", predictions)

#
# nx.draw(G, with_labels=True)
# plt.show()
