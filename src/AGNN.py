import numpy as np
import numpy.random
import numpy.linalg

import networkx as nx
import matplotlib.pyplot as plt

from util import *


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


hidden_dim = 8
W0 = np.random.randn(2, hidden_dim)
W1 = np.random.randn(hidden_dim, 2)

Beta_nums = 2
Betas = np.random.random(Beta_nums)

def agnn_layer_forward(H, A, B):
    eps = 1e-12
    norm = np.linalg.norm(H, ord=2, axis=1, keepdims=True) + eps
    H_norm = H / norm

    cos_sim = H_norm @ H_norm.T

    scores = np.where(A, B * cos_sim, -np.inf)
    P = softmax(scores)

    H_next = P @ H
    cache = (H, H_norm, norm, cos_sim, P, A)
    return H_next, cache


def agnn_layer_backward(dH, beta, cache):
    H, H_norm, norm, cos_sim, P, A = cache
    dP = dH @ H.T
    dH_direct = P.T @ dH

    # Softmax derivative
    dScores = P * (dP - np.sum(dP * P, axis=-1, keepdims=True))
    dScores = np.where(A, dScores, 0.0)


    dBeta = np.sum(dScores * cos_sim)
    dS = beta * dScores

    # gradient through H_norm @ H_norm.T
    dh_norm = (dS + dS.T) @ H_norm

    proj = np.sum(dh_norm * H_norm, axis=1, keepdims=True)
    dH_att = (dh_norm - proj * H_norm) / norm

    dH_total = dH_direct + dH_att
    return dH_total, dBeta



# def cosine_similarity_prime(s_norm, beta, cos_sim, h_norm):
#     dz = softmax_prime(s_norm)
#
#     dbeta = np.sum(dz * cos_sim)
#
#     ds = beta * dz
#
#     dh_norm = (ds + ds.T) @ h_norm
#
#     proj = np.sum(dh_norm * h_norm, axis=1, keepdims=True)
#     dh_att = (dh_norm - proj * dh_norm) / norms




def forward(a_hat, x, w0, w1, betas):
    cache = []
    j = x @ w0
    h = relu(j)
    for beta in betas:
        h, agnn_cache = agnn_layer_forward(h, a_hat, beta)
        cache.append(agnn_cache)


    z = h @ w1
    p = softmax(z)
    return p, h, j, cache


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

def backward(y, p, mask, h, j, x, w1, Betas, cache):
    dz = np.zeros_like(p)
    dz[mask] = (p[mask] - y[mask]) / np.sum(mask)

    dw1 = h.T @ dz

    dh = dz @ w1.T
    # print(f"dh shape: {dh.shape}")

    dBetas_list = []
    for i in range(len(Betas)-1, -1, -1):
        dh, dBeta = agnn_layer_backward(dh, Betas[i], cache[i])  # make the cache indexed
        dBetas_list.append(dBeta)

    dj = dh * relu_prime(j)
    # print(f"dj shape: {dj.shape}")

    dw0 = x.T @ dj
    dBetas = np.array(dBetas_list)
    # print(f"dw0 shape: {dw0.shape}")
    # print(f"dw1 shape: {dw1.shape}")
    # print(f"dBetas shape: {dBetas.shape}")
    return dw0, dw1, dBetas

# dW0, dW1 = backward(Y, P, train_mask, H, A_hat, X, W1)


learning_rate = 0.05
epochs = 500
loss_history = []

for epoch in range(epochs):
    P, H, J, Cache = forward(A_hat, X, W0, W1, Betas)
    # print("Probability")
    # print(P)

    loss = cross_entropy_loss(Y, P, train_mask)
    loss_history.append(loss)
    # print("Loss")
    # print(loss)

    dW0, dW1, dBetas = backward(Y, P, train_mask, H, J, X, W1, Betas, Cache)

    W0 -= learning_rate * dW0
    W1 -= learning_rate * dW1
    Betas -= dBetas

    if epoch % 50 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

# Fresh predictions using the final weights
P, H, J, Cache = forward(A_hat, X, W0, W1, Betas)
print(P)
predictions = np.argmax(P, axis=1)

test_accuracy = np.mean(
    predictions[test_mask] == y[test_mask]
)

print("Predictions:", predictions)

#
# nx.draw(G, with_labels=True)
# plt.show()
plt.figure(figsize=(7, 4))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training cross-entropy")
plt.title("GAT training loss")
plt.tight_layout()
plt.show()