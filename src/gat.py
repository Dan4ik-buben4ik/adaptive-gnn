import numpy as np
import numpy.random

import matplotlib.pyplot as plt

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

A_tilte = A + np.eye(A.shape[0])


# Ground truth: nodes 0–3 are class 0; nodes 4–7 are class 1
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

train_mask = np.array([
    True, False, True, False,
    True, False, True, False
])
test_mask = ~train_mask
allowed_mask = (A_tilte) != 0


Y = np.eye(2)[y]
print("Target")
print(Y)

input_dim = X.shape[1]
hidden_dim = 8

attention_vector = np.random.randn(hidden_dim * 2) * 0.1
W0 = np.random.randn(input_dim, hidden_dim)
W1 = np.random.randn(hidden_dim, input_dim)



def forward():
    global W0, W1, X, attention_vector

    N = X.shape[0]

    # print(f"W0; {W0}")
    H = X @ W0

    E = np.full((N, N), -np.inf)
    Q = np.zeros_like(E)

    for i in range(N):
        for j in range(N):
            if allowed_mask[i, j]:
                pair = np.concatenate([H[i], H[j]])
                Q[i, j] = pair @ attention_vector
                E[i, j] = leaky_relu(Q[i, j])

    # E is distributed very closely
    # print(f"Q: {Q}")
    # print(f"H: {H}")
    Alpha = softmax(E)


    S = Alpha @ H
    H_new = elu(S)

    Z = H_new @ W1
    P = softmax(Z)


    return P, H_new, H, Alpha, Q, S


def backward(true_vals, prob, mask):
    N = X.shape[0]
    F = H.shape[0]

    dZ = np.zeros_like(prob)

    dZ[mask] = (prob[mask] - true_vals[mask]) / np.sum(mask)

    dW1 = H_new.T @ dZ

    dH_new = dZ @ W1.T

    dS = dH_new * elu_prime(S)

    dAlpha = dS @ H.T
    dH = Alpha.T @ dS


    dE = Alpha * (dAlpha - np.sum(Alpha * dAlpha, axis=1, keepdims=True))
    dE[~allowed_mask] = 0

    dA = np.zeros_like(attention_vector)
    for i in range(N):
        for j in range(N):
            if allowed_mask[i, j]:
                # print(dE.shape)
                dQ = dE[i, j] * leaky_relu_prime((Q[i, j]))
                pair = np.concatenate([H[i], H[j]])
                dA += dQ * pair

                # Accumulate contributions from both halves
                dH[i] += dQ * attention_vector[:F]
                dH[j] += dQ * attention_vector[F:]
    dW0 = X.T @ dH
    return dW0, dW1, dA



learning_rate = 0.001
epochs = 10000
loss_history = []
for epoch in range(epochs):
    P, H_new, H, Alpha, Q, S = forward()
    loss = cross_entropy_loss(P, Y, train_mask)
    loss_history.append(loss)

    dW0, dW1, dA = backward(Y, P, train_mask)

    W0 -= learning_rate * dW0
    W1 -= learning_rate * dW1
    attention_vector -= learning_rate * dA
    # print(dA)

P, H_new, H, Alpha, Q, S = forward()
dW0, dW1, dA = backward(Y, P, train_mask)

print("H")
print(H)

print("Attention")
print(attention_vector)

print("H_new")
print(H_new)

print("P")
print(P)

print("Alpha")
print(Alpha)

print("Q")
print(Q)

print("S")
print(S)

plt.figure(figsize=(7, 4))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training cross-entropy")
plt.title("GAT training loss")
plt.tight_layout()
plt.show()




def compute_loss(P, Y, mask):
    eps = 1e-12
    return -np.sum(
        Y[mask] * np.log(P[mask] + eps)
    ) / np.sum(mask)


def numerical_gradient(param, param_name, Y, mask, eps=1e-5):
    numerical_grad = np.zeros_like(param)

    for index in np.ndindex(param.shape):
        original = param[index]

        # Positive perturbation
        param[index] = original + eps
        P_plus, *_ = forward()
        loss_plus = compute_loss(P_plus, Y, mask)

        # Negative perturbation
        param[index] = original - eps
        P_minus, *_ = forward()
        loss_minus = compute_loss(P_minus, Y, mask)

        # Restore original value
        param[index] = original

        numerical_grad[index] = (
            loss_plus - loss_minus
        ) / (2 * eps)

    return numerical_grad


def compare_gradients(analytical, numerical, name):
    difference = np.abs(analytical - numerical)

    relative_error = difference / np.maximum(
        1e-8,
        np.abs(analytical) + np.abs(numerical)
    )

    print(f"\n{name}")
    print("Analytical gradient norm:",
          np.linalg.norm(analytical))
    print("Numerical gradient norm:",
          np.linalg.norm(numerical))
    print("Maximum absolute difference:",
          np.max(difference))
    print("Maximum relative error:",
          np.max(relative_error))



num_W0 = numerical_gradient(W0, "W0", Y, train_mask)
num_W1 = numerical_gradient(W1, "W1", Y, train_mask)
num_A = numerical_gradient(
    attention_vector, "attention_vector", Y, train_mask
)

compare_gradients(dW0, num_W0, "W0")
compare_gradients(dW1, num_W1, "W1")
compare_gradients(dA, num_A, "Attention vector")
print("##################################################")

F = H.shape[1]

print("Q minimum:", np.min(Q[allowed_mask]))
print("Q maximum:", np.max(Q[allowed_mask]))

print("Analytical left gradient:",
      np.linalg.norm(dA[:F]))

print("Analytical right gradient:",
      np.linalg.norm(dA[F:]))

print("Numerical left gradient:",
      np.linalg.norm(num_A[:F]))

print("Numerical right gradient:",
      np.linalg.norm(num_A[F:]))

