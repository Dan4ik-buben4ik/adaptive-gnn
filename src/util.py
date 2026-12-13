import numpy as np

RELU_ALPHA = 0.1
ELU_ALPHA = 1

def relu(x):
    return np.maximum(x, 0)

def relu_prime(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# def softmax_prime(x, y):
#     dY = P * (dP - np.sum(dP * P, axis=-1, keepdims=True))
#     dY = np.where(A, dScores, 0.0)


def cross_entropy_loss(p, y, mask):
    eps = 1e-12
    p = np.clip(p, eps, 1-eps)
    loss = -np.sum(y[mask] * np.log(p[mask])) / np.sum(mask)
    return loss




def leaky_relu(x):
    return np.where(x > 0, x, RELU_ALPHA * x)

def leaky_relu_prime(x):
    return np.where(x > 0, 1, RELU_ALPHA)



def elu(x):
    return np.where(x > 0, x, ELU_ALPHA * (np.exp(x - 1)))

def elu_prime(x):
    return np.where(x > 0, 1, elu(x) * ELU_ALPHA)