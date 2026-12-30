"""
nn.py - a small neural network with NumPy only (plain functions, no classes).

The network is a dictionary:  net = {"W": [...], "b": [...], "act": "tanh", "output": "linear"}
    W[i] = weights of layer i (inputs x neurons),  b[i] = biases of layer i (1 x neurons)
X has one example in each row.
"""
import numpy as np


# ---------- 1. activation functions (and their slopes, needed by backprop) ----------
def activation(z, name):
    if name == "relu":
        return np.maximum(0, z)
    if name == "sigmoid":
        return 1 / (1 + np.exp(-np.clip(z, -50, 50)))
    return np.tanh(z)


def slope(z, name):
    if name == "relu":
        return (z > 0) * 1.0
    if name == "sigmoid":
        s = activation(z, "sigmoid")
        return s * (1 - s)
    return 1 - np.tanh(z) ** 2


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ---------- 2. create a network, sizes = [inputs, hidden1, hidden2, ..., outputs] ----------
def make_network(sizes, act="relu", output="linear", seed=0):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, np.sqrt(1 / a), size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    b = [rng.normal(0, 0.1, size=(1, n)) for n in sizes[1:]]
    return {"W": W, "b": b, "act": act, "output": output}


# ---------- 3. forward propagation ----------
def forward(net, X, dropout=0.0, rng=None):
    """Returns A (output of every layer, A[0] = X), Z (before the activation), masks (dropout)."""
    A, Z, masks = [X], [], []
    for i in range(len(net["W"])):
        z = A[-1] @ net["W"][i] + net["b"][i]          # multiply-add
        Z.append(z)
        if i < len(net["W"]) - 1:                      # hidden layer
            a = activation(z, net["act"])
            mask = np.ones_like(a)
            if dropout > 0:                            # switch some neurons off
                mask = (rng.random(a.shape) > dropout) / (1 - dropout)
            masks.append(mask)
            a = a * mask
        else:                                          # output layer
            a = softmax(z) if net["output"] == "softmax" else z
        A.append(a)
    return A, Z, masks


def predict(net, X):
    return forward(net, X)[0][-1]


# ---------- 4. loss (one example) and cost (all examples) ----------
def loss_per_example(y_hat, y):
    """E = 1/2 * (d - y)^2, with y = output of the network and d = the true value."""
    return (0.5 * (y - y_hat) ** 2).sum(axis=1)


def cost(net, X, y):
    """The average of the losses of all the examples (MSE)."""
    return loss_per_example(predict(net, X), y).mean()


# ---------- 5. backpropagation (chain rule, from the last layer to the first) ----------
def backward(net, A, Z, masks, y, l1=0.0, l2=0.0):
    m, n = len(y), len(net["W"])
    dZ = (A[-1] - y) / m                               # dE/dy = y - d, divided by m because the cost is an average
    dW, db = [None] * n, [None] * n
    for i in reversed(range(n)):
        dW[i] = A[i].T @ dZ + 2 * l2 * net["W"][i] + l1 * np.sign(net["W"][i])   # + penalties
        db[i] = dZ.sum(axis=0, keepdims=True)
        if i > 0:
            dZ = (dZ @ net["W"][i].T) * masks[i - 1] * slope(Z[i - 1], net["act"])
    return dW, db


# ---------- 6. training with gradient descent ----------
def train(net, X, y, lr, iterations, l1=0.0, l2=0.0, dropout=0.0, X_val=None, y_val=None):
    """Repeats: forward -> backward -> update (w = w - lr * dw). Returns the cost curves."""
    rng = np.random.default_rng(0)
    every = max(1, iterations // 200)                  # record the cost about 200 times
    hist = {"train": [], "val": [], "every": every, "exploded": False}
    with np.errstate(all="ignore"):
        for it in range(iterations + 1):
            if it % every == 0:
                hist["train"].append(cost(net, X, y))
                if X_val is not None:
                    hist["val"].append(cost(net, X_val, y_val))
                if not hist["train"][-1] < 1e6:        # also true for nan: lr is too big
                    hist["exploded"] = True
                    break
            if it == iterations:
                break
            A, Z, masks = forward(net, X, dropout, rng)
            dW, db = backward(net, A, Z, masks, y, l1, l2)
            for i in range(len(net["W"])):
                net["W"][i] -= lr * dW[i]
                net["b"][i] -= lr * db[i]
    return hist


# ---------- 7. gradient check: backprop gradient against a numerical gradient ----------
def gradient_check(net, X, y, eps=1e-5):
    """Returns a list of (name, backprop gradient, numerical gradient)."""
    dW, db = backward(net, *forward(net, X), y)
    rows = []
    for kind, params, grads in [("W", net["W"], dW), ("b", net["b"], db)]:
        for i in range(len(params)):
            for idx in np.ndindex(params[i].shape):
                old = params[i][idx]
                params[i][idx] = old + eps
                c_plus = cost(net, X, y)
                params[i][idx] = old - eps
                c_minus = cost(net, X, y)
                params[i][idx] = old                   # put the weight back
                rows.append((f"{kind}{i + 1}{list(idx)}", grads[i][idx], (c_plus - c_minus) / (2 * eps)))
    return rows


# ---------- 8. toy data: y = sin(x) + noise ----------
def make_data(n, noise, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n, 1))
    return X, np.sin(X) + rng.normal(0, noise, size=(n, 1))
