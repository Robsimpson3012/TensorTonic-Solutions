import numpy as np

def bottleneck_block(x, W1, W2, W3, Ws):
    """
    Returns the bottleneck residual-block output as a nested list.
    """
    x = np.array(x, dtype=float)
    x_initial = np.copy(x)
    shortcut = x_initial @ Ws
    W1 = np.array(W1, dtype=float)
    W2 = np.array(W2, dtype=float)
    W3 = np.array(W3, dtype=float)
    shortcut = x @ Ws if Ws is not None else x
    x = relu(x @ W1)
    x = relu(x @ W2)
    return relu(x @ W3 + shortcut)


def relu(x):
    return np.maximum(0, x)