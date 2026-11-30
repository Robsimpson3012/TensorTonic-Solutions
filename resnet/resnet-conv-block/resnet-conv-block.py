import numpy as np

def conv_block(x, W1, W2, Ws):
    """
    Returns the projection residual-block output as a nested list.
    """
    x = np.array(x,dtype=float)
    x_initial = np.copy(x)
    W1 = np.array(W1, dtype=float)
    W2 = np.array(W2, dtype=float)
    Ws = np.array(Ws, dtype=float)
    x = relu(x @ W1)
    x = x @ W2
    x_initial = x_initial @ Ws
    return relu(x + x_initial)
    

def relu(z):
    return np.maximum(0, z)