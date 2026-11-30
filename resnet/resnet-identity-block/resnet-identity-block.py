import numpy as np

def identity_block(x, W1, W2):
    """
    Returns the identity residual-block output as a nested list.
    """
    x_initial = np.copy(x)
    W1 = np.array(W1)
    W2 = np.array(W2)
    x = ReLU(x @ np.transpose(W1))
    y = ReLU(x @ np.transpose(W2)+x_initial)
    return y
    


def ReLU(x):
    return x * (x > 0)