import numpy as np

def resnet_forward(x, conv1, W1_b1, W2_b1, W1_b2, W2_b2, Ws_b2, fc):
    """
    Returns the network logits as a nested list.
    """

    x = np.array(x, dtype=float)
    identity = _ReLU(np.copy(x) @ conv1)
    conv1 = np.array(conv1, dtype=float)
    W1_b1 = np.array(W1_b1, dtype=float)
    W2_b1 = np.array(W2_b1, dtype=float)
    W1_b2 = np.array(W1_b2, dtype=float)
    W2_b2 = np.array(W2_b2, dtype=float)
    Ws_b2 = np.array(Ws_b2, dtype=float)
    fc = np.array(fc, dtype=float)
    
    x = _ReLU((identity @ W1_b1))
    y_b1 = _ReLU((x @ W2_b1) + identity)

    identity = y_b1 @ Ws_b2
    x = _ReLU((y_b1 @ W1_b2))
    y_b2 = _ReLU((x @ W2_b2) + identity)

    return y_b2 @ fc

def _ReLU(x):
    return np.maximum(0, x)

def _bn(x, gamma=1, beta=0, eps=1e-5):
    mu = np.mean(x, axis=0)
    sigma_squared = np.var(x, axis=0)
    x_hat = (x-mu)/(np.sqrt(sigma_squared+eps))
    return gamma*x_hat + beta