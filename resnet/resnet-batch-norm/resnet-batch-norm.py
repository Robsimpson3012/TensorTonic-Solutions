import numpy as np

def batch_norm_block(x, W1, W2, gamma1, beta1, gamma2, beta2, mode):
    """
    Returns the normalized residual-block result and selected mode in a dictionary.
    """

    x = np.array(x, dtype=float)
    x_initial = np.copy(x)
    W1 = np.array(W1, dtype=float)
    W2 = np.array(W2, dtype=float)
    if mode == "post":
        x = ReLU(batch_norm(x @ W1, gamma1, beta1))
        out = ReLU(batch_norm(x @ W2, gamma2, beta2) + x_initial)
    else:
        x=ReLU(batch_norm(x, gamma1, beta1)) @ W1
        out =ReLU(batch_norm(x, gamma2, beta2)) @ W2 + x_initial
    return {
        "output": out,
        "mode": mode            
    }

def batch_norm(x, gamma, beta, eps=1e-5):
    mu = np.mean(x, axis=0)
    sigma_squared = np.var(x, axis = 0)
    x_hat = (x-mu)/np.sqrt(sigma_squared + eps)
    return gamma*x_hat + beta

def ReLU(x):
    return np.maximum(0, x)
    