import numpy as np

def compute_gradient_with_skip(gradients_F: list, x: np.ndarray) -> np.ndarray:
    """
    Returns the gradient propagated through residual Jacobians.
    """
    gradients_F = np.array(gradients_F, dtype=float)
    for gradients_F_l in gradients_F:
        out = x @ gradients_F_l
        x = x + out
    return x

def compute_gradient_without_skip(gradients_F: list, x: np.ndarray) -> np.ndarray:
    """
    Returns the gradient propagated through plain Jacobians.
    """
    gradients_F = np.array(gradients_F, dtype=float)
    for gradients_F_l in gradients_F:
        x = x @ gradients_F_l 
    return x