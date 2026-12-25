import numpy as np
from .evaluation import scan_parameters

def numerical_response_matrix(kinetic_parameters, base_hamiltonian, components, initial_index, h=0.01, time_step=0.05, max_time=30):
    perturbations = np.array([
        [0, 0],
        [h, 0],
        [0, h],
        [h, h],
        [h, -h]
    ])

    kinetic_vectors = np.tile(kinetic_parameters, (len(perturbations), 1))

    parameter_vectors = np.column_stack((kinetic_vectors, perturbations))

    scores, periods, actual_time_step = scan_parameters(base_hamiltonian, components, initial_index, parameter_vectors, time_step=time_step, max_time=max_time)

    a = (scores[1] - scores[0]) / h**2
    b = (scores[3] - scores[4]) / (2 * h**2)
    c = (scores[2] - scores[0]) / h**2

    Q = np.array([[a, b / 2], [b / 2, c]])

    return scores[0], Q, periods


def response_properties(Q):
    eigenvalues, eigenvectors = np.linalg.eigh(Q)

    a = Q[0, 0]
    b = 2 * Q[0, 1]
    c = Q[1, 1]

    compensation_ratio = -b / (2 * c) if c < 0 else np.nan
    residual_response = a - b**2 / (4 * c) if c < 0 else np.nan

    curvature_ratio = np.min(np.abs(eigenvalues)) / np.max(np.abs(eigenvalues)) if np.max(np.abs(eigenvalues)) > 0 else np.nan

    return {
        "a": a,
        "b": b,
        "c": c,
        "eigenvalue_1": eigenvalues[0],
        "eigenvalue_2": eigenvalues[1],
        "compensation_ratio": compensation_ratio,
        "residual_response": residual_response,
        "curvature_ratio": curvature_ratio
    }