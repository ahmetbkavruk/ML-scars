import numpy as np

def return_probability(evolved_states, initial_index):
    probabilities = np.abs(evolved_states[:, initial_index])**2

    return probabilities


def state_infidelity(psi1, psi2):
    overlap = np.vdot(psi1, psi2)

    norm1 = np.vdot(psi1, psi1).real
    norm2 = np.vdot(psi2, psi2).real

    fidelity = abs(overlap)**2 / (norm1 * norm2)

    return max(0.0, 1 - fidelity)


def energy_expectation(H, psi):
    return np.vdot(psi, H @ psi).real


def staggered_density(evolved_states, state, indices):
    staggered_values = np.zeros(len(indices))

    for position, i in enumerate(indices):

        for site in range(state.L):
            n_i = (1 - state.z(i, site)) / 2
            sign = (-1)**site

            staggered_values[position] += sign * n_i / state.L

    probabilities = np.abs(evolved_states)**2

    densities = probabilities @ staggered_values

    return densities


def entanglement_entropy(evolved_states, state, indices):
    left_size = state.L // 2
    right_size = state.L - left_size

    left_dimension = 2**left_size
    right_dimension = 2**right_size

    right_mask = 2**right_size - 1

    left_indices = []
    right_indices = []

    for index in indices:

        left_index = index >> right_size
        right_index = index & right_mask

        left_indices.append(left_index)
        right_indices.append(right_index)

    entropies = []

    for psi in evolved_states:
        coefficient_matrix = np.zeros((left_dimension, right_dimension), dtype=complex)

        for position in range(len(indices)):
            left_index = left_indices[position]
            right_index = right_indices[position]

            coefficient_matrix[left_index, right_index] = psi[position]

        # Schmidt coefficients
        singular_values = np.linalg.svd(coefficient_matrix, compute_uv=False)

        eigenvalues = singular_values**2

        # Avoid log(0)
        eigenvalues = eigenvalues[eigenvalues > 1e-14]

        entropy = -np.sum(eigenvalues * np.log(eigenvalues))

        entropies.append(entropy)

    return np.array(entropies)