from scipy.sparse import csr_matrix

from .sampling import PARAMETER_NAMES


TERM_METADATA = {
    "lambda2": {"range": 2, "locality": 4},
    "lambda3": {"range": 3, "locality": 4},
    "lambda22": {"range": 2, "locality": 5},
    "delta": {"range": 0, "locality": 1},
    "V": {"range": 2, "locality": 2},
}


class basisStates:
    def __init__(self, L):
        self.L = L
        self.dim = 2**L

    def state(self, index):
        return format(index, f"0{self.L}b")

    def getIndex(self, state):
        return int(state, 2)

    def getAllBasisStates(self):
        return [self.state(i) for i in range(self.dim)]

    def x(self, index, site):
        if index is None:
            return None

        # Site 0 corresponds to the leftmost bit of the binary string.
        bit = 1 << (self.L - 1 - site % self.L)
        return index ^ bit

    def z(self, index, site):
        if index is None:
            return 0

        bit = 1 << (self.L - 1 - site % self.L)
        return -1 if index & bit else 1

    def p(self, index, site):
        if index is None:
            return None

        bit = 1 << (self.L - 1 - site % self.L)
        return None if index & bit else index

    def pxp(self, index, site):
        new_index = self.p(index, site - 1)

        if new_index is None:
            return None

        new_index = self.p(new_index, site + 1)

        if new_index is None:
            return None

        return self.x(new_index, site)

    def translate(self, index, shift=1):
        if index is None:
            return None

        shift = shift % self.L
        state = self.state(index)
        translated_state = state[-shift:] + state[:-shift]
        return self.getIndex(translated_state)


def build_constrained_basis(L):
    if L < 2:
        raise ValueError("The periodic constrained basis requires L >= 2")

    basis = [0]

    for site in range(L):
        new_states = []
        current_bit = 1 << site

        for state in basis:
            if site > 0:
                previous_bit = 1 << (site - 1)

                if state & previous_bit:
                    continue

            # Periodic boundary conditions
            if site == L - 1 and state & 1:
                continue

            new_state = state | current_bit
            new_states.append(new_state)

        basis.extend(new_states)

    return basis


def build_deformed_pxp_hamiltonian(state, lambda2=0, lambda3=0, lambda22=0, delta=0, V=0, J=1, indices=None):
    if state.L < 2:
        raise ValueError("The periodic PXP Hamiltonian requires L >= 2")

    # Prevent a Z factor from acting on the flipped site.
    if (state.L == 2 and lambda2 != 0) or (state.L == 3 and lambda3 != 0):
        raise ValueError("A deformation wraps onto the flipped site")

    rows = []
    cols = []
    data = []

    if indices is None:
        basis = range(state.dim)
        index_map = None
    else:
        basis = tuple(indices)
        index_map = {index: position for position, index in enumerate(basis)}

    shape = (len(basis), len(basis))

    for col, i in enumerate(basis):
        diagonal = 0

        for site in range(state.L):
            # Diagonal terms
            n_i = (1 - state.z(i, site)) / 2
            n_i2 = (1 - state.z(i, site + 2)) / 2

            diagonal += J * (delta * n_i + V * n_i * n_i2)

            # Off-diagonal terms
            j = state.pxp(i, site)

            if j is not None:
                row = j if index_map is None else index_map.get(j)

                if row is not None:
                    coefficient = J * (1
                        + lambda2 * (state.z(i, site - 2) + state.z(i, site + 2))
                        + lambda3 * (state.z(i, site - 3) + state.z(i, site + 3))
                        + lambda22 * (state.z(i, site - 2) * state.z(i, site + 2))
                    )

                    if coefficient != 0:
                        rows.append(row)
                        cols.append(col)
                        data.append(coefficient)

        if diagonal != 0:
            rows.append(col)
            cols.append(col)
            data.append(diagonal)

    return csr_matrix((data, (rows, cols)), shape=shape)


def build_hamiltonian_components(state, indices, J=1):
    indices = None if indices is None else tuple(indices)

    base_hamiltonian = build_deformed_pxp_hamiltonian(state, J=J, indices=indices)
    components = []

    for name in PARAMETER_NAMES:
        unit_hamiltonian = build_deformed_pxp_hamiltonian(state, J=J, indices=indices, **{name: 1})

        component = (unit_hamiltonian - base_hamiltonian).tocsr()
        component.eliminate_zeros()
        components.append(component)

    return base_hamiltonian, components


def assemble_hamiltonian(base_hamiltonian, components, parameters):
    if len(parameters) != len(components):
        raise ValueError("Parameter and component counts differ")

    H = base_hamiltonian.copy()

    for value, component in zip(parameters, components):
        if value != 0:
            H = H + value * component

    H = H.tocsr()
    H.eliminate_zeros()
    return H


def build_lambda2_components(state, indices):
    indices = None if indices is None else tuple(indices)

    base_hamiltonian = build_deformed_pxp_hamiltonian(state, indices=indices)
    unit_hamiltonian = build_deformed_pxp_hamiltonian(state, lambda2=1, indices=indices)

    deformation_hamiltonian = (unit_hamiltonian - base_hamiltonian).tocsr()
    deformation_hamiltonian.eliminate_zeros()

    return base_hamiltonian, deformation_hamiltonian


def assemble_lambda2_hamiltonian(base_hamiltonian, deformation_hamiltonian, lambda2):
    return assemble_hamiltonian(base_hamiltonian, [deformation_hamiltonian], [lambda2])


def neel_index(state, indices):
    if state.L % 2 != 0:
        raise ValueError("The Neel state requires even L")

    return list(indices).index(state.getIndex("10" * (state.L // 2)))


def subset_metadata(active_indices):
    # Range and locality refer to deformation terms, not bare PXP.
    names = [PARAMETER_NAMES[i] for i in active_indices]

    return {
        "subset": "bare_PXP" if not names else "+".join(names),
        "n_terms": len(names),
        "max_range": max((TERM_METADATA[n]["range"] for n in names), default=0),
        "max_locality": max((TERM_METADATA[n]["locality"] for n in names), default=0),
    }
