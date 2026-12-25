import numpy as np
import time
import pandas as pd

from .pxp import assemble_hamiltonian, PARAMETER_NAMES
from .dynamics import time_evolution
from .observables import return_probability
from .scoring import revival_score


def scan_parameters(base_hamiltonian, components, initial_index, parameter_vectors, time_step=0.05, max_time=30):
    vectors = np.asarray(parameter_vectors, dtype=float)

    scores = np.zeros(len(vectors))
    periods = np.full(len(vectors), np.nan)
    actual_time_step = np.nan

    for position, parameters in enumerate(vectors):
        hamiltonian = assemble_hamiltonian(base_hamiltonian, components, parameters)
        times, evolved_states = time_evolution(hamiltonian, initial_index, time_step=time_step, max_time=max_time)
        del evolved_states
        actual_time_step = float(times[1] - times[0])
        probabilities = return_probability(evolved_states, initial_index)
        score, period = revival_score(probabilities, time_step=actual_time_step)
        scores[position] = score

        if period is not None:
            periods[position] = period

    return scores, periods, actual_time_step


def scan_parameter(base_hamiltonian, components, initial_index, parameter_name, parameter_values, base_parameters=None, parameter_names=PARAMETER_NAMES, time_step=0.05, max_time=30):
    if len(parameter_names) != len(components):
        raise ValueError("Parameter name and component counts differ")

    values = np.asarray(parameter_values, dtype=float)

    if base_parameters is None:
        base = np.zeros(len(components), dtype=float)
    else:
        base = np.asarray(base_parameters, dtype=float)
        if base.shape != (len(components),):
            raise ValueError(f"base_parameters must have shape ({len(components)},)")

    parameter_vectors = np.tile(base, (len(values), 1))
    parameter_vectors[:, parameter_names.index(parameter_name)] = values

    return scan_parameters(base_hamiltonian, components, initial_index, parameter_vectors, time_step=time_step, max_time=max_time)


def evaluate_parameter_vector(parameters, base_hamiltonian, components, initial_index, L, time_step=0.05, max_time=30):
    parameters = np.asarray(parameters, dtype=float)

    start_time = time.perf_counter()

    hamiltonian = assemble_hamiltonian(base_hamiltonian, components, parameters)

    times, evolved_states = time_evolution(hamiltonian, initial_index, time_step=time_step, max_time=max_time)

    actual_time_step = float(times[1] - times[0])

    probabilities = return_probability(evolved_states, initial_index)

    score, period = revival_score(probabilities, time_step=actual_time_step)

    runtime = time.perf_counter() - start_time

    result = dict(zip(PARAMETER_NAMES, parameters, strict=True))

    result["score"] = float(score)
    result["period"] = np.nan if period is None else float(period)
    result["runtime_seconds"] = runtime
    result["L"] = L
    result["time_step"] = actual_time_step
    result["requested_time_step"] = float(time_step)
    result["max_time"] = max_time

    return result


def evaluate_parameter_vectors(parameter_vectors, base_hamiltonian, components, initial_index, L, time_step=0.05, max_time=30):
    results = []

    for parameters in parameter_vectors:
        result = evaluate_parameter_vector(parameters, base_hamiltonian, components, initial_index, L, time_step=time_step, max_time=max_time)

        results.append(result)

    return pd.DataFrame(results)