"""
Easing functions for studio-quality animations.

Each function maps t in [0, 1] to a value in [0, 1], controlling
how interpolation progresses between keyframes.
"""
import numpy as np


def linear(t):
    return t


def ease_in_quad(t):
    return t * t


def ease_out_quad(t):
    return t * (2 - t)


def ease_in_out_quad(t):
    return np.where(t < 0.5, 2 * t * t, -1 + (4 - 2 * t) * t)


def ease_in_cubic(t):
    return t ** 3


def ease_out_cubic(t):
    return (t - 1) ** 3 + 1


def ease_in_out_cubic(t):
    return np.where(
        t < 0.5,
        4 * t ** 3,
        (t - 1) * (2 * t - 2) ** 2 + 1
    )


def ease_in_out_quart(t):
    return np.where(
        t < 0.5,
        8 * t ** 4,
        1 - 8 * (t - 1) ** 4
    )


def ease_in_out_sine(t):
    return 0.5 * (1 - np.cos(np.pi * t))


def ease_out_expo(t):
    return np.where(t == 1.0, 1.0, 1 - 2 ** (-10 * t))


def ease_out_back(t):
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


EASING_FUNCTIONS = {
    'linear': linear,
    'ease_in_quad': ease_in_quad,
    'ease_out_quad': ease_out_quad,
    'ease_in_out_quad': ease_in_out_quad,
    'ease_in_cubic': ease_in_cubic,
    'ease_out_cubic': ease_out_cubic,
    'ease_in_out_cubic': ease_in_out_cubic,
    'ease_in_out_quart': ease_in_out_quart,
    'ease_in_out_sine': ease_in_out_sine,
    'ease_out_expo': ease_out_expo,
    'ease_out_back': ease_out_back,
}


def get_easing_func(name_or_func):
    """Get an easing function by name or return the callable directly."""
    if callable(name_or_func):
        return name_or_func
    if isinstance(name_or_func, str):
        if name_or_func in EASING_FUNCTIONS:
            return EASING_FUNCTIONS[name_or_func]
        raise ValueError(
            f"Unknown easing function '{name_or_func}'. "
            f"Available: {list(EASING_FUNCTIONS.keys())}"
        )
    raise TypeError(f"Expected string or callable, got {type(name_or_func)}")


def apply_easing(df_values, df_ranks, steps_per_period, easing='ease_in_out_cubic'):
    """
    Re-interpolate values and ranks using an easing function instead of linear.

    Takes the already-interpolated DataFrames and applies easing to each
    segment between keyframes (original data points).

    Parameters
    ----------
    df_values : DataFrame
        Linearly interpolated values from prepare_wide_data
    df_ranks : DataFrame
        Linearly interpolated ranks from prepare_wide_data
    steps_per_period : int
        Number of interpolation steps between each original data point
    easing : str or callable
        Easing function name or callable

    Returns
    -------
    tuple of (df_values_eased, df_ranks_eased)
    """
    ease_func = get_easing_func(easing)
    n_rows = len(df_values)

    df_values_eased = df_values.copy()
    df_ranks_eased = df_ranks.copy()

    # Identify keyframe indices (every steps_per_period rows)
    keyframes = list(range(0, n_rows, steps_per_period))
    if keyframes[-1] != n_rows - 1:
        keyframes.append(n_rows - 1)

    for k in range(len(keyframes) - 1):
        start_idx = keyframes[k]
        end_idx = keyframes[k + 1]
        n_steps = end_idx - start_idx

        if n_steps <= 1:
            continue

        # Create eased t values for this segment
        t_linear = np.linspace(0, 1, n_steps + 1)
        t_eased = ease_func(t_linear)

        # Apply easing to values
        start_vals = df_values.iloc[start_idx].values
        end_vals = df_values.iloc[end_idx].values
        for j, t in enumerate(t_eased[1:-1], 1):
            idx = start_idx + j
            df_values_eased.iloc[idx] = start_vals + t * (end_vals - start_vals)

        # Apply easing to ranks
        start_ranks = df_ranks.iloc[start_idx].values
        end_ranks = df_ranks.iloc[end_idx].values
        for j, t in enumerate(t_eased[1:-1], 1):
            idx = start_idx + j
            df_ranks_eased.iloc[idx] = start_ranks + t * (end_ranks - start_ranks)

    return df_values_eased, df_ranks_eased
