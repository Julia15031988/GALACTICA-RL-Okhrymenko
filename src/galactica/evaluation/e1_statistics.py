"""Statistics and decision rules fixed by the E1 protocol."""

from itertools import combinations, product

import numpy as np

SEED_COUNT = 10
ALPHA = 0.05
# Two-sided 95% Student t quantile for 9 degrees of freedom.
T_QUANTILE_DF9 = 2.2621571628
# Rank of the sign-flip interval limits among the 1023 subset means.
SIGN_FLIP_RANK = 25

MINIMUM_REDUCTION = 10.0
MINIMUM_ABLATION_EFFECT = 5.0
MAXIMUM_SUCCESS_LOSS = 5.0
MINIMUM_CLEAR_SUCCESS = 80.0


def _as_seed_values(values):
    array = np.asarray(values, dtype=float)

    if array.shape != (SEED_COUNT,) or not np.all(np.isfinite(array)):
        raise ValueError(f"Expected {SEED_COUNT} finite values, one per seed.")

    return array


def sign_flip_p_value(differences):
    """Exact two-sided sign-flip test of a zero mean difference."""
    values = _as_seed_values(differences)
    signs = np.array(list(product((1.0, -1.0), repeat=SEED_COUNT)))
    statistics = np.abs(signs @ values)
    observed = abs(values.sum())

    return float(np.mean(statistics >= observed - 1e-9))


def sign_flip_interval(differences):
    """95% interval obtained by inverting the sign-flip test."""
    values = _as_seed_values(differences)
    means = sorted(
        np.mean(subset)
        for size in range(1, SEED_COUNT + 1)
        for subset in combinations(values, size)
    )

    return float(means[SIGN_FLIP_RANK - 1]), float(means[-SIGN_FLIP_RANK])


def t_interval(differences):
    """95% Student t interval of the mean difference."""
    values = _as_seed_values(differences)
    half_width = T_QUANTILE_DF9 * values.std(ddof=1) / np.sqrt(SEED_COUNT)

    return float(values.mean() - half_width), float(values.mean() + half_width)


def _at_least(value, threshold):
    # Rounding keeps exact threshold values from failing by float error.
    return round(float(value), 9) >= threshold


def decide(
    *,
    blocked_collision_control,
    blocked_collision_world,
    blocked_collision_world_ablated,
    success_control,
    success_world,
    clear_success_control,
    clear_success_world,
):
    """
    Apply the E1 decision rules.

    Every argument holds 10 percentages ordered by training seed.
    """
    reduction = _as_seed_values(blocked_collision_control) - _as_seed_values(
        blocked_collision_world
    )
    ablation = _as_seed_values(blocked_collision_world_ablated) - _as_seed_values(
        blocked_collision_world
    )
    success_loss = np.mean(_as_seed_values(success_control)) - np.mean(
        _as_seed_values(success_world)
    )
    clear_control = np.mean(_as_seed_values(clear_success_control))
    clear_world = np.mean(_as_seed_values(clear_success_world))

    report = {
        "reduction_by_seed": [float(value) for value in reduction],
        "reduction_mean": float(reduction.mean()),
        "reduction_p": sign_flip_p_value(reduction),
        "reduction_t_interval": t_interval(reduction),
        "reduction_sign_flip_interval": sign_flip_interval(reduction),
        "ablation_effect_by_seed": [float(value) for value in ablation],
        "ablation_effect_mean": float(ablation.mean()),
        "ablation_effect_p": sign_flip_p_value(ablation),
        "success_loss": float(success_loss),
        "clear_success_control": float(clear_control),
        "clear_success_world": float(clear_world),
    }

    valid = _at_least(clear_control, MINIMUM_CLEAR_SUCCESS) and _at_least(
        clear_world, MINIMUM_CLEAR_SUCCESS
    )
    reduced = (
        _at_least(report["reduction_mean"], MINIMUM_REDUCTION)
        and report["reduction_p"] < ALPHA
    )
    uses_radar = (
        _at_least(report["ablation_effect_mean"], MINIMUM_ABLATION_EFFECT)
        and report["ablation_effect_p"] < ALPHA
    )
    keeps_success = round(float(success_loss), 9) <= MAXIMUM_SUCCESS_LOSS
    effect_excluded = not any(
        _at_least(report[key][1], MINIMUM_REDUCTION)
        for key in ("reduction_t_interval", "reduction_sign_flip_interval")
    )

    if not valid:
        verdict, reason = "inconclusive", "basic task not learned"
    elif reduced and uses_radar and keeps_success:
        verdict, reason = "supported", "all conditions hold"
    elif effect_excluded:
        verdict, reason = "rejected", "target effect excluded by both intervals"
    elif reduced and not uses_radar:
        verdict, reason = "inconclusive", "gain not shown to come from radar"
    else:
        verdict, reason = "inconclusive", "conditions not met, effect not excluded"

    return {"verdict": verdict, "reason": reason, **report}
