"""Characterization tests of V4.0 control and physics.

They record current behavior, including known limitations. They do not state
that the behavior is desirable. A failure means V4.0 behavior has changed and
earlier results may no longer be comparable.
"""

import math

import pytest

from galactica.environment.maneuvering_physics import apply_maneuvering_action
from galactica.environment.spaceship import SpaceshipState
from galactica.environment.velocity_controller import VelocityController


def make_ship(**state):
    return SpaceshipState(x=0.0, y=0.0, radius=3.0, **state)


def control_step(ship, desired_vx, desired_vy):
    """Apply one controller and physics step, as the V4.0 environment does."""
    action = VelocityController().calculate_action(ship, desired_vx, desired_vy)
    apply_maneuvering_action(
        ship,
        float(action[0]),
        max(0.0, float(action[1])),
        max(0.0, -float(action[1])),
        float(action[2]),
    )
    return action


@pytest.mark.parametrize(
    ("main", "reverse", "lateral", "velocity"),
    [
        (1.0, 0.0, 0.0, (1.0, 0.0)),
        (0.0, 1.0, 0.0, (-1.0, 0.0)),
        (0.0, 0.0, 1.0, (0.0, 0.6)),
    ],
)
def test_thruster_accelerations(main, reverse, lateral, velocity):
    ship = make_ship()

    apply_maneuvering_action(ship, 0.0, main, reverse, lateral)

    assert (ship.vx, ship.vy) == pytest.approx(velocity)


def test_position_uses_updated_velocity():
    ship = make_ship(vx=1.0)

    apply_maneuvering_action(ship, 0.0, 1.0, 0.0, 0.0)

    assert ship.x == pytest.approx(2.0)


def test_fuel_cost_is_sum_of_thrusts_and_scales_when_low():
    ship = make_ship(fuel=0.5)

    apply_maneuvering_action(ship, 0.0, 1.0, 0.0, 1.0)

    assert (ship.vx, ship.vy) == pytest.approx((0.25, 0.15))
    assert ship.fuel == pytest.approx(0.0)


def test_controller_never_steers():
    action = VelocityController().calculate_action(make_ship(angle=1.0), -3.0, 4.0)

    assert action[0] == pytest.approx(0.0)


def test_desired_speed_is_limited():
    controller = VelocityController()

    limited = controller.calculate_action(make_ship(), 50.0, 0.0)
    maximum = controller.calculate_action(make_ship(), 5.0, 0.0)

    assert limited == pytest.approx(maximum)


@pytest.mark.parametrize(
    ("degrees", "velocity"),
    [
        (0, (1.0, 0.0)),
        (45, (0.8 * math.sqrt(2), 0.2 * math.sqrt(2))),
        (90, (0.6, 0.0)),
    ],
)
def test_saturated_response_depends_on_heading(degrees, velocity):
    ship = make_ship(angle=math.radians(degrees))

    control_step(ship, 5.0, 0.0)

    assert (ship.vx, ship.vy) == pytest.approx(velocity, abs=1e-6)


def test_worst_saturated_direction_error():
    worst = 0.0

    for heading in range(0, 360, 5):
        for command in range(0, 360, 5):
            ship = make_ship(angle=math.radians(heading))
            target = math.radians(command)
            control_step(ship, 5 * math.cos(target), 5 * math.sin(target))
            error = math.atan2(ship.vy, ship.vx) - target
            worst = max(worst, abs(math.remainder(error, math.tau)))

    assert math.degrees(worst) == pytest.approx(34.9, abs=0.1)


@pytest.mark.parametrize(
    ("degrees", "steps", "distance"),
    [(0, 4, 10.0), (90, 7, 18.2)],
)
def test_braking_distance_depends_on_heading(degrees, steps, distance):
    ship = make_ship(vx=5.0, angle=math.radians(degrees))
    count = 0

    while math.hypot(ship.vx, ship.vy) > 1.0 and count < 50:
        control_step(ship, 0.0, 0.0)
        count += 1

    assert count == steps
    assert ship.x == pytest.approx(distance, abs=0.05)
