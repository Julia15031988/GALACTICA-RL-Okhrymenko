"""General physical invariants of maneuvering control.

These properties must hold for any environment version. A failure means a bug.
"""

import math

import pytest

from galactica.environment.maneuvering_physics import apply_maneuvering_action
from galactica.environment.spaceship import SpaceshipState
from galactica.environment.velocity_controller import VelocityController


def make_ship(**state):
    return SpaceshipState(x=50.0, y=50.0, radius=3.0, **state)


def rotate(x, y, angle):
    return (
        x * math.cos(angle) - y * math.sin(angle),
        x * math.sin(angle) + y * math.cos(angle),
    )


def test_velocity_is_conserved_without_thrust():
    ship = make_ship(vx=1.5, vy=-0.5, angle=0.7)

    apply_maneuvering_action(ship, 0.0, 0.0, 0.0, 0.0)

    assert (ship.vx, ship.vy) == pytest.approx((1.5, -0.5))
    assert ship.fuel == pytest.approx(100.0)


def test_empty_tank_gives_no_acceleration():
    ship = make_ship(vx=1.0, fuel=0.0)

    apply_maneuvering_action(ship, 0.0, 1.0, 0.0, 1.0)

    assert (ship.vx, ship.vy) == pytest.approx((1.0, 0.0))
    assert ship.fuel == pytest.approx(0.0)


def test_fuel_never_becomes_negative():
    ship = make_ship(fuel=0.3)

    apply_maneuvering_action(ship, 0.0, 1.0, 0.0, 1.0)

    assert ship.fuel == pytest.approx(0.0)


@pytest.mark.parametrize("turn", [0.4, math.pi / 2, 2.8])
def test_physics_is_rotation_equivariant(turn):
    ship = make_ship(vx=1.0, vy=0.5, angle=0.3)
    vx, vy = rotate(1.0, 0.5, turn)
    rotated = make_ship(vx=vx, vy=vy, angle=0.3 + turn)

    for body in (ship, rotated):
        apply_maneuvering_action(body, 0.2, 0.7, 0.0, 0.4)

    assert (rotated.vx, rotated.vy) == pytest.approx(rotate(ship.vx, ship.vy, turn))


@pytest.mark.parametrize("degrees", [0, 37, 90, 181, 300])
def test_unsaturated_acceleration_is_parallel_to_velocity_error(degrees):
    ship = make_ship(angle=math.radians(degrees))
    action = VelocityController().calculate_action(ship, 0.4, 0.3)

    apply_maneuvering_action(
        ship,
        float(action[0]),
        max(0.0, float(action[1])),
        max(0.0, -float(action[1])),
        float(action[2]),
    )

    assert math.atan2(ship.vy, ship.vx) == pytest.approx(
        math.atan2(0.3, 0.4), abs=1e-6
    )
