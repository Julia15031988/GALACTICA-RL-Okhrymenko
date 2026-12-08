from galactica.environment.asteroid import AsteroidState
from galactica.environment.path_validator import is_field_navigable
from galactica.environment.space_env_v4 import SpaceEnvV4


def check_path(ship, asteroids):
    return is_field_navigable(
        spaceship=ship,
        asteroids=asteroids,
        goal_x=90.0,
        goal_y=50.0,
        goal_radius=5.0,
        field_width=100.0,
        field_height=100.0,
    )


def test_empty_field_is_navigable():
    env = SpaceEnvV4(asteroid_count=0)

    try:
        env.reset(seed=42)

        assert check_path(env.spaceship, []) is True
    finally:
        env.close()


def test_single_asteroid_can_be_avoided():
    env = SpaceEnvV4(asteroid_count=0)

    try:
        env.reset(seed=42)

        asteroid = AsteroidState(
            x=50.0,
            y=50.0,
            radius=5.0,
        )

        assert check_path(
            env.spaceship,
            [asteroid],
        ) is True
    finally:
        env.close()


def test_asteroid_wall_blocks_path():
    env = SpaceEnvV4(asteroid_count=0)

    try:
        env.reset(seed=42)

        # A continuous wall across the field.
        asteroids = [
            AsteroidState(
                x=50.0,
                y=float(y),
                radius=5.0,
            )
            for y in range(0, 101, 8)
        ]

        assert check_path(
            env.spaceship,
            asteroids,
        ) is False
    finally:
        env.close()
