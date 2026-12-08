
import numpy as np

from galactica.environment.spaceship import SpaceshipState
from galactica.environment.asteroid import AsteroidState


class AsteroidPlacementError(ValueError):
    """Raised when random placement cannot fit all asteroids."""


def generate_asteroid(
    rng: np.random.Generator,
    width: float,
    height: float,
    min_radius: float,
    max_radius: float,
) -> AsteroidState:
    """Generate a random stationary asteroid."""

    if width <= 0 or height <= 0:
        raise ValueError("Field dimensions must be positive.")

    if min_radius <= 0 or max_radius < min_radius:
        raise ValueError("Invalid asteroid radius range.")

    radius = rng.uniform(min_radius, max_radius)

    if width < 2 * radius or height < 2 * radius:
        raise ValueError("Asteroid does not fit inside the field.")

    x = rng.uniform(radius, width - radius)
    y = rng.uniform(radius, height - radius)

    return AsteroidState(
        x=x,
        y=y,
        radius=radius,
    )


def generate_asteroid_field(
    rng: np.random.Generator,
    spaceship: SpaceshipState,
    count: int,
    width: float,
    height: float,
    min_radius: float,
    max_radius: float,
    safety_margin: float = 5.0,
    max_attempts: int = 1000,
    goal_x: float | None = None,
    goal_y: float | None = None,
    goal_radius: float = 0.0,
) -> list[AsteroidState]:
    """Generate non-overlapping asteroids outside safety zones."""

    if count < 0:
        raise ValueError("Asteroid count cannot be negative.")

    if safety_margin < 0:
        raise ValueError("Safety margin cannot be negative.")

    if max_attempts <= 0:
        raise ValueError("Max attempts must be positive.")

    if goal_radius < 0:
        raise ValueError("Goal radius cannot be negative.")

    if (goal_x is None) != (goal_y is None):
        raise ValueError("Goal coordinates must be provided together.")

    asteroids = []

    for _ in range(count):
        for _ in range(max_attempts):
            asteroid = generate_asteroid(
                rng=rng,
                width=width,
                height=height,
                min_radius=min_radius,
                max_radius=max_radius,
            )

            distance = np.hypot(
                spaceship.x - asteroid.x,
                spaceship.y - asteroid.y,
            )

            min_distance = (
                spaceship.radius
                + asteroid.radius
                + safety_margin
            )

            if distance < min_distance:
                continue

            if goal_x is not None and goal_y is not None:
                goal_distance = np.hypot(
                    goal_x - asteroid.x,
                    goal_y - asteroid.y,
                )

                goal_min_distance = (
                    goal_radius
                    + asteroid.radius
                    + safety_margin
                )

                if goal_distance < goal_min_distance:
                    continue

            overlaps = any(
                np.hypot(
                    asteroid.x - other.x,
                    asteroid.y - other.y,
                ) < asteroid.radius + other.radius
                for other in asteroids
            )

            if not overlaps:
                asteroids.append(asteroid)
                break

        else:
            raise AsteroidPlacementError(
                "Could not place all asteroids safely."
            )

    return asteroids
