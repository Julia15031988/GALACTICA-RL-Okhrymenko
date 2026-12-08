import math
from collections import deque

import numpy as np


def is_field_navigable(
    spaceship,
    asteroids,
    goal_x,
    goal_y,
    goal_radius,
    field_width,
    field_height,
    safety_margin=2.0,
    grid_step=1.0,
):
    """
    Check whether a collision-free path exists
    from the spaceship to the docking zone.

    Uses grid-based breadth-first search (BFS).
    """

    if grid_step <= 0:
        raise ValueError("grid_step must be positive.")

    nx = int(math.floor(field_width / grid_step)) + 1
    ny = int(math.floor(field_height / grid_step)) + 1

    clearance = spaceship.radius + safety_margin

    blocked = np.zeros((nx, ny), dtype=bool)

    for ix in range(nx):
        x = ix * grid_step

        for iy in range(ny):
            y = iy * grid_step

            # Keep the whole ship inside the field.
            if (
                x < clearance
                or x > field_width - clearance
                or y < clearance
                or y > field_height - clearance
            ):
                blocked[ix, iy] = True
                continue

            for asteroid in asteroids:
                distance = math.hypot(
                    x - asteroid.x,
                    y - asteroid.y,
                )

                minimum_distance = (
                    asteroid.radius + clearance
                )

                if distance <= minimum_distance:
                    blocked[ix, iy] = True
                    break

    start = (
        round(spaceship.x / grid_step),
        round(spaceship.y / grid_step),
    )

    if not (
        0 <= start[0] < nx
        and 0 <= start[1] < ny
    ):
        return False

    if blocked[start]:
        return False

    queue = deque([start])
    visited = {start}

    directions = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    ]

    while queue:
        ix, iy = queue.popleft()

        x = ix * grid_step
        y = iy * grid_step

        distance_to_goal = math.hypot(
            x - goal_x,
            y - goal_y,
        )

        if distance_to_goal <= goal_radius:
            return True

        for dx, dy in directions:
            neighbor = (ix + dx, iy + dy)

            if not (
                0 <= neighbor[0] < nx
                and 0 <= neighbor[1] < ny
            ):
                continue

            if neighbor in visited:
                continue

            if blocked[neighbor]:
                continue

            visited.add(neighbor)
            queue.append(neighbor)

    return False
