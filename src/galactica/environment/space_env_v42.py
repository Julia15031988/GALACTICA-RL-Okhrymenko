from dataclasses import replace

from galactica.environment.sensors import scan_radar
from galactica.environment.space_env_v2 import SpaceEnvV2
from galactica.environment.space_env_v4 import SpaceEnvV4

# Position of the radar readings inside the observation vector.
RADAR_SLICE = slice(7, 79)


class WorldFrameRadarSpaceEnvV2(SpaceEnvV2):
    """
    SpaceEnvV2 whose radar rays are fixed in the world frame.

    Ray 0 points along +x and indices increase counter-clockwise,
    independently of the spaceship heading.
    """

    def _get_observation(self):
        observation = super()._get_observation()

        # Scan from a copy so the real heading is never modified.
        observation[RADAR_SLICE] = scan_radar(
            spaceship=replace(self.spaceship, angle=0.0),
            asteroids=self.asteroids,
            num_rays=self.num_rays,
            max_distance=self.radar_max_distance,
            field_width=self.field_width,
            field_height=self.field_height,
        )

        return observation


class SpaceEnvV42(SpaceEnvV4):
    """
    GALACTICA-RL V4.2.

    V4.0 with a world-frame radar. Physics, controller, actions,
    reward, termination and asteroid generation are unchanged.

    The observation has the same shape as in V4.0, but the radar
    readings have a different meaning. Policies trained with the
    ship-frame radar must not be reused with this environment.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Replace only the sensor model of the wrapped environment.
        self.base_env = WorldFrameRadarSpaceEnvV2(asteroid_count=0)
        self.observation_space = self.base_env.observation_space
