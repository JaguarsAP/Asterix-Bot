import numpy as np

##This code was AI generated
def spatial_observation(state):

    return state.transpose(2, 0, 1).astype(np.float32)


def fact_observation(state):

    features = []

    # Extract player coordinates
    player_y, player_x = np.argwhere(state[:, :, 0])[0]

    # Normalize coordinates
    features.extend([
        player_x / 9.0,
        player_y / 9.0
    ])

    # Iterate through the eight playable rows
    for y in range(1, 9):

        enemies = np.flatnonzero(state[y, :, 1])
        trails = np.flatnonzero(state[y, :, 2])
        gold = np.flatnonzero(state[y, :, 3])

        trail_x = int(trails[0]) if len(trails) > 0 else None

        # Keep separate [present, position, direction] features for each type.
        for positions in (enemies, gold):

            if len(positions) == 0:
                features.extend([0.0, 0.0, 0.0])
                continue

            x = int(positions[0])
            direction = 0.0

            if trail_x is not None:

                if trail_x < x:
                    direction = 1.0

                elif trail_x > x:
                    direction = -1.0

            features.extend([1.0, x / 9.0, direction])

    return np.array(features, dtype=np.float32)


def flat_observation(state):

    return spatial_observation(state).reshape(-1)