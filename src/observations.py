import numpy as np


FACT_GLOBAL_FEATURES = 6
FACT_LANE_COUNT = 8
FACT_LANE_FEATURES = 10
FACT_ACTION_COUNT = 5
FACT_ACTION_FEATURES = 5
FACT_FEATURE_SIZE = (
    FACT_GLOBAL_FEATURES
    + FACT_LANE_COUNT * FACT_LANE_FEATURES
    + FACT_ACTION_COUNT * FACT_ACTION_FEATURES
)

_ACTION_DELTAS = (
    (0, 0),   # no-op
    (-1, 0),  # left
    (0, -1),  # up
    (1, 0),   # right
    (0, 1),   # down
)


def spatial_observation(state):
    # Convert MinAtar's height-width-channel state to channel-first CNN input.
    return state.transpose(2, 0, 1).astype(np.float32)

# New state representations mostly implemented by AI
def fact_observation(state):
    # Build a compact feature vector from the player and the eight playable lanes.
    player_y, player_x = np.argwhere(state[:, :, 0])[0]
    entities = []
    lane_features = []
    enemy_count = 0
    gold_count = 0

    for y in range(1, 9):
        enemies = np.flatnonzero(state[y, :, 1])
        trails = np.flatnonzero(state[y, :, 2])
        gold = np.flatnonzero(state[y, :, 3])

        if len(enemies):
            x = int(enemies[0])
            is_gold = False
            enemy_count += len(enemies)
        elif len(gold):
            x = int(gold[0])
            is_gold = True
            gold_count += len(gold)
        else:
            # Keep one fixed-width feature block for every lane.
            lane_features.extend([0.0] * FACT_LANE_FEATURES)
            continue

        if len(trails):
            trail_x = int(trails[0])
            direction = (
                1.0 if trail_x < x else
                -1.0 if trail_x > x else
                0.0
            )
        else:
            # At a spawn edge, infer direction because the trail is off-board.
            direction = 1.0 if x == 0 else -1.0 if x == 9 else 0.0

        relative_x = x - player_x
        vertical_delta = y - player_y
        next_x = int(np.clip(x + direction, 0, 9))
        entity = {
            "x": x,
            "y": y,
            "direction": direction,
            "is_gold": is_gold,
        }
        entities.append(entity)

        # Lane feature order: entity type, x, direction, relative x/y,
        # closing direction, and projected horizontal distance.
        lane_features.extend([
            float(not is_gold),
            float(is_gold),
            x / 9.0,
            direction,
            relative_x / 9.0,
            abs(relative_x) / 9.0,
            vertical_delta / 7.0,
            abs(vertical_delta) / 7.0,
            float(direction != 0 and relative_x * direction < 0),
            abs(next_x - player_x) / 9.0,
        ])

    def nearest_distance(items, x, y):
        # Normalize Manhattan distance by the largest possible board distance.
        if not items:
            return 1.0

        return min(
            abs(item["x"] - x) + abs(item["y"] - y)
            for item in items
        ) / 16.0

    enemies = [item for item in entities if not item["is_gold"]]
    gold = [item for item in entities if item["is_gold"]]
    # Global context: player position, entity counts, and nearest distances.
    global_features = [
        player_x / 9.0,
        (player_y - 1) / 7.0,
        enemy_count / FACT_LANE_COUNT,
        gold_count / FACT_LANE_COUNT,
        nearest_distance(enemies, player_x, player_y),
        nearest_distance(gold, player_x, player_y),
    ]

    action_features = []
    # Match the agent's action order and estimate threats/rewards after one move.
    for delta_x, delta_y in _ACTION_DELTAS:
        action_x = int(np.clip(player_x + delta_x, 0, 9))
        action_y = int(np.clip(player_y + delta_y, 1, 8))

        enemy_current = nearest_distance(enemies, action_x, action_y)
        enemy_next = 1.0
        gold_current = nearest_distance(gold, action_x, action_y)
        gold_next = 1.0
        immediate_enemy_collision = 0.0

        # Predict entity positions one step ahead for each candidate action.
        if enemies:
            enemy_next = min(
                abs(
                    int(np.clip(item["x"] + item["direction"], 0, 9))
                    - action_x
                ) + abs(item["y"] - action_y)
                for item in enemies
            ) / 16.0

            immediate_enemy_collision = float(any(
                item["y"] == action_y
                and action_x in (
                    item["x"],
                    int(np.clip(item["x"] + item["direction"], 0, 9)),
                )
                for item in enemies
            ))

        if gold:
            gold_next = min(
                abs(
                    int(np.clip(item["x"] + item["direction"], 0, 9))
                    - action_x
                ) + abs(item["y"] - action_y)
                for item in gold
            ) / 16.0

        action_features.extend([
            enemy_current,
            enemy_next,
            gold_current,
            gold_next,
            immediate_enemy_collision,
        ])

    # Keep the observation size fixed and compatible with the fact model.
    return np.asarray(
        global_features + lane_features + action_features,
        dtype=np.float32,
    )


def flat_observation(state):
    # Flatten the channel-first spatial representation for dense models.
    return spatial_observation(state).reshape(-1)