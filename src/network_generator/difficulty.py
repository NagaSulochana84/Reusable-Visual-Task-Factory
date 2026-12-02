
"""
INNODATA Track 2
Module 1: Random Metro Network Generator

File: difficulty.py

Purpose:
Randomly selects network complexity constraints.
No manual difficulty selection is required.
"""

import random


# Internal complexity profiles.
# These are not user-selectable options.

NETWORK_PROFILES = {

    "easy": {
        "stations": (10, 30),
        "routes": (3, 5),
        "interchanges": (1, 5)
    },

    "medium": {
        "stations": (31, 60),
        "routes": (5, 8),
        "interchanges": (4, 10)
    },

    "hard": {
        "stations": (61, 100),
        "routes": (8, 12),
        "interchanges": (8, 18)
    }
}


def generate_random_network_plan(seed=None):
    """
    Creates a random network generation plan.

    The complexity profile is selected automatically.
    The user does not need to provide a difficulty level.

    Args:
        seed: Optional value for reproducible generation.

    Returns:
        Random network generation constraints.
    """

    rng = random.Random(seed)

    # Randomly select one of the designed complexity ranges.
    profile_name = rng.choice(list(NETWORK_PROFILES.keys()))

    profile = NETWORK_PROFILES[profile_name]

    # Randomly determine network size.
    station_count = rng.randint(*profile["stations"])
    route_count = rng.randint(*profile["routes"])
    interchange_count = rng.randint(*profile["interchanges"])

    return {
        "complexity_band": profile_name,
        "station_count": station_count,
        "route_count": route_count,
        "interchange_count": interchange_count,
        "seed": seed
    }


if __name__ == "__main__":

    print("RANDOM METRO NETWORK PLANS")
    print("--------------------------")

    # Generate five sample plans.
    for i in range(5):

        plan = generate_random_network_plan()

        print(f"\nNetwork {i + 1}")
        print(f"Stations: {plan['station_count']}")
        print(f"Routes: {plan['route_count']}")
        print(f"Interchanges: {plan['interchange_count']}")
        print(f"Internal complexity: {plan['complexity_band']}")
