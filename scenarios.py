"""
scenarios.py - defines every run in the project's simulation grid.

Each run is one combination of environment (thus escape velocity), initial population,
detector network, and seed. run_all.py uses this list to launch the runs,
and check_runs.py uses it to report what happened to each one.

GC gets 100 seeds instead of 25 because at v_esc = 30 km/s most chains
lose their first remnant, leaving very few events to reconstruct.
"""

ENVS = ["agn", "nsc", "gc"] # The 3 environments: AGN, NSC, GC (globular cluster)
POPS = ["baseline", "metal_poor", "metal_rich", "gwtc3"] # The 4 initial populations: baseline, metal-poor, metal-rich, and gwtc3
NETWORKS = ["ce_et", "lvk", "lvk_lin"] # The 3 detector networks: CE+ET, LVK, and LVK+LIGO India

# AGN and NSC: seeds 1-25 for every population. AGN escape velocity is set to 2000 km/s, NSC escape velocity is set to 500 km/s.
N_SEEDS = 25

# GC: seeds 1-100 for every population. GC escape velocity is set to 30 km/s.
N_GC_SEEDS = 100

# This is from my experience but should not be counted on as a hard rule: for each population, these are the seeds that will produce at least one retained remnant in a GC environment. The rest will lose their first remnant and have nothing to reconstruct.
EXPECTED_GC_RETAINED = {
    "baseline":   [66, 67],
    "metal_poor": [38, 48, 80],
    "metal_rich": [25, 33, 38, 66, 80, 87],
    "gwtc3":      [33, 38, 48],
}


def tag(seed, env, pop, network):
    # The name run_one.py gives this run, e.g. nsc_baseline_ce_et_seed26.
    return f"{env}_{pop}_{network}_seed{seed}"


def all_runs():
    # Every run in the grid, slowest environment (AGN) first.
    runs = []
    for env in ENVS:
        for pop in POPS:
            seeds = range(1, N_GC_SEEDS + 1) if env == "gc" else range(1, N_SEEDS + 1)
            for network in NETWORKS:
                for seed in seeds:
                    runs.append({"seed": seed, "env": env, "pop": pop, "network": network})
    return runs
