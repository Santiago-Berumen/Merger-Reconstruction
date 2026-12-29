# Kick recovery for the reconstructed parents.
# ancestral no longer computes the kick, because the chains draw kicks from the
# stochastic gwModelRemP_flow. Here we use that same flow on the reconstructed parent
# posterior: draw n kicks per parent sample and see how many stay below v_esc.

import numpy as np
import pandas as pd
import h5py
from . import merger_tree 

# escape velocities (km/s) of the environments in run_one.py
v_esc_env = {"gc": 30, "nsc": 500, "agn": 2000}


def draw_kicks(posterior, n=50):
    """
    Draw n flow kicks (km/s) for every parent sample in the posterior, default n=50.

    posterior needs the columns mass_1_source, mass_2_source, a_1, a_2,
    cos_tilt_1 and cos_tilt_2. Returns an array of shape (number of samples, n).

    The flow is random: seed torch beforehand for reproducible kicks. In
    run_one.py the seed set at the start of the run already covers this.
    """
    flow = merger_tree.get_flow()   # the same flow the chains use, loaded once
    kicks = np.empty((len(posterior), n))
    for i, row in enumerate(posterior.itertuples(index=False)):
        # gwModels uses q = m1/m2 >= 1 and tilt angles rather than their cosines
        q = row.mass_1_source / row.mass_2_source
        tilt_1 = np.arccos(row.cos_tilt_1)
        tilt_2 = np.arccos(row.cos_tilt_2)
        kicks[i] = flow.sample(q, row.a_1, row.a_2, tilt_1, tilt_2, 0.0, 0.0, n_samples=n)[0]
    return kicks


def recover_kick(posterior, v_esc, true_kick=None, n=50):
    """
    Summarize the recovered kick of the reconstructed parents.

    P_i is the fraction of sample i's n kicks below v_esc, and P_ret is the mean of
    the P_i over all samples: the probability that the parents' remnant was retained.
    Every sample has n kicks, so P_ret is also the fraction of all kicks below v_esc.

    Returns a dict with the 5/50/95 percentiles of the recovered kick, P_ret at
    v_esc and at every environment in v_esc_env, and, if true_kick is given, the
    percentile of the true kick in the recovered distribution.
    """
    kicks = draw_kicks(posterior, n=n)
    all_kicks = kicks.ravel()

    low, median, high = np.percentile(all_kicks, [5, 50, 95])
    summary = {
        "n_samples": len(posterior),
        "kick_5": low,
        "kick_50": median,
        "kick_95": high,
        "P_ret": np.mean(kicks < v_esc),
    }
    for env, v in v_esc_env.items():
        summary[f"P_ret_{env}"] = np.mean(kicks < v)
    if true_kick is not None:
        summary["true_kick_percentile"] = np.mean(all_kicks < true_kick)
    return summary


def recover_kick_from_run(tag, base_dir, n=50):
    """
    recover_kick for a finished run, read from its saved files (the chain, the
    parent posterior and the log). Seeds torch with the run's seed, so the result
    is reproducible. Used to fill in the runs made before kick recovery existed.
    """
    import torch

    log = pd.read_csv(f"{base_dir}/results/logs/{tag}.csv").iloc[0]
    merger_tree.get_flow()   # load the flow before seeding: loading it uses up random numbers
    torch.manual_seed(int(log["seed"]))

    # True parents: the row before the candidate in the chain
    chain = pd.read_csv(f"{base_dir}/results/chains/chain_{tag}.csv")
    index = len(chain) - 1
    true_kick = chain.iloc[index - 1]["v_k"]

    with h5py.File(f"{base_dir}/results/posteriors/{tag}_idx{index}_result.hdf5", "r") as f:
        posterior = pd.DataFrame({k: f["posterior"][k][:] for k in
                                  ["mass_1_source", "mass_2_source", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2"]})

    summary = {"tag": tag, "env": log["env"], "pop": log["pop"], "network": log["network"], "seed": log["seed"]}
    summary.update(recover_kick(posterior, log["v_esc"], true_kick=true_kick, n=n))
    return summary
