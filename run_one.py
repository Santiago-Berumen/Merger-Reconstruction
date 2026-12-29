import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import matplotlib
matplotlib.use("Agg")
import sys, os, glob, time, argparse
import numpy as np
import pandas as pd
import torch
import lal
import bilby
import h5py
import GWFish.modules as gw
from pipeline import ancestral, kick_recovery, merger_tree
from pipeline.mass_function import TaperedPowerLaw
from gwModels.remnants import gwModelRemP


# Escape velocities (km/s) for different environments
envs = {"gc": 30, "nsc": 500, "agn": 2000}

# 1g IMF p(m) ~ m^-alpha * taper, and pairing q^beta1 * Mtot^beta2
# Paper sets from Mahapatra et al., arXiv:2209.05766 (Sec. III / Figs. 4-5)
pops = {
    "baseline":   dict(alpha=2.3, delta_m=0,  m_min=5, m_max=50, beta1=1.6, beta2=0),  # What I had been running prior
    "metal_poor": dict(alpha=2,   delta_m=14, m_min=5, m_max=42, beta1=4.9, beta2=8.8),  # Z = 0.00015
    "metal_rich": dict(alpha=15,  delta_m=12, m_min=5, m_max=15, beta1=1.6, beta2=1.1),  # Z = 0.0225
    "gwtc3":      dict(alpha=8,   delta_m=10, m_min=5, m_max=20, beta1=4,   beta2=3),    # Fig. 5 fit to GWTC-3
}

networks = {
    "ce_et":   ['CE2', 'ET'], #cosmic explorer 40km + ET
    "lvk":     ['LHO', 'LLO', 'VIR', 'KAG'], #current LVK setup
    "lvk_lin": ['LHO', 'LLO', 'VIR', 'KAG', 'LIN'], #LIGO india added
}

parser = argparse.ArgumentParser()
parser.add_argument("seed", type=int)
parser.add_argument("--env", default="nsc", choices=envs)
parser.add_argument("--pop", default="baseline", choices=pops)
parser.add_argument("--network", default="ce_et", choices=networks)
args = parser.parse_args()

seed = args.seed
pop = pops[args.pop]
tag = f"{args.env}_{args.pop}_{args.network}_seed{seed}"   # names every output of this run
base_dir = os.path.dirname(os.path.abspath(__file__))
print(f"===== {tag} =====", flush=True)

# Priors for the first-gen BHs in the initial population
priors = bilby.core.prior.PriorDict()
priors['mass_1'] = TaperedPowerLaw(alpha=pop["alpha"], minimum=pop["m_min"], maximum=pop["m_max"],
                                   delta_m=pop["delta_m"], name='mass_1')
priors['a_1'] = bilby.core.prior.Uniform(name='a_1', minimum=0, maximum=0.1)
priors['tilt_1'] = bilby.core.prior.analytical.Sine(name='tilt_1', minimum=0, maximum=np.pi)
priors['tilt_2'] = bilby.core.prior.analytical.Sine(name='tilt_2', minimum=0, maximum=np.pi)
priors['phi_12'] = bilby.core.prior.Uniform(name='phi_12', minimum=0, maximum=2 * np.pi, boundary='periodic')
priors['phi_jl'] = bilby.core.prior.Uniform(name='phi_jl', minimum=0, maximum=2 * np.pi, boundary='periodic')
priors['phase'] = bilby.core.prior.Uniform(name='phase', minimum=0, maximum=2 * np.pi, boundary='periodic')
priors['theta_jn'] = bilby.core.prior.analytical.Sine(name='theta_jn')


merger_tree.get_flow()
np.random.seed(seed)
bilby.core.utils.random.seed(seed)
torch.manual_seed(seed)

os.makedirs(f"{base_dir}/results/chains", exist_ok=True)
n_initial = 300  # number of BHs in initial population
v_esc = envs[args.env]

branch_df = pd.DataFrame(merger_tree.build_merger_chain(
    priors, n_initial, v_esc=v_esc, beta1=pop["beta1"], beta2=pop["beta2"], verbose=False))

# Add remnant role column
remnant_role = ['none']  # first row has no remnant progenitor
for j in range(1, len(branch_df)):
    prev_mf = branch_df.iloc[j - 1]['m_f']
    curr_m1 = branch_df.iloc[j]['mass_1']
    curr_m2 = branch_df.iloc[j]['mass_2']
    if np.isclose(prev_mf, curr_m1, rtol=1e-10):
        remnant_role.append('m1')
    elif np.isclose(prev_mf, curr_m2, rtol=1e-10):
        remnant_role.append('m2')
    else:
        remnant_role.append('unknown')
branch_df['remnant_role'] = remnant_role

# Reorder: move m_f to column 3 and remnant_role to column 4
cols = branch_df.columns.tolist()
cols.remove('m_f')
cols.remove('remnant_role')
cols.insert(2, 'm_f')
cols.insert(3, 'remnant_role')
branch_df = branch_df[cols]
branch_df["branch_id"] = 0

merger_csv_path = f"{base_dir}/results/chains/chain_{tag}.csv"
branch_df.to_csv(merger_csv_path, index=False)
print(f"Saved chain to {merger_csv_path}", flush=True)

if len(branch_df) < 2:
    print(f"{tag}: chain has {len(branch_df)} merger(s), nothing to reconstruct. Skipping.", flush=True)
    sys.exit(0)

# Fisher posteriors
def chirp_mass(mass_1, mass_2):
    return ((mass_1 * mass_2)**(3/5))/((mass_1 + mass_2)**(1/5))

def mass_ratio(mass_1, mass_2):
    return mass_2/mass_1

waveform_model = 'IMRPhenomXPHM'

def load_merger_from_csv(merger_csv, index, distance=4000):
    """Load one merger from the chain CSV and build a GWFish-ready DataFrame."""
    df_merger = pd.read_csv(merger_csv)

    ra       = np.random.uniform(0, 2*np.pi)
    dec      = np.arcsin(np.random.uniform(-1, 1))
    psi      = np.random.uniform(0, np.pi)
    theta_jn = np.arccos(np.random.uniform(-1, 1))
    phase    = np.random.uniform(0, 2*np.pi)

    row = df_merger.iloc[index]

    print(f"Loaded merger index {index}:")
    print(f"m1 = {row['mass_1']:.3f} Msun, a1 = {row['a_1']:.3f}, tilt1 = {row['tilt_1']:.3f}")
    print(f"m2 = {row['mass_2']:.3f} Msun, a2 = {row['a_2']:.3f}, tilt2 = {row['tilt_2']:.3f}")
    print(f"remnant_mass = {row['m_f']:.3f} Msun, spin = {row['a_f']:.3f}, vkick = {row['v_k']:.1f} km/s", flush=True)

    parameters = pd.DataFrame({
        "chirp_mass":          [chirp_mass(row['mass_1'], row['mass_2'])],
        "mass_ratio":          [mass_ratio(row['mass_1'], row['mass_2'])],
        "luminosity_distance": [distance],
        "theta_jn":            [theta_jn],
        "ra":                  [ra],
        "dec":                 [dec],
        "psi":                 [psi],
        "phase":               [phase],
        "geocent_time":        [1.412725e+09],
        "a_1":                 [row['a_1']],
        "a_2":                 [row['a_2']],
        "tilt_1":              [row['tilt_1']],
        "tilt_2":              [row['tilt_2']],
        "phi_12":              [np.pi],
        "phi_jl":              [np.pi],
    })

    true_values = {
        "m1":    row['mass_1'],
        "m2":    row['mass_2'],
        "a1":    row['a_1'],
        "a2":    row['a_2'],
        "m_rem": row['m_f'],
        "a_rem": row['a_f'],
        "vkick": row['v_k'],
    }

    return parameters, true_values, df_merger

merger_csv = merger_csv_path
df_merger = pd.read_csv(merger_csv)
index = len(df_merger) - 1   # last merger in the chain
distance = 4000              # Mpc

parameters, true_values, df_merger = load_merger_from_csv(merger_csv, index, distance=distance)

f_ref = 5.0   # reference frequency in Hz

detectors = networks[args.network]
network = gw.detection.Network(detector_ids=detectors, detection_SNR=(0., 8.))

fisher_parameters = ['chirp_mass', 'mass_ratio', 'luminosity_distance', 'theta_jn', 'dec', 'ra',
                     'psi', 'phase', 'geocent_time', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl']

# One folder per seed so parallel jobs never read each other's matrices
data_folder = f"{base_dir}/results/fisher/{tag}"
os.makedirs(data_folder, exist_ok=True)
gw.fishermatrix.analyze_and_save_to_txt(network=network,
                                        parameter_values=parameters,
                                        fisher_parameters=fisher_parameters,
                                        sub_network_ids_list=[list(range(len(detectors)))],  # all detectors together
                                        population_name='BBH',
                                        waveform_model=waveform_model,
                                        f_ref=f_ref,
                                        save_path=data_folder,
                                        save_matrices=True)

inv_fisher = np.load(glob.glob(f"{data_folder}/inv_fisher_matrices_*.npy")[0])
if len(inv_fisher) == 0:
    # GWFish drops signals below the network SNR threshold (8), so there is nothing to reconstruct
    print(f"{tag}: candidate below SNR 8 for {args.network}. Skipping.", flush=True)
    sys.exit(0)
network_snr = pd.read_csv(glob.glob(f"{data_folder}/Errors_*.txt")[0], sep=" ")["network_SNR"].iloc[0]
cov_matrix = inv_fisher[0, :, :]
mean_values = parameters[fisher_parameters].iloc[0]   # injected values

cov_matrix = 0.5 * (cov_matrix + cov_matrix.T)
cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-10

rng = np.random.default_rng(seed)   # seeded so each seed's samples are reproducible
fisher_samples = pd.DataFrame(rng.multivariate_normal(mean_values, cov_matrix, int(1e6)),
                              columns=fisher_parameters)
print("Fisher samples drawn", flush=True)

# Candidate posteriors
def chirp_mass_and_q_to_m1(chirp_mass, mass_ratio):
    return chirp_mass * (1 + mass_ratio)**(1/5) / mass_ratio**(3/5)

def chirp_mass_and_q_to_m2(chirp_mass, mass_ratio):
    return chirp_mass_and_q_to_m1(chirp_mass, mass_ratio) * mass_ratio

fisher_posteriors = bilby.gw.conversion.generate_mass_parameters(fisher_samples.copy())

# The Gaussian (Fisher) posterior extends past physical bounds. Samples with q <= 0 give NaN masses and
# crash the GMM fit, and q > 1 or spins outside [0, 1] are not real binaries, so drop them
physical = ((fisher_posteriors["mass_ratio"] > 0) & (fisher_posteriors["mass_ratio"] <= 1)
            & (fisher_posteriors["chirp_mass"] > 0)
            & fisher_posteriors["a_1"].between(0, 1) & fisher_posteriors["a_2"].between(0, 1))
n_unphysical = int((~physical).sum())
fisher_posteriors = fisher_posteriors[physical].reset_index(drop=True)
print(f"Dropped {n_unphysical} unphysical Fisher samples ({n_unphysical / len(physical):.2%})", flush=True)

# Which mass to reconstruct depends on the remnant_role of this merger
role = df_merger.iloc[index]['remnant_role']

posteriors_candidate = pd.DataFrame()
if role == 'm1':
    posteriors_candidate["mass_source"] = chirp_mass_and_q_to_m1(
        fisher_posteriors["chirp_mass"], fisher_posteriors["mass_ratio"])
    posteriors_candidate["spin"] = fisher_posteriors["a_1"]
elif role == 'm2':
    posteriors_candidate["mass_source"] = chirp_mass_and_q_to_m2(
        fisher_posteriors["chirp_mass"], fisher_posteriors["mass_ratio"])
    posteriors_candidate["spin"] = fisher_posteriors["a_2"]
else:  # 'none' or 'unknown'
    print(f"Warning: remnant_role is '{role}' for index {index}. Defaulting to m2.", flush=True)
    posteriors_candidate["mass_source"] = chirp_mass_and_q_to_m2(
        fisher_posteriors["chirp_mass"], fisher_posteriors["mass_ratio"])
    posteriors_candidate["spin"] = fisher_posteriors["a_2"]

# Genealogy reconstruction
parameter_names = ['mass_1_source', 'mass_2_source', 'a_1', 'a_2', 'cos_tilt_1', 'cos_tilt_2', 'phi_12']

def chi_eff(mass_1_source, mass_2_source, a_1, a_2, cos_tilt_1, cos_tilt_2, phi_12):
    q = mass_2_source / mass_1_source
    return (a_1 * cos_tilt_1 + q * a_2 * cos_tilt_2) / (1. + q)

def chi_p(mass_1_source, mass_2_source, a_1, a_2, cos_tilt_1, cos_tilt_2, phi_12):
    q = mass_2_source / mass_1_source
    sintilt1 = np.sqrt(1 - cos_tilt_1**2)
    sintilt2 = np.sqrt(1 - cos_tilt_2**2)
    return np.maximum(a_1 * sintilt1, (q * (4. * q + 3.) / (4. + 3. * q)) * a_2 * sintilt2)

def convert_m1_m2_to_q(parameters):
    converted_parameters = parameters.copy()
    converted_parameters['mass_ratio'] = parameters['mass_2_source']/parameters['mass_1_source']
    return converted_parameters

# Remnant mass and spin from gwModelRemP, same model the chains use (merger_tree.get_remnant_properties).
# gwModels uses q = m1/m2 >= 1; the parent priors keep m1 > m2. phi1, phi2 are unused, so pass 0.
def remnant_mass(mass_1_source, mass_2_source, a_1, a_2, cos_tilt_1, cos_tilt_2, phi_12):
    q = mass_1_source / mass_2_source
    Mf_frac, _, _, _ = gwModelRemP(q, a_1, a_2, np.arccos(cos_tilt_1), np.arccos(cos_tilt_2), 0.0, 0.0)
    return Mf_frac * (mass_1_source + mass_2_source)

def remnant_spin(mass_1_source, mass_2_source, a_1, a_2, cos_tilt_1, cos_tilt_2, phi_12):
    q = mass_1_source / mass_2_source
    _, af, _, _ = gwModelRemP(q, a_1, a_2, np.arccos(cos_tilt_1), np.arccos(cos_tilt_2), 0.0, 0.0)
    return af

# Priors on the parent binary (this replaces the 1g priors; the chain is already done)
priors = bilby.core.prior.PriorDict(conversion_function=convert_m1_m2_to_q)
# A parent can't be heavier than the candidate, so cap at the candidate's largest posterior mass
# (floor of 100 keeps the old prior for small candidates; high v_esc / heavy IMFs go well above it)
m_parent_max = max(100, float(np.ceil(posteriors_candidate["mass_source"].max())))
priors["mass_1_source"] = bilby.core.prior.Uniform(minimum=5, maximum=m_parent_max)
priors["mass_2_source"] = bilby.core.prior.Uniform(minimum=5, maximum=m_parent_max)
priors["mass_ratio"] = bilby.core.prior.Constraint(minimum=1/6, maximum=1)   # up to exactly equal masses (gwModelRemP allows q = 1)
priors["a_1"] = bilby.core.prior.Uniform(minimum=0.0, maximum=0.99, latex_label=r'$\chi_{\mathrm{1, p}}$')
priors["a_2"] = bilby.core.prior.Uniform(minimum=0.0, maximum=0.99, name="a_2", latex_label=r'$\chi_{\mathrm{2, p}}$')
priors["cos_tilt_1"] = bilby.core.prior.Uniform(minimum=-1, maximum=1, latex_label=r'$\mathrm{cos \theta_{\mathrm{1, p}}}$')
priors["cos_tilt_2"] = bilby.core.prior.Uniform(minimum=-1, maximum=1, latex_label=r'$\mathrm{cos \theta_{\mathrm{2, p}}}$')
priors["phi_12"] = bilby.core.prior.Uniform(minimum=0, maximum=2*np.pi, boundary='periodic', latex_label=r'$\phi_{\mathrm{12, p}}$')

posteriors_candidate_sub = posteriors_candidate.sample(n=5000, random_state=42).reset_index(drop=True)

label = f"{tag}_idx{index}"

genealogy = ancestral.Genealogy_Reconstruction(
    posteriors_candidate=posteriors_candidate_sub,
    parameter_names=parameter_names,
    label=label,
    outdir=f'{base_dir}/results/posteriors',
    Mfin_NRfit=remnant_mass,
    Chifin_NRfit=remnant_spin,
    Chieff=chi_eff,
    chip=chi_p,
    priors=priors,
    method='gmm',
    method_kwargs={
        'n_components': 5,
        'covariance_type': 'full',
        'max_iter': 1000,
        'tol': 0.001,
        'random_state': 42
    },
    interp_method='interp2d',
    sampler_kwargs=dict(
        nlive=500, naccept=20, sample='acceptance-walk', save='hdf5', dlogz=1.0,
    ),
)

genealogy.run_analysis()
print("Genealogy sampling finished", flush=True)

# Log results
branch_id = 1
true_parent_values = {
    "m1":    df_merger.iloc[index - 1]['mass_1'],
    "m2":    df_merger.iloc[index - 1]['mass_2'],
    "a1":    df_merger.iloc[index - 1]['a_1'],
    "a2":    df_merger.iloc[index - 1]['a_2'],
    "m_rem": df_merger.iloc[index - 1]['m_f'],
    "a_rem": df_merger.iloc[index - 1]['a_f'],
    "vkick": df_merger.iloc[index - 1]['v_k'],
}

with h5py.File(f"{base_dir}/results/posteriors/{label}_result.hdf5", "r") as f:
    m1         = f["posterior"]["mass_1_source"][:]
    m2         = f["posterior"]["mass_2_source"][:]
    a1         = f["posterior"]["a_1"][:]
    a2         = f["posterior"]["a_2"][:]
    cos_tilt_1 = f["posterior"]["cos_tilt_1"][:]
    cos_tilt_2 = f["posterior"]["cos_tilt_2"][:]
    chieff     = f["posterior"]["chi_eff"][:]
    mfin       = f["posterior"]["final_mass_source"][:]
    chifin     = f["posterior"]["final_spin"][:]
    logl       = f["posterior"]["log_likelihood"][:]
M_tot = m1 + m2
q = m2 / m1  # make sure that when you start writing you bring up which q definition has been used


kick_columns = pd.DataFrame({
    "mass_1_source": m1,
    "mass_2_source": m2,
    "a_1": a1,
    "a_2": a2,
    "cos_tilt_1": cos_tilt_1,
    "cos_tilt_2": cos_tilt_2
})

kick = kick_recovery.recover_kick(
    kick_columns, v_esc, true_kick=true_parent_values["vkick"], n=50
    )

# Find the maximum likelihood index
maxL_idx = np.argmax(logl)

print(f"maxL: m1 = {m1[maxL_idx]:.1f}, m2 = {m2[maxL_idx]:.1f}, "
      f"a1 = {a1[maxL_idx]:.2f}, a2 = {a2[maxL_idx]:.2f}, "
      f"chieff = {chieff[maxL_idx]:.2f},  "
      f"mfin = {mfin[maxL_idx]:.1f}, chifin = {chifin[maxL_idx]:.2f}", flush=True)

result = bilby.core.result.read_in_result(f"{base_dir}/results/posteriors/{label}_result.hdf5")

new_entry = {
    "tag":             tag,
    "env":             args.env,
    "v_esc":           v_esc,
    "pop":             args.pop,
    "alpha":           pop["alpha"],
    "delta_m":         pop["delta_m"],
    "m_min":           pop["m_min"],
    "m_max":           pop["m_max"],
    "beta1":           pop["beta1"],
    "beta2":           pop["beta2"],
    "network":         args.network,
    "network_snr":     network_snr,
    "frac_unphysical": n_unphysical / 1e6,   # fraction of Fisher samples dropped as unphysical
    "seed":            seed,
    "branch_id":       branch_id,
    "merger_index":    index,
    "true_m1":         true_parent_values["m1"],
    "true_m2":         true_parent_values["m2"],
    "true_a1":         true_parent_values["a1"],
    "true_a2":         true_parent_values["a2"],
    "true_m_rem":      true_parent_values["m_rem"],
    "true_a_rem":      true_parent_values["a_rem"],
    "true_vkick":      true_parent_values["vkick"],
    "rec_m1":          m1[maxL_idx],
    "rec_m2":          m2[maxL_idx],
    "rec_M_tot":       M_tot[maxL_idx],
    "rec_q":           q[maxL_idx],
    "rec_a1":          a1[maxL_idx],
    "rec_a2":          a2[maxL_idx],
    "rec_mfin":        mfin[maxL_idx],
    "rec_chifin":      chifin[maxL_idx],
    # posterior medians, alongside the max-L values above (max-L is an arbitrary point on the degeneracy)
    "med_m1":          float(np.median(m1)),
    "med_m2":          float(np.median(m2)),
    "med_M_tot":       float(np.median(M_tot)),
    "med_q":           float(np.median(q)),
    "med_a1":          float(np.median(a1)),
    "med_a2":          float(np.median(a2)),
    "med_mfin":        float(np.median(mfin)),
    "med_chifin":      float(np.median(chifin)),
    "med_chi_eff":     float(np.median(chieff)),
    "ci_m1_low":       float(np.percentile(m1, 5)),
    "ci_m1_high":      float(np.percentile(m1, 95)),
    "ci_m2_low":       float(np.percentile(m2, 5)),
    "ci_m2_high":      float(np.percentile(m2, 95)),
    "ci_M_tot_low":    float(np.percentile(M_tot, 5)),
    "ci_M_tot_high":   float(np.percentile(M_tot, 95)), 
    "ci_q_low":        float(np.percentile(q, 5)),
    "ci_q_high":       float(np.percentile(q, 95)),       
    "ci_a1_low":       float(np.percentile(a1, 5)),
    "ci_a1_high":      float(np.percentile(a1, 95)),
    "ci_a2_low":       float(np.percentile(a2, 5)),
    "ci_a2_high":      float(np.percentile(a2, 95)),
    "chi_eff":         float(chieff[maxL_idx]),
    "ci_chi_eff_low":  float(np.percentile(chieff, 5)),
    "ci_chi_eff_high": float(np.percentile(chieff, 95)),
    "log_evidence":    result.log_evidence,
}

#include the separate recovered kick we get from kick_recovery
new_entry.update(kick) 

# One log file per seed; combine them all after the runs finish
log_dir = f"{base_dir}/results/logs"
os.makedirs(log_dir, exist_ok=True)
pd.DataFrame([new_entry]).to_csv(f"{log_dir}/{tag}.csv", index=False)
print(f"Logged to {log_dir}/{tag}.csv", flush=True)

# Clean up this run's files only
for f in glob.glob(f"{base_dir}/results/posteriors/{label}*"):
    if os.path.isfile(f) and not f.endswith("_result.hdf5"):
        os.remove(f)

print(f"===== {tag} done =====", flush=True)
