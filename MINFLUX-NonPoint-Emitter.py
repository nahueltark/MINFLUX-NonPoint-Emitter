# -*- coding: utf-8 -*-
"""
MINFLUX Simulation for Method Limitations Evaluation

Purpose: Compare position estimation performance using:
1. Test PSF (idealized model)
2. Real PSF (weighted model with specific radius)

The simulation evaluates how PSF model mismatch affects localization accuracy
in MINFLUX microscopy by comparing estimations using different PSF models.

Author: Nahuel
"""

import pickle
import numpy as np
import tools_simulations as tools
from tqdm import tqdm

# =====================
# GENERAL PARAMETERS
# =====================
SBR = 20                    # Signal-to-Background Ratio
L = 100                     # Lateral size of illumination pattern (nm)
Ntotal = 500                # Total number of photons per sample
samples = 150               # Number of Monte Carlo samples per position
K = 4                       # Number of illumination patterns
size_nm = 500               # Total simulation space size (nm)
step_nm = 1                 # Spatial resolution (nm/pixel)
size = int(size_nm / step_nm)  # Size in pixels
z_plane = size // 2         # Fixed z-plane (center)
psf_real_radius = 30        # Real emission PSF radius (nm)

# =====================
# PSF LOADING
# =====================
# PSF where photons are emitted from (real model)
filename_psf_real_emission = f'PSFs_weighted_R{psf_real_radius}nm_L{L}nm.npy'
# PSF used to analyze collected photons (test/idealized model)
filename_psf_test = f'PSFs_pount_L{L}nm.npy'

PSFs_weighted_real = np.load(filename_psf_real_emission)  # Real emission PSF
PSFs_test = np.load(filename_psf_test)                    # Test PSF for analysis

# =====================
# PROBABILITY PRECALCULATION
# =====================
# For test PSF (analysis model)
# Note: sbr_test varies across the field due to PSF intensity distribution
sbr_test = SBR * np.sum(PSFs_test, axis=0) / np.sum(PSFs_test, axis=0)[size // 2, size // 2]
prob_test = (sbr_test / (sbr_test + 1)) * PSFs_test / np.sum(PSFs_test, axis=0) + (1 / (sbr_test + 1)) * (1 / K)
logP_test = np.log(prob_test)  # Log-probability for estimation

# For real PSF (emission model)
sbr_real = SBR * np.sum(PSFs_weighted_real, axis=0) / np.sum(PSFs_weighted_real, axis=0)[size // 2, size // 2]
prob_real = (sbr_real / (sbr_real + 1)) * PSFs_weighted_real / np.sum(PSFs_weighted_real, axis=0) + (1 / (sbr_real + 1)) * (1 / K)
logP_real = np.log(prob_real)  # Log-probability for estimation

# =====================
# XY SCAN
# =====================
range_nm = np.arange(-50, 51, 10)  # Scan from -50 to +50 nm in 10 nm steps
results_comparison = {}           # Dictionary to store results

for x_nm in tqdm(range_nm, desc="X scan"):
    for y_nm in range_nm:
        # --------------------------
        # Position configuration
        # --------------------------
        rCM_nm = np.array([x_nm, y_nm, 0])  # Real position of point emitter or center of mass
        x, y, _ = tools.spaceToIndex(rCM_nm, size_nm, step_nm)[0]   # Coordinates in pixels
        
        # --------------------------
        # Photon simulation
        # --------------------------
        sbr_val = sbr_real[x, y]            # SBR at current position
        λ = np.array([PSFs_weighted_real[k, x, y] for k in range(K)])  # Emission rates
        p = λ / np.sum(λ)                   # Emission probabilities per pattern

        # Signal/background photon distribution
        Ns = int(Ntotal * sbr_val / (sbr_val + 1))  # fluorescence photon
        Nb = int(Ntotal / (sbr_val + 1))            # Background photons

        est_positions_test = []  # Estimations using test PSF
        est_positions_real = []  # Estimations using real PSF

        # --------------------------
        # Monte Carlo simulation
        # --------------------------
        for m in range(samples):
            # Signal photon generation
            photons = np.random.multinomial(Ns, p)
            
            # Add background photons (uniform distribution)
            n_array = photons + np.random.multinomial(Nb, np.ones(K) / K)

            # --------------------------
            # Position estimation
            # --------------------------
            # Using test PSF (idealized model)
            r_test, _ = tools.pos_MINFLUX(n_array, logP_test, K=K, size=size, prior=None, L=L)
            r_test = np.append(r_test, z_plane)  # Add z coordinate
            r_test_nm = tools.indexToSpace(r_test, size_nm, step_nm)  # Convert to nm
            est_positions_test.append(r_test_nm)

            # Using real PSF (weighted model)
            r_real, _ = tools.pos_MINFLUX(n_array, logP_real, K=K, size=size, prior=None, L=L)
            r_real = np.append(r_real, z_plane)  # Add z coordinate
            r_real_nm = tools.indexToSpace(r_real, size_nm, step_nm)  # Convert to nm
            est_positions_real.append(r_real_nm)

        # --------------------------
        # Results analysis
        # --------------------------
        r_true = np.array([x_nm, y_nm, 0])  # True position

        test_array = np.array(est_positions_test)
        real_array = np.array(est_positions_real)

        # Performance metrics
        mean_test = np.mean(test_array, axis=0)
        mean_real = np.mean(real_array, axis=0)

        std_test = np.std(test_array, axis=0)
        std_real = np.std(real_array, axis=0)

        err_test = np.linalg.norm(mean_test - r_true)  # Systematic error
        err_real = np.linalg.norm(mean_real - r_true)

        # Results storage
        results_comparison[(x_nm, y_nm)] = {
            'positions_test': test_array,
            'positions_real': real_array,
            'std_dev_test': std_test,
            'std_dev_real': std_real,
            'mean_error_test': err_test,
            'mean_error_real': err_real
        }

# =====================
# RESULTS SAVING
# =====================
with open('results_comparison_point.pkl', 'wb') as f:
    pickle.dump(results_comparison, f)