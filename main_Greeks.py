#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 18:27:42 2026

@author: timothee
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.stats import norm
import sys
import os
try:
    dossier_projet = os.path.dirname(os.path.abspath(__file__))
except NameError:
    dossier_projet = os.getcwd()
if dossier_projet not in sys.path:
    sys.path.append(dossier_projet)
#sys.path.append("/Users/timothee/Documents/Université Lille/M2/Méthodes de Monte-Carlo/Projet")
import functions_Greeks as f

# ==========================================
# 1. CONFIGURATION GÉNÉRALE
# ==========================================
S_t = 1.0       
r = 0.02        
T = 4.0         
t = 0
sigma = 0.3     
K = 0.8         
M = 1000000     
epsilon = 0.0079 

# Génération des nombres aléatoires 
Z = f.generate_vdc(M)


# ==========================================
# 2. TABLEAU COMPARATIF DES RÉSULTATS
# ==========================================
print("\n--- CALCUL DES GRECQUES (SCALAIRE) ---")
Greeks_BS = f.compute_ClosedFormula_Diff(K, S_t, sigma, r, T, t)
results_DF = f.finite_diff_method(S_t, epsilon, K, r, sigma, T, t, Z)
results_PW = f.compute_Pathwise_diff(K, S_t, sigma, r, Z, T, t)
results_LL = f.compute_LogLik_diff(K, S_t, sigma, r, Z, T, t)

methods = {
    'Diff. Finies': results_DF,
    'Pathwise': results_PW,
    'Log-Likelihood': results_LL
}

data_list = []
for greek in ['Delta', 'Gamma', 'Vega']:
    y_true = Greeks_BS[greek]
    for name, res_dict in methods.items():
        y_pred = res_dict[greek]
        data_list.append({
            'Grecque': greek,
            'Méthode': name,
            'Théorique (BS)': y_true,
            'Estimation (MC)': y_pred,
            'Erreur Abs': np.abs(y_true - y_pred)
        })

df_results = pd.DataFrame(data_list)
pd.options.display.float_format = '{:,.6f}'.format
print("\n=== COMPARAISON DES MÉTHODES ===")
print(df_results.to_string(index=False))


# ==========================================
# 2b. ANALYSE DU BIAIS ET INTERVALLES DE CONFIANCE
# ==========================================
print("\n--- ANALYSE DU BIAIS ET IC 95% ---")


res_pw_se = f.compute_Pathwise_diff_with_SE(K, S_t, sigma, r, Z, T, t)
res_ll_se = f.compute_LogLik_diff_with_SE(K, S_t, sigma, r, Z, T, t)
res_df_se = f.finite_diff_method_with_SE(S_t, epsilon, sigma, T, t, Z, K, r)

results_with_se = {
    'Delta': {'Pathwise': res_pw_se['Delta'], 'Log-Likelihood': res_ll_se['Delta'], 'Diff. Finies': res_df_se['Delta']},
    'Gamma': {'Pathwise': res_pw_se['Gamma'], 'Log-Likelihood': res_ll_se['Gamma'], 'Diff. Finies': res_df_se['Gamma']},
    'Vega':  {'Pathwise': res_pw_se['Vega'],  'Log-Likelihood': res_ll_se['Vega'],  'Diff. Finies': res_df_se['Vega']}
}

data_bias = []
for greek in ['Delta', 'Gamma', 'Vega']:
    y_true = Greeks_BS[greek]
    for name, (y_pred, se) in results_with_se[greek].items():
        ic_inf, ic_sup = y_pred - 1.96 * se, y_pred + 1.96 * se
        is_unbiased = ic_inf <= y_true <= ic_sup
        bias = y_pred - y_true
        variance_est = se**2*M
        data_bias.append({
            'Grecque': greek, 
            'Méthode': name, 
            'Estimation': y_pred,
            'Variance': variance_est,            
            'Biais Relatif': f"{(bias/y_true):.4%}",
            'IC 95% Inf': ic_inf, 
            'IC 95% Sup': ic_sup,
            'BS dans IC ?': "OUI" if is_unbiased else "NON (Biaisé)"
        })

df_bias = pd.DataFrame(data_bias)
print(df_bias.to_string(index=False))

# ==========================================
# 3. ANALYSE DE CONVERGENCE (RMSE)
# ==========================================
print("\n--- ANALYSE DE CONVERGENCE ---")
M_values = np.logspace(2, 5, num=10, dtype=int)
n_trials = 30 
delta_bs = Greeks_BS['Delta']

rmse_results = {'DF': [], 'PW': [], 'LL': []}

for M_i in M_values:
    errors_df, errors_pw, errors_ll = [], [], []
    for _ in range(n_trials):
        Z_conv = np.random.normal(0, 1, M_i)
        
        # DF
        res_df = f.finite_diff_method(S_t, epsilon, K, r, sigma, T, t, Z_conv)
        errors_df.append((res_df['Delta'] - delta_bs)**2)
        
        # PW
        res_pw = f.compute_Pathwise_diff(K, S_t, sigma, r, Z_conv, T, t)
        errors_pw.append((res_pw['Delta'] - delta_bs)**2)
        
        # LL
        res_ll = f.compute_LogLik_diff(K, S_t, sigma, r, Z_conv, T, t)
        errors_ll.append((res_ll['Delta'] - delta_bs)**2)
    
    rmse_results['DF'].append(np.sqrt(np.mean(errors_df)))
    rmse_results['PW'].append(np.sqrt(np.mean(errors_pw)))
    rmse_results['LL'].append(np.sqrt(np.mean(errors_ll)))

plt.figure(figsize=(10, 6))
plt.loglog(M_values, rmse_results['DF'], 'o-', label='Diff. Finies', color='red')
plt.loglog(M_values, rmse_results['PW'], 's-', label='Pathwise', color='green')
plt.loglog(M_values, rmse_results['LL'], 'd-', label='Log-Likelihood', color='blue')
plt.loglog(M_values, 1/np.sqrt(M_values) * rmse_results['PW'][0]*np.sqrt(M_values[0]), '--', label='1/sqrt(M)', color='gray')
plt.title('Convergence du RMSE du Delta')
plt.xlabel('Simulations (M)')
plt.ylabel('RMSE')
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.show()

# ==========================================
# 3b. CALCUL DES PENTES DE CONVERGENCE
# ==========================================
print("\n--- PENTES DE CONVERGENCE (Log-Log) ---")
print("Théorique attendue : -0.5")

for method in ['DF', 'PW', 'LL']:
    slope, intercept = np.polyfit(np.log(M_values), np.log(rmse_results[method]), 1)
    print(f"Pente {method:<15} : {slope:.4f}")

# ==========================================
# 4. OPTIMISATION DE EPSILON (Biais-Variance)
# ==========================================
print("\n--- OPTIMISATION DU PAS EPSILON (DF) ---")
M_opt = 10000 
n_trials_opt = 50
eps_values = np.logspace(-4, -1, num=20) 
mse_eps = []

base_vdc = np.array([f.van_der_corput(i) for i in range(1, M_opt + 1)])

for eps in eps_values:
    mse_acc = 0
    for _ in range(n_trials_opt):
        shift = np.random.rand()
        Z_qmc = norm.ppf((base_vdc + shift) % 1.0)
        
        res = f.finite_diff_method(S_t, eps, K, r, sigma, T, t, Z_qmc)
        mse_acc += (res['Delta'] - delta_bs)**2
    mse_eps.append(mse_acc / n_trials_opt)

idx_min = np.argmin(mse_eps)
opt_eps = eps_values[idx_min]

plt.figure(figsize=(10, 6))
plt.loglog(eps_values, mse_eps, 'o-', color='purple', label='MSE Total (Biais² + Variance)')
plt.scatter(opt_eps, mse_eps[idx_min], color='red', s=150, zorder=5, label=f'Optimal: {opt_eps:.2e}')
plt.title(r'Optimisation de $\epsilon$ (Différences Finies)')
plt.xlabel(r'$\epsilon$')
plt.ylabel('MSE')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# ==========================================
# 4b. DÉCOMPOSITION BIAIS-VARIANCE 
# ==========================================
print("\n--- DÉCOMPOSITION BIAIS-VARIANCE (Delta DF) ---")

M_vals_decomp = np.logspace(2, 4, num=8, dtype=int)
n_trials_decomp = 100 
bias_sq_qmc, var_qmc = [], []

delta_true = Greeks_BS['Delta']

for M_val in M_vals_decomp:
    trials_delta = []
    base_points = np.array([f.van_der_corput(i) for i in range(1, M_val + 1)])
    
    for _ in range(n_trials_decomp):
        # Random Shift
        shift = np.random.rand()
        shifted_points = (base_points + shift) % 1.0
        Z_shifted = norm.ppf(shifted_points)
        
        res = f.finite_diff_method(S_t, epsilon, K, r, sigma, T, t, Z_shifted)
        trials_delta.append(res['Delta'])
    
    bias_sq_qmc.append((np.mean(trials_delta) - delta_true)**2)
    var_qmc.append(np.var(trials_delta))

# Graphique
plt.figure(figsize=(10, 6))
mse_total = np.array(bias_sq_qmc) + np.array(var_qmc)

plt.loglog(M_vals_decomp, mse_total, 'k-', label='Erreur Totale (MSE)', linewidth=2)
plt.loglog(M_vals_decomp, var_qmc, 'r--', label='Variance (QMC Shifting)')
plt.loglog(M_vals_decomp, bias_sq_qmc, 'b:', label='Biais² (Déterministe)')

plt.title('Décomposition Biais-Variance : Delta par Différences Finies')
plt.xlabel('Nombre de simulations (M)')
plt.ylabel('Erreur (Log Scale)')
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.legend()
plt.show()
# ==========================================
# 5. PROFILS GRECQUES VS SPOT
# ==========================================
print("\n--- PROFILS DES GRECQUES VS SPOT ---")
S_values = np.linspace(0.4, 1.4, 40)
results_plot = {'Delta': {}, 'Gamma': {}, 'Vega': {}}
for k in results_plot:
    for m in ['FD', 'PW', 'LL', 'CF']: results_plot[k][m] = []

for S_i in S_values:
    res_fd = f.finite_diff_method(S_i, epsilon, K, r, sigma, T, t, Z)
    res_pw = f.compute_Pathwise_diff(K, S_i, sigma, r, Z, T, t)
    res_ll = f.compute_LogLik_diff(K, S_i, sigma, r, Z, T, t)
    res_cf = f.compute_ClosedFormula_Diff(K, S_i, sigma, r, T, t)
    
    for dct, code in zip([res_fd, res_pw, res_ll, res_cf], ['FD', 'PW', 'LL', 'CF']):
        for g in ['Delta', 'Gamma', 'Vega']:
            results_plot[g][code].append(dct[g])

fig, axes = plt.subplots(3, 1, figsize=(10, 12))
styles = [('CF', 'k-', 'Exact'), ('FD', 'r--', 'DiffFin'), ('PW', 'b-.', 'Pathwise'), ('LL', 'g:', 'LogLik')]

for ax, g in zip(axes, ['Delta', 'Gamma', 'Vega']):
    for code, style, label in styles:
        y_data = results_plot[g][code]
        if g == 'Gamma' and code == 'PW': y_data = np.clip(y_data, -2, 6) 
        ax.plot(S_values, y_data, style, label=label)
    ax.set_title(f"{g} vs Spot")
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# 6. IMPORTANCE SAMPLING
# ==========================================
print("\n--- IMPORTANCE SAMPLING ---")
K_is = 0.4 
theta = f.compute_theta(K_is, S_t, r, sigma, T, t)
Z_star = Z + theta
L_theta = np.exp(-theta*Z - 0.5*theta**2)

Put_sans_IS, var_sansIS = f.put_price_mc(S_t, K_is, r, sigma, T, t, Z)
Put_avec_IS, var_IS = f.put_price_IS(S_t, K_is, r, sigma, T, t, Z_star, L_theta)
results_LL_star = f.compute_LogLik_diff(K, S_t, sigma, r, Z_star, T, t, L_theta)
results_PW_star = f.compute_Pathwise_diff(K, S_t, sigma, r, Z_star, T, t, L_theta)
results_DF_star = f.finite_diff_IS(S_t, epsilon, K, r, sigma, T, t, Z_star, L_theta)


print(f"Theta optimal : {theta:.4f}")
print(f"Prix (Sans IS) : {Put_sans_IS:.6e} (Var: {var_sansIS:.6e})")
print(f"Prix (Avec IS) : {Put_avec_IS:.6e} (Var: {var_IS:.6e})")
if var_IS > 0:
    print(f"Gain Variance : x {var_sansIS/var_IS:.2f}")






# ==========================================
# 7. SURFACES 3D (DELTA & GAMMA)
# ==========================================
print("\n--- GÉNÉRATION DES SURFACES 3D ---")


S_vals = np.linspace(0.4, 1.4, 60)
T_vals = np.linspace(0.1, 4.0, 60)
S_grid, T_grid = np.meshgrid(S_vals, T_vals)

Delta_surf = np.zeros_like(S_grid)
Gamma_surf = np.zeros_like(S_grid)


rows, cols = S_grid.shape
for i in range(rows):
    for j in range(cols):
        res = f.compute_ClosedFormula_Diff(K, S_grid[i,j], sigma, r, T_grid[i,j], 0)
        Delta_surf[i,j] = res['Delta']
        Gamma_surf[i,j] = res['Gamma']


fig = plt.figure(figsize=(16, 7))
# Surface Delta
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
surf1 = ax1.plot_surface(S_grid, T_grid, Delta_surf, cmap=cm.coolwarm, 
                         linewidth=0, antialiased=False, alpha=0.9)
ax1.set_title('Surface du Delta (Put)', fontsize=14, pad=20)
ax1.set_xlabel('Spot ($S_t$)')
ax1.set_ylabel('Maturité ($T$)')
ax1.set_zlabel('Delta')
ax1.view_init(elev=30, azim=-120)

# Surface Gamma
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
surf2 = ax2.plot_surface(S_grid, T_grid, Gamma_surf, cmap=cm.viridis, 
                         linewidth=0, antialiased=False, alpha=0.9)
ax2.set_title('Surface du Gamma (Put)', fontsize=14, pad=20)
ax2.set_xlabel('Spot ($S_t$)')
ax2.set_ylabel('Maturité ($T$)')
ax2.set_zlabel('Gamma')
ax2.view_init(elev=30, azim=-120)

plt.tight_layout()
plt.show()


print("\nFin de l'exécution.")






######################
#Cout computationnel
######################
import time

# ==========================================
# COMPARAISON DES TEMPS DE CALCUL 
# ==========================================
print("\n--- COMPARAISON DES TEMPS DE CALCUL (1000 rép.) ---")
M_time = 10000 
n_loops = 50 
Z_time = f.generate_vdc(M_time)

times = {'Diff. Finies': 0.0, 'Pathwise': 0.0, 'Log-Likelihood': 0.0}

# 1. Différences Finies
start = time.time()
for _ in range(n_loops):
    f.finite_diff_method(S_t, epsilon, K, r, sigma, T, t, Z_time)
times['Diff. Finies'] = time.time() - start

# 2. Pathwise
start = time.time()
for _ in range(n_loops):
    f.compute_Pathwise_diff(K, S_t, sigma, r, Z_time, T, t)
times['Pathwise'] = time.time() - start

# 3. Log-Likelihood
start = time.time()
for _ in range(n_loops):
    f.compute_LogLik_diff(K, S_t, sigma, r, Z_time, T, t)
times['Log-Likelihood'] = time.time() - start


print(f"{'Méthode':<20} | {'Temps Total (s)':<15} | {'Ratio vs FD':<15}")
print("-" * 55)
ref_time = times['Diff. Finies']
for method, t_val in times.items():
    print(f"{method:<20} | {t_val:.4f}          | {t_val/ref_time:.2f}")