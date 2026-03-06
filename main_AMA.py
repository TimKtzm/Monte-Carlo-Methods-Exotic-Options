#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb  1 10:02:46 2026

@author: timothee
"""

import time
import numpy as np
import scipy.stats
import matplotlib.pyplot as plt
import sys
import os
try:
    dossier_projet = os.path.dirname(os.path.abspath(__file__))
except NameError:
    dossier_projet = os.getcwd()
if dossier_projet not in sys.path:
    sys.path.append(dossier_projet)
#sys.path.append("/Users/timothee/Documents/Université Lille/M2/Méthodes de Monte-Carlo/Projet")
import functions_AMA as f

# =============================================================================
# 1. DÉFINITION DES PARAMÈTRES
# =============================================================================

T = 2
t = 0
tau = T - t
r = 0.02
M = 10000          
K = 3              
n = int(tau * 100) 
dt = tau / n

# Paramètres du Panier
S_t = np.array([1.0, 1.5, 1.3])      
sigmas = np.array([0.15, 0.2, 0.25]) 
L = np.array([[1.00, 0.00, 0.00],
              [0.25, 0.97, 0.00],
              [0.25, 0.19, 0.95]])

print(f"--- Paramètres ---")
print(f"M = {M}, n = {n}, T = {T}")
print(f"Actifs : {S_t}")
print("-" * 50)

# =============================================================================
# 2. SIMULATION UNIVERSELLE (Common Random Numbers)
# =============================================================================
print("Lancement de la simulation Universelle...")
start_time = time.time()

# Y_target  : Payoffs Asiatiques Arithmétiques (Cible)
# X_vanilla : Payoffs Puts Vanille (Contrôle Vanille)
# X_geo     : Payoffs Asiatiques Géométriques (Contrôle KV)
Y_target, X_vanilla, X_geo = f.compute_Universal_Simulation(M, n, tau, L, S_t, K, r, sigmas, dt)

end_time = time.time()
print(f"Simulation terminée en {end_time - start_time:.4f} secondes.\n")

# Facteur d'actualisation
discount = np.exp(-r * tau)
Y_act = Y_target * discount

# =============================================================================
# 3. CALCULS DES PRIX ET VARIANCES
# =============================================================================

# --- A. Méthode Standard  ---
price_std = np.mean(Y_act)
var_std = np.var(Y_act)
std_error_std = np.sqrt(var_std / M)

print(f"--- 3.1 Méthode Standard ---")
print(f"Prix : {price_std:.6f} +/- {1.96*std_error_std:.6f}")
print(f"Variance : {var_std:.6e}")
print("-" * 50)


# --- B. Méthode Puts Vanille  ---
# Prix théoriques BS
bs_prices_vanilla = np.zeros(3)
for i in range(3):
    d1 = (np.log(1.0) + (r + 0.5 * sigmas[i]**2) * tau) / (sigmas[i] * np.sqrt(tau))
    d2 = d1 - sigmas[i] * np.sqrt(tau)
    bs_prices_vanilla[i] = S_t[i] * discount * scipy.stats.norm.cdf(-d2) - S_t[i] * scipy.stats.norm.cdf(-d1)

# Calcul réduction
price_vr1, var_vr1, theta_vr1 = f.compute_optimal_price(Y_target, X_vanilla, r, tau, bs_prices_vanilla)

print(f"--- 3.2 Contrôle Puts Vanille ---")
print(f"Prix : {price_vr1:.6f}")
print(f"Gain Variance : {var_std / var_vr1:.2f}x")
print(f"Thetas : {theta_vr1}")
print("-" * 50)


# --- C. Méthode Kemna-Vorst  ---
# Prix théorique Géo
price_geo_theo = f.price_KemnaVorst_Theoretical(S_t, K, r, tau, sigmas, L)

# Calcul réduction
price_vr2, var_vr2, theta_vr2 = f.compute_optimal_price(Y_target, X_geo, r, tau, [price_geo_theo])

print(f"--- 3.3 Contrôle Kemna-Vorst (Bonus) ---")
print(f"Prix : {price_vr2:.6f}")
print(f"Gain Variance : {var_std / var_vr2:.2f}x")
print(f"Theta : {theta_vr2[0]:.4f}")
print("=" * 50)

# =============================================================================
# 4. GRAPHIQUE DE CONVERGENCE 
# =============================================================================
print("Génération du graphique de convergence...")

M_range = np.arange(1, M + 1)

# Méthode Standard
Y_vec_std = Y_act

# Méthode Vanille 
X_vanilla_act = X_vanilla * discount
correction_vanilla = (X_vanilla_act - bs_prices_vanilla) @ theta_vr1
Y_vec_vanilla = Y_act - correction_vanilla

# Méthode Kemna-Vorst 
X_geo_act = X_geo * discount
correction_kv = (X_geo_act - price_geo_theo) * theta_vr2[0]
Y_vec_kv = Y_act - correction_kv

cum_mean_std = np.cumsum(Y_vec_std) / M_range
cum_mean_vanilla = np.cumsum(Y_vec_vanilla) / M_range
cum_mean_kv = np.cumsum(Y_vec_kv) / M_range

# Calcul des Intervalles de Confiance (95%)
# Largeur de l'IC = 1.96 * sigma / sqrt(m)
sigma_std = np.sqrt(var_std)
sigma_vanilla = np.sqrt(var_vr1)
sigma_kv = np.sqrt(var_vr2)

ic_std = 1.96 * sigma_std / np.sqrt(M_range)
ic_vanilla = 1.96 * sigma_vanilla / np.sqrt(M_range)
ic_kv = 1.96 * sigma_kv / np.sqrt(M_range)

plt.figure(figsize=(12, 7))

# A. Standard (Bleu)
plt.plot(M_range, cum_mean_std, label='Standard MC', color='blue', alpha=0.4)
plt.fill_between(M_range, cum_mean_std - ic_std, cum_mean_std + ic_std, color='blue', alpha=0.1)

# B. Vanille (Vert)
plt.plot(M_range, cum_mean_vanilla, label='Contrôle Puts Vanille', color='green', alpha=0.7)
plt.fill_between(M_range, cum_mean_vanilla - ic_vanilla, cum_mean_vanilla + ic_vanilla, color='green', alpha=0.15)

# C. Kemna-Vorst (Rouge)
plt.plot(M_range, cum_mean_kv, label='Kemna-Vorst', color='red', linewidth=1.5)
plt.fill_between(M_range, cum_mean_kv - ic_kv, cum_mean_kv + ic_kv, color='red', alpha=0.2)
price_ref = 0.112731
plt.axhline(y=price_ref, color='black', linestyle='--', lw=1, label=f"Prix Final ({price_ref:.4f})")
plt.title("Comparaison de la convergence des 3 méthodes (avec IC 95%)")
plt.xlabel("Nombre de simulations (M)")
plt.ylabel("Prix estimé du Put Asiatique")
plt.ylim(price_ref * 0.90, price_ref * 1.05)

plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

