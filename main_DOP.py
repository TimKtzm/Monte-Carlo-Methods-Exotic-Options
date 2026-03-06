#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb  8 11:31:35 2026

@author: timothee
"""



import numpy as np
import matplotlib.pyplot as plt
import functions_DOP as f  
import sys
import os
try:
    dossier_projet = os.path.dirname(os.path.abspath(__file__))
except NameError:
    dossier_projet = os.getcwd()
if dossier_projet not in sys.path:
    sys.path.append(dossier_projet)
#sys.path.append("/Users/timothee/Documents/Université Lille/M2/Méthodes de Monte-Carlo/Projet")

# --- Paramètres Généraux ---
S_t = 1.0    
r = 0.01     
s = 0.25     
T = 2.0  
t = 0
tau = T - t    
M = 100000    
K = 1.1      
L = 0.7      

# =============================================================================
# 1. Comparaison Méthodes & Convergence (CRN)
# =============================================================================
print("\n--- 1. Comparaison Euler vs Pont Brownien (Common Random Numbers) ---")
n_steps = 200 
print("Génération de la matrice des aléas (Z_matrix)...")
Z_matrix = np.zeros((M, n_steps))

for j in range(M):
    Z_matrix[j, :] = f.generateur_box_muller(n_steps)

# Calcul des Prix
prix_euler = f.monte_carlo_dop_euler_crn(S_t, K, L, r, s, tau, n_steps, M, Z_matrix)
prix_pont  = f.monte_carlo_dop_pont_brownien_crn(S_t, K, L, r, s, tau, n_steps, M, Z_matrix)
prix_ref   = f.CF_formula(K, S_t, s, r, L, T, t)
print("-" * 60)
print(f"{'Méthode':<25} | {'Prix':<12} | {'Biais (Erreur)':<12}")
print("-" * 60)
print(f"{'Vraie Valeur (Formule)':<25} | {prix_ref:.6f}     | {'-':<12}")
print(f"{'Euler (CRN)':<25} | {prix_euler:.6f}     | {prix_euler - prix_ref:+.6f}")
print(f"{'Pont Brownien (CRN)':<25} | {prix_pont:.6f}     | {prix_pont - prix_ref:+.6f}")
print("-" * 60)



# =============================================================================
# 2. Convergence d'Euler 
# =============================================================================
print("\n\n--- 2. Convergence du schéma d'Euler (Pas variable) ---")
tailles_n = [10, 50, 100, 500]
print(f"{'n (pas)':<10} | {'Prix Euler':<15}")
print("-" * 30)

for n in tailles_n:
    prix = f.monte_carlo_dop_euler(S_t, K, L, r, s, tau, n, M)
    print(f"{n:<10} | {prix:.6f}")


# =============================================================================
# 3. Réduction de Variance 
# =============================================================================
print("\n\n--- 3. Réduction de Variance (Beta Optimal & Parité Call-Put) ---")
dt = tau / n_steps
actualisation = np.exp(-r * tau)

# Espérances théoriques des variables de contrôle
# 1. Put Vanille (Formule de Black-Scholes)
prix_put_vanille_ref = f.BS_Opt(S_t, K, s, r, cp_flag='P', tau=tau)
# 2. Martingale (Sous-jacent actualisé) : E[e^{-rT} * S_T] = S_0
esperance_martingale_ref = S_t 


Y_samples = np.zeros(M)      # Y : Payoff Option Barrière (Simulé)
X1_samples = np.zeros(M)     # X1 : Payoff Put Vanille (Variable de contrôle 1)
X2_samples = np.zeros(M)     # X2 : Martingale S_T (Variable de contrôle 2)
for j in range(M):
    S = S_t
    est_en_vie = True
    S_prev = S_t
    
    for i in range(n_steps):
            z = f.generateur_box_muller()
            S = S + r * S * dt + s * S * np.sqrt(dt) * z
        
            if est_en_vie:
                prob_touch = np.exp(-2 * (np.log(S_prev / L) * np.log(S / L)) / (s**2 * dt))
                if S < L or np.random.uniform(0, 1) < prob_touch:
                    est_en_vie = False
        
            S_prev = S
    # Y : Option Barrière 
    Y_val = actualisation * max(K - S, 0) if est_en_vie else 0
    Y_samples[j] = Y_val
    
    # X1 : Put Vanille (Contrôle 1)
    X1_val = actualisation * max(K - S, 0)
    X1_samples[j] = X1_val
    
    # X2 : Parité Call-Put / Martingale (Contrôle 2)
    # Variable : e^{-rT} * S_T
    X2_val = actualisation * S
    X2_samples[j] = X2_val


print("=" * 60)
print(f"Prix Standard (MC simple)    : {np.mean(Y_samples):.6f}")

# Application Contrôle 1 : Put Vanille
f.appliquer_controle(Y_samples, X1_samples, prix_put_vanille_ref, "PUT VANILLE")

# Application Contrôle 2 : Parité Call-Put (Martingale)
f.appliquer_controle(Y_samples, X2_samples, esperance_martingale_ref, "PARITE CALL-PUT (S_T)")

print("=" * 60)


# --- Génération des données du graphique ---
# 1. Beta Put Vanille
cov_1 = np.cov(Y_samples, X1_samples)
beta_1 = cov_1[0, 1] / cov_1[1, 1]

# 2. Beta Martingale
cov_2 = np.cov(Y_samples, X2_samples)
beta_2 = cov_2[0, 1] / cov_2[1, 1]
Y_adj_vanille = Y_samples - beta_1 * (X1_samples - prix_put_vanille_ref)
Y_adj_marting = Y_samples - beta_2 * (X2_samples - esperance_martingale_ref)


indices = np.arange(1, M + 1)
convergence_standard = np.cumsum(Y_samples) / indices
convergence_vanille  = np.cumsum(Y_adj_vanille) / indices
convergence_marting  = np.cumsum(Y_adj_marting) / indices


plt.figure(figsize=(12, 6))
prix_theorique = prix_ref
plt.axhline(y=prix_theorique, color='red', linestyle='--', linewidth=2, label=f'Prix Théorique ({prix_theorique:.4f})')
plt.plot(indices, convergence_standard, label='Standard MC', color='grey', alpha=0.6, linewidth=1)
plt.plot(indices, convergence_marting, label=f'Contrôle Martingale (S_T)', color='orange', linewidth=1.5)
plt.plot(indices, convergence_vanille, label=f'Contrôle Put Vanille', color='blue', linewidth=1.5)


plt.title(f"Convergence des Estimateurs (M={M})")
plt.xlabel("Nombre de simulations")
plt.ylabel("Prix estimé du DOP")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
prix_final = convergence_vanille[-1]
plt.ylim(prix_final * 0.95, prix_final * 1.05)

plt.show()

# =============================================================================
# 4. Graphiques de Sensibilité
# =============================================================================
print("\n\n--- 4. Génération des graphiques ---")
M_graph = 2000 

plt.figure(figsize=(14, 6))


# A. Sensibilité au Strike (K)
strikes_plot = np.linspace(0.8, 1.8, 10)

prix_dop_k = [f.monte_carlo_dop_pont_brownien(S_t, k, 0.7, r, s, tau, n_steps, M_graph) for k in strikes_plot]
prix_vanilla_k = [f.monte_carlo_put_vanilla(S_t, k, r, s, tau, n_steps, M_graph) for k in strikes_plot]
prix_theorique_k = [f.CF_formula(k, S_t, s, r, 0.7, T, 0) for k in strikes_plot]

plt.subplot(1, 2, 1)
plt.plot(strikes_plot, prix_vanilla_k, 'r--', alpha=0.6, label='Put Vanilla (MC)')
plt.plot(strikes_plot, prix_dop_k, 'b-o', label='DOP (Monte Carlo)')
plt.plot(strikes_plot, prix_theorique_k, 'k-', linewidth=1.5, label='DOP (Formule Fermée)')

plt.title("Sensibilité au Strike K (L=0.7)")
plt.xlabel("Strike K")
plt.ylabel("Prix")
plt.legend()
plt.grid(True, alpha=0.3)


# B. Sensibilité à la Barrière (L)

barrieres_plot = np.linspace(0.4, 0.95, 10)
prix_dop_l = [f.monte_carlo_dop_pont_brownien(S_t, 1.1, l, r, s, tau, n_steps, M_graph) for l in barrieres_plot]
prix_ref_vanille = f.monte_carlo_put_vanilla(S_t, 1.1, r, s, tau, n_steps, M_graph)
prix_theorique_l = [f.CF_formula(1.1, S_t, s, r, l, T, 0) for l in barrieres_plot]
plt.subplot(1, 2, 2)
plt.axhline(y=prix_ref_vanille, color='r', linestyle='--', alpha=0.6, label='Put Vanilla (K=1.1)')
plt.plot(barrieres_plot, prix_dop_l, 'b-o', label='DOP (Monte Carlo)')
plt.plot(barrieres_plot, prix_theorique_l, 'k-', linewidth=1.5, label='DOP (Formule Fermée)')

plt.title("Sensibilité à la Barrière L (K=1.1)")
plt.xlabel("Barrière L")
plt.ylabel("Prix")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
print("Terminé.")
