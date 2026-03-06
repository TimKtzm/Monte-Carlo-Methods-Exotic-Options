#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  2 18:34:27 2026

@author: timothee
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats
from scipy.integrate import quad
import pandas as pd
# --- Paramètres ---
S_t = 1
s = 0.25     
T = 2
t = 0
tau = T - t
r = 0.01
M = 100000     
K = 0.9       



def processus_stochastique(S_t=S_t, s=s):
    Z = np.random.normal(0, 1, size=M)   
    S = S_t * np.exp((r - 0.5 * s**2) * (T - t) + s * np.sqrt(T - t) * Z)
    return S

S_T = processus_stochastique()


# --- Fonctions de répartition  ---
#Fonction de répartition empirique
def ecdf(samples):
    sorted_samples = np.sort(samples)
    n = len(sorted_samples)
    return sorted_samples, np.arange(1, n + 1) / n

x_ecdf, y_ecdf = ecdf(S_T)

# Fonction de répartition théorique
mu = np.log(S_t) + (r - 0.5 * s**2) * (T - t)
sigma_T = s * np.sqrt(T - t) 

def F_St(x):
    return scipy.stats.norm.cdf(x=(np.log(x) - mu) / sigma_T)

S_values = np.linspace(S_T.min(), S_T.max(), 500)
F_theo = F_St(S_values)



#  Calcul de la densité théorique (PDF Log-Normale))
pdf_values = (1 / (S_values * sigma_T * np.sqrt(2 * np.pi))) * \
             np.exp(- (np.log(S_values) - mu)**2 / (2 * sigma_T**2))


plt.figure(figsize=(10, 6))

# Histogramme (Empirique)
plt.hist(S_T, bins=100, density=True, alpha=0.7, color='skyblue',
         edgecolor='black', label='Densité Empirique (Monte Carlo)')

# Courbe (Théorique)
plt.plot(S_values, pdf_values, 'r-', linewidth=2.5, label='Densité Théorique (Log-Normale)')

plt.title('Densité Empirique vs Théorique de $S_T$', fontsize=14)
plt.xlabel('Valeur de $S_T$', fontsize=12)
plt.ylabel('Densité', fontsize=12)
plt.legend() 
plt.grid(alpha=0.3)
plt.show()


# Comparaison ECDF vs Théorique
plt.figure(figsize=(12, 6))
plt.plot(x_ecdf, y_ecdf, 'b-', linewidth=1, label='Empirique (Monte Carlo)')
plt.plot(S_values, F_theo, 'r--', linewidth=2, label='Théorique')
plt.title('Comparaison: Fonction de répartition empirique vs théorique', fontsize=14)
plt.xlabel('$S_T$', fontsize=12)
plt.ylabel('$F_{S_T}(x)$', fontsize=12)
plt.grid(alpha=0.3)
plt.legend()
plt.show()










# --- Analyse du Biais ---

m_values = np.geomspace(100, M, num=50, dtype=int)
mean_error_list = []      
for m in m_values:
    sample_m = S_T[:m]
    F_emp_m = np.mean(sample_m[:, np.newaxis] <= S_values[np.newaxis, :], axis=0)
    bias = np.mean(F_emp_m - F_theo)
    mean_error_list.append(bias)

#  Graph
plt.figure(figsize=(10, 6))
plt.plot(m_values, mean_error_list, 'g-o', label='Erreur Moyenne (Biais)')
plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Cible (0)')
plt.title('Évolution du Biais Moyen en fonction de M', fontsize=14)
plt.xlabel('Nombre de simulations $M$ (Log)', fontsize=12)
plt.ylabel('Moyenne des Résidus', fontsize=12)
plt.xscale('log')
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.show()







# --- Graphique des Résidus  ---
F_emp_finale = np.mean(S_T[:, np.newaxis] <= S_values[np.newaxis, :], axis=0)
residus = F_emp_finale - F_theo
plt.figure(figsize=(10, 6))
plt.plot(S_values, residus, 'purple', linewidth=1.5)
plt.axhline(0, color='black', linestyle='--', linewidth=1) 
plt.title(f'Résidus de la Fonction de Répartition (M={M})', fontsize=14)
plt.xlabel('Prix $S_T$', fontsize=12)
plt.ylabel('Erreur ($F_{emp} - F_{theo}$)', fontsize=12)
plt.grid(alpha=0.3)
max_err = np.max(np.abs(residus))
plt.ylim(-max_err * 1.2, max_err * 1.2)

plt.show()







# Calcul de l'erreur quadratique moyenne sur la répartition
def F_empirique_val(x, samples):
    return np.mean(samples <= x)

F_emp_vals = np.array([F_empirique_val(val, S_T) for val in S_values])
mse = np.mean((F_emp_vals - F_theo)**2)
print(f"Erreur quadratique moyenne (CDF): {mse:.6f}")

# --- Analyse de convergence de l'erreur (MSE) ---
m_values = np.geomspace(100, M, num=50, dtype=int) 
mse_list = []
for m in m_values:
    sample_m = S_T[:m]
    F_emp_m = np.mean(sample_m[:, np.newaxis] <= S_values[np.newaxis, :], axis=0)
    current_mse = np.mean((F_emp_m - F_theo)**2)
    mse_list.append(current_mse)

# Graph de Convergence
plt.figure(figsize=(10, 6))
plt.plot(m_values, mse_list, 'b-o', label='MSE calculée')
theo_convergence = mse_list[0] * (m_values[0] / m_values)
plt.plot(m_values, theo_convergence, 'r--', label=r'Convergence théorique ($1/M$)')
plt.xscale('log')
plt.yscale('log')
plt.title('Convergence de l\'erreur (MSE) de la CDF', fontsize=14)
plt.xlabel('Nombre de simulations $M$ (Log)', fontsize=12)
plt.ylabel('Erreur Quadratique Moyenne (Log)', fontsize=12)
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.show()

print(f"MSE finale (M={M}): {mse_list[-1]:.8f}")






# --- Convergence de l'estimateur Monte Carlo ---
Est_theorique = S_t * np.exp(r * (T - t))  
cumulative_means = np.cumsum(S_T) / np.arange(1, M + 1)
cumulative_stds = [np.std(S_T[:n]) for n in range(1, M + 1)]
cumulative_errors = [cumulative_stds[n-1] / np.sqrt(n) for n in range(1, M + 1)]
z_95 = scipy.stats.norm.ppf(0.975)
lower_bounds = cumulative_means - z_95 * np.array(cumulative_errors)
upper_bounds = cumulative_means + z_95 * np.array(cumulative_errors)
plt.figure(figsize=(10, 6))
n_values = np.arange(1, M + 1)
plt.fill_between(n_values, lower_bounds, upper_bounds, alpha=0.3, color='orange', label='IC 95%')
plt.plot(n_values, cumulative_means, 'b-', label='Estimateur Monte Carlo')
plt.axhline(y=Est_theorique, color='red', linestyle='--', label=f'Théorique = {Est_theorique:.4f}')
plt.xlabel('Nombre de simulations (N)')
plt.ylabel('E[S_T] estimé')
plt.title('Convergence de l\'estimateur Monte Carlo')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ---Prix du Put ---

# A. Formule Black-Scholes fermée
def BS_Opt(S_t, K, s, r, cp_flag, tau):
    d1 = (np.log(S_t / K) + (r + 0.5 * s**2) * tau) / (s * np.sqrt(tau))
    d2 = d1 - s * np.sqrt(tau)
    
    if cp_flag == "C":
        return S_t * scipy.stats.norm.cdf(d1) - K * np.exp(-r * tau) * scipy.stats.norm.cdf(d2)
    elif cp_flag == "P":
        return K * np.exp(-r * tau) * scipy.stats.norm.cdf(-d2) - S_t * scipy.stats.norm.cdf(-d1)

# B. Evaluation par théorème de transfert
def evaluation_th_transfert(S_t, K, r, sigma, T, t):
    tau = T - t
    def log_normal_pdf(x):
        if x <= 0:
            return 0.0
        m = np.log(S_t) + (r - 0.5 * sigma**2) * tau
        s_dev = sigma * np.sqrt(tau)
        coef = 1 / (x * s_dev * np.sqrt(2 * np.pi))
        exponent = -((np.log(x) - m)**2) / (2 * s_dev**2)
        return coef * np.exp(exponent)

    def integrand(x):
        return (K - x) * log_normal_pdf(x)
    integral_result, error_estimate = quad(integrand, 0, K)
    prix_transfert = np.exp(-r * tau) * integral_result
    return prix_transfert, error_estimate

# C. Evaluation par Inverse CDF
def evaluation_inverse_cdf(S_t, K, r, s, tau, M):
    U = np.random.uniform(0, 1, M)
    # ST = F^-1(U) via la fonction quantile norm.ppf
    ST_simule = S_t * np.exp((r - 0.5 * s**2) * tau + s * np.sqrt(tau) * scipy.stats.norm.ppf(U))
    payoffs = np.maximum(K - ST_simule, 0)
    prix_mc = np.exp(-r * tau) * np.mean(payoffs)
    erreur_type = np.std(payoffs) / np.sqrt(M)
    ic = (prix_mc - 1.96 * erreur_type, prix_mc + 1.96 * erreur_type)
    return prix_mc, ic

prix_bs = BS_Opt(S_t, K, s, r, cp_flag='P', tau=tau)
print(f"Prix théorique BS (Put): {prix_bs:.6f}")
prix_inverse, ic_inverse = evaluation_inverse_cdf(S_t, K, r, s, tau, M)
print(f"Prix simulé par inverse (Inverse CDF): {prix_inverse:.6f} | IC 95%: {ic_inverse}")
prix_th_transfert, error_estimate = evaluation_th_transfert(S_t, K, r, s, T, t)
print(f"Prix par transfert (Intégration): {prix_th_transfert:.6f} | Erreur: {error_estimate}")



data = {
    "Méthode": ["Black-Scholes (Référence)", "Théorème Transfert (Quad)", f"Inverse CDF (M={M})"],
    "Prix Calculé": [prix_bs, prix_th_transfert, prix_inverse],
    "Biais Absolu (Erreur)": [0.0, abs(prix_th_transfert - prix_bs), abs(prix_inverse - prix_bs)],
    "Biais Relatif (%)": [0.0, abs(prix_th_transfert - prix_bs)/prix_bs * 100, abs(prix_inverse - prix_bs)/prix_bs * 100],
    "IC":['-','-',ic_inverse]
}

df_biais = pd.DataFrame(data)
pd.set_option('display.float_format', '{:.6f}'.format)

print("\n=== TABLEAU COMPARATIF DES BIAIS ===")
print(df_biais.to_string(index=False))















