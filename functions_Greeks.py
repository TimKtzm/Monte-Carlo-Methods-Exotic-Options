#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 18:23:29 2026

@author: timothee
"""

import numpy as np
from scipy.stats import norm

# ==========================================
# 1. UTILITAIRES 
# ==========================================

def van_der_corput(n, base=2):
    """Générateur de suite de Van der Corput."""
    vdc = 0
    denom = 1
    while n > 0:
        denom *= base
        n, rem = divmod(n, base)
        vdc += rem / denom
    return vdc

def generate_vdc(M):
    """Génère un vecteur Z gaussien basé sur Van der Corput."""
    vdc_points = np.array([van_der_corput(i) for i in range(1, M + 1)])
    return norm.ppf(vdc_points)

# ==========================================
# 2. MODÈLES DE PRICING ET GRECQUES
# ==========================================

def put_price_mc(S_t, K, r, sigma, T, t, Z):
    """Pricing Monte Carlo standard."""
    S_T = S_t * np.exp((r - 0.5 * sigma**2) * (T-t) + sigma * np.sqrt(T-t) * Z)
    payoffs = np.maximum(K - S_T, 0)
    return np.exp(-r * (T-t)) * np.mean(payoffs), np.var(payoffs)

def compute_ClosedFormula_Diff(K, S_t, s, r, T, t):
    """Formule fermée de Black-Scholes (Référence)."""
    if T - t <= 0: 
        return {'Delta': 0, 'Gamma': 0, 'Vega': 0}
        
    d1 = (np.log(S_t / K) + (r + 0.5 * s**2) * (T - t)) / (s * np.sqrt(T - t))
    d2 = d1 - s * np.sqrt(T - t)
    
    phi_d1 = norm.cdf(d1)
    N_d1 = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    
    Delta = phi_d1 - 1
    Gamma = N_d1 / (S_t * s * np.sqrt(T - t))
    Vega = S_t * np.sqrt(T - t) * N_d1
    
    return {'Delta': Delta, 'Gamma': Gamma, 'Vega': Vega}

# ==========================================
# 3. MÉTHODES DE DIFFÉRENTIATION
# ==========================================

def finite_diff_method(S_t, epsilon, K, r, sigma, T, t, Z):
    """Méthode des Différences Finies """
    P_up, _ = put_price_mc(S_t + epsilon, K, r, sigma, T, t, Z)
    P_down, _ = put_price_mc(S_t - epsilon, K, r, sigma, T, t, Z)
    
    Delta = (P_up - P_down) / (2 * epsilon)
    
    P_center, _ = put_price_mc(S_t, K, r, sigma, T, t, Z)
    Gamma = (P_up - 2 * P_center + P_down) / (epsilon**2)
    

    P_up_V, _ = put_price_mc(S_t, K, r, sigma + epsilon, T, t, Z)
    P_down_V, _ = put_price_mc(S_t, K, r, sigma - epsilon, T, t, Z)
    Vega = (P_up_V - P_down_V) / (2 * epsilon)
    
    return {'Delta': Delta, 'Gamma': Gamma, 'Vega': Vega}

def compute_Pathwise_diff(K, S_t, s, r, Z, T, t, w=1):
    """Méthode Pathwise"""
    S_T = S_t * np.exp((r - 0.5 * s**2) * (T-t) + s * np.sqrt(T-t) * Z)
    
    dphiS_TdSt = np.where(S_T < K, -1, 0)
    dS_TdS_t = S_T / S_t
    comp_factor = np.exp(-r*(T-t))
    
    Delta_est = comp_factor * dphiS_TdSt * dS_TdS_t * w
    Delta = np.mean(Delta_est)
    
    Gamma_est = (comp_factor * K * dphiS_TdSt * Z * np.sqrt((T-t))) / (S_t**2 * s * (T-t)) * w
    Gamma = np.mean(Gamma_est)
    
    Vega_est = comp_factor * dphiS_TdSt * S_T * (-s*(T-t) + (Z*(np.sqrt(T-t)))) * w
    Vega = np.mean(Vega_est)
    
    return {'Delta': Delta, 'Gamma': Gamma, 'Vega': Vega}

def compute_LogLik_diff(K, S_t, s, r, Z, T, t, w=1):
    """Méthode de Vraisemblance (Log-Likelihood / Malliavin)."""
    S_T = S_t * np.exp((r - 0.5 * s**2) * (T-t) + s * np.sqrt(T-t) * Z)    
    phiS_T = np.maximum(K - S_T, 0)
    comp_factor = np.exp(-r*(T-t))    
    
    Delta_est = (comp_factor * np.sqrt(T-t) * Z * phiS_T) / (s * S_t * (T-t)) * w
    Delta = np.mean(Delta_est)
    
    weight = ((Z**2 - 1) / s) - (np.sqrt(T-t) * Z)
    Gamma_est = (comp_factor * phiS_T * weight) / (S_t**2 * s * (T-t)) * w
    Gamma = np.mean(Gamma_est)
    
    Vega_est = (comp_factor * phiS_T * weight) * w
    Vega = np.mean(Vega_est)
    
    return {'Delta': Delta, 'Gamma': Gamma, 'Vega': Vega}

# ==========================================
# 4. ESTIMATIONS AVEC ERREUR TYPE (SE)
# ==========================================

def compute_Pathwise_diff_with_SE(K, S_t, sigma, r, Z, T, t):
    S_T = S_t * np.exp((r - 0.5 * sigma**2) * (T-t) + sigma * np.sqrt(T-t) * Z)
    comp = np.exp(-r*(T-t))
    dphi = np.where(S_T < K, -1, 0)
    
    delta_sims = comp * dphi * (S_T / S_t)
    gamma_sims = (comp * K * dphi * Z * np.sqrt(T-t)) / (S_t**2 * sigma * (T-t))
    vega_sims = comp * dphi * S_T * (-sigma * (T-t) + Z * np.sqrt(T-t))
    
    results = {}
    for name, sims in [('Delta', delta_sims), ('Gamma', gamma_sims), ('Vega', vega_sims)]:
        results[name] = (np.mean(sims), np.std(sims) / np.sqrt(len(Z)))
    return results

def compute_LogLik_diff_with_SE(K, S_t, sigma, r, Z, T, t):
    S_T = S_t * np.exp((r - 0.5 * sigma**2) * (T-t) + sigma * np.sqrt(T-t) * Z)
    phi = np.maximum(K - S_T, 0)
    comp = np.exp(-r*(T-t))
    
    delta_weight = Z / (S_t * sigma * np.sqrt(T-t))
    gamma_weight = (Z**2 - 1) / (S_t**2 * sigma**2 * (T-t)) - Z / (S_t**2 * sigma * np.sqrt(T-t))
    vega_weight = (Z**2 - 1) / sigma - Z * np.sqrt(T-t)
    
    results = {}
    for name, weight in [('Delta', delta_weight), ('Gamma', gamma_weight), ('Vega', vega_weight)]:
        sims = comp * phi * weight
        results[name] = (np.mean(sims), np.std(sims) / np.sqrt(len(Z)))
    return results

def finite_diff_method_with_SE(S_t, epsilon, sigma, T, t, Z, K, r):
    def get_payoffs(S, s):
        ST = S * np.exp((r - 0.5 * s**2) * (T-t) + s * np.sqrt(T-t) * Z)
        return np.exp(-r * (T-t)) * np.maximum(K - ST, 0)

    delta_sims = (get_payoffs(S_t + epsilon, sigma) - get_payoffs(S_t - epsilon, sigma)) / (2 * epsilon)
    gamma_sims = (get_payoffs(S_t + epsilon, sigma) - 2*get_payoffs(S_t, sigma) + get_payoffs(S_t - epsilon, sigma)) / (epsilon**2)
    vega_sims = (get_payoffs(S_t, sigma + epsilon) - get_payoffs(S_t, sigma - epsilon)) / (2 * epsilon)
    
    results = {}
    for name, sims in [('Delta', delta_sims), ('Gamma', gamma_sims), ('Vega', vega_sims)]:
        results[name] = (np.mean(sims), np.std(sims) / np.sqrt(len(Z)))
    return results

# ==========================================
# 5. IMPORTANCE SAMPLING
# ==========================================

def compute_theta(K, S_t, r, s, T, t):
    return (np.log(K/S_t) - (r - 0.5 * s**2)*(T-t))/(s * np.sqrt(T-t))

def put_price_IS(S_t, K, r, s, T, t, Z_star, L_theta):
    S_T = S_t * np.exp((r - 0.5 * s**2) * (T-t) + s * np.sqrt(T-t) * Z_star)
    w_payoffs = np.maximum(K - S_T, 0) * L_theta
    return np.exp(-r * (T-t)) * np.mean(w_payoffs), np.var(w_payoffs)

def finite_diff_IS(S_t, epsilon, K, r, s, T, t, Z_star, L_theta):
    P_up, _ = put_price_IS(S_t + epsilon, K, r, s, T, t, Z_star, L_theta)
    P_down, _ = put_price_IS(S_t - epsilon, K, r, s, T, t, Z_star, L_theta)
    
    Delta = (P_up - P_down) / (2 * epsilon)
    
    P_center, _ = put_price_IS(S_t, K, r, s, T, t, Z_star, L_theta)
    Gamma = (P_up - 2 * P_center + P_down) / (epsilon**2)
    
    P_up_V, _ = put_price_IS(S_t, K, r, s + epsilon, T, t, Z_star, L_theta)
    P_down_V, _ = put_price_IS(S_t, K, r, s - epsilon, T, t, Z_star, L_theta)
    Vega = (P_up_V - P_down_V) / (2 * epsilon)
    
    return {'Delta': Delta, 'Gamma': Gamma, 'Vega': Vega}