#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb  1 09:48:14 2026

@author: timothee
"""
import numpy as np
import scipy.stats

# =============================================================================
# 1. FONCTIONS UTILITAIRES DE BASE
# =============================================================================

def corr_MB(n, tau, L):
    dt = tau/n
    # Z ~ N(0, 1) de taille (3, n)
    Z = np.random.normal(0, 1, size = ((len(L), n)))
    # Corrélation : dW = L @ Z * sqrt(dt)
    dW = np.transpose(L @ Z * np.sqrt(dt))
    return dW

def BS_Opt(S, K, sigma, r, T, Type="Put"):
    """ Formule fermée de Black-Scholes pour Put ou Call Européen. """
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    
    if Type == "Put":
        return K * np.exp(-r*T) * scipy.stats.norm.cdf(-d2) - S * scipy.stats.norm.cdf(-d1)
    elif Type == "Call":
        return S * scipy.stats.norm.cdf(d1) - K * np.exp(-r*T) * scipy.stats.norm.cdf(d2)

# =============================================================================
# 2. SIMULATION UNIVERSELLE 
# =============================================================================

def compute_Universal_Simulation(M, n, tau, L, S_t, K, r, sigmas, dt):
    """
    Exécute une SEULE simulation Monte-Carlo et calcule les payoffs pour :
    1. La cible (Put Asiatique Arithmétique) 
    2. Le contrôle 1 (Puts Vanille) 
    3. Le contrôle 2 (Put Asiatique Géométrique) 

    """
    d = len(S_t)
    
    # Initialisation des vecteurs de résultats
    payoff_Asian = np.zeros(M)      # Cible
    payoff_Vanilla = np.zeros((M, d)) # Contrôle 1
    payoff_Geo = np.zeros(M)        # Contrôle 2
    
   
    drift_step = (r - 0.5 * sigmas**2) * dt
    diff_step = sigmas 
    
    for m in range(M):
        dW = corr_MB(n, tau, L)
        S = np.zeros((n + 1, d))
        S[0] = S_t
        
        for k in range(n):
            # Schéma d'Euler exponentiel
            S[k+1] = S[k] * np.exp(drift_step + diff_step * dW[k])
            
        # B. Calcul du Payoff Cible (Asiatique Arithmétique )
        # Formule : Somme_i [ (1/T * Intégrale(S_i)) / S_i(0) ], par Somme Riemann
        I_arith = np.mean(S[:-1, :], axis=0) # Moyenne temporelle par actif
        Basket_arith = np.sum(I_arith / S_t) # Somme pondérée par l'inverse du spot initial
        payoff_Asian[m] = np.maximum(K - Basket_arith, 0)
        
        # C. Calcul du Payoff Contrôle 1 (Puts Vanille - Q3.2)
        # Put Européen standard sur le prix final S_T
        payoff_Vanilla[m] = np.maximum(S_t - S[-1, :], 0) # Strike = S_t (ATM)
        
        # D. Calcul du Payoff Contrôle 2 (Asiatique Géométrique)
        log_S_norm = np.log(S[:-1, :] / S_t) 
        ln_I_t = np.mean(log_S_norm, axis=1) 
        
        # Moyenne temporelle de l'indice géométrique
        mean_Geo_Basket = np.mean(np.exp(ln_I_t))
        
        # Payoff : K - d * Moyenne_Géo (car Somme ~ d * Moyenne_Géo)
        payoff_Geo[m] = np.maximum(K - d * mean_Geo_Basket, 0)
        
    return payoff_Asian, payoff_Vanilla, payoff_Geo

# =============================================================================
# 3. PRIX THÉORIQUES ET RÉDUCTION DE VARIANCE
# =============================================================================

def price_KemnaVorst_Theoretical(S_t, K, r, T, sigmas, L):
    d = len(S_t)
    
    Rho = L @ L.T
    Cov_Matrix = np.outer(sigmas, sigmas) * Rho
    sigma_I_sq = np.sum(Cov_Matrix) / (d**2)
    
    drifts_log = r - 0.5 * sigmas**2
    mu_log_G = np.mean(drifts_log)
    mean_ln_V = np.log(d) + mu_log_G * T / 2.0
    sigma_ln_V = np.sqrt(sigma_I_sq * T / 3.0)
    
    # Black-Scholes sur le Forward F = E[V]
    F = np.exp(mean_ln_V + 0.5 * sigma_ln_V**2)
    d1 = (np.log(F/K) + 0.5 * sigma_ln_V**2) / sigma_ln_V
    d2 = d1 - sigma_ln_V
    
    price = np.exp(-r*T) * (K * scipy.stats.norm.cdf(-d2) - F * scipy.stats.norm.cdf(-d1))
    
    return price

def compute_optimal_price(Y, X, r, tau, E_X_theorique):
    discount = np.exp(-r * tau)
    Y_act = Y * discount
    
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    
    E_X_theorique = np.array(E_X_theorique).reshape(-1)
        
    X_act = X * discount
    Cov_XX = np.cov(X_act.T)
    if X_act.shape[1] == 1:
        Cov_XX = np.array([[float(Cov_XX)]])
        
    Cov_XY = np.array([np.cov(X_act[:, i], Y_act)[0, 1] for i in range(X.shape[1])])
    
    # Calcul du Theta Optimal 
    # Résout : Cov_XX * theta = Cov_XY
    theta_star = np.linalg.solve(Cov_XX, Cov_XY)
    
    # Correction du prix (Estimateur sans biais)
    # Y_tilde = Y - theta * (X - E[X])
    correction = (X_act - E_X_theorique) @ theta_star
    Y_corrected = Y_act - correction
    
    return np.mean(Y_corrected), np.var(Y_corrected), theta_star