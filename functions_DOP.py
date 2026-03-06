#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb  8 11:25:47 2026

@author: timothee
"""
import numpy as np
import scipy.stats

def generateur_box_muller(n_samples=1):
    n_pairs = (n_samples + 1) // 2
    u1 = np.random.uniform(0, 1, n_pairs)
    u2 = np.random.uniform(0, 1, n_pairs)
    
    R = np.sqrt(-2 * np.log(u1))
    theta = 2 * np.pi * u2
    
    z = np.concatenate([R * np.cos(theta), R * np.sin(theta)])
    
    if n_samples == 1:
        return z[0]
    return z[:n_samples]

def BS_Opt(S_t, K, s, r, cp_flag, tau):
    if tau <= 0:
        return max(K - S_t, 0) if cp_flag == "P" else max(S_t - K, 0)
        
    d1 = (np.log(S_t / K) + (r + 0.5 * s**2) * tau) / (s * np.sqrt(tau))
    d2 = d1 - s * np.sqrt(tau)
    
    if cp_flag == "C":
        return S_t * scipy.stats.norm.cdf(d1) - K * np.exp(-r * tau) * scipy.stats.norm.cdf(d2)
    elif cp_flag == "P":
        return K * np.exp(-r * tau) * scipy.stats.norm.cdf(-d2) - S_t * scipy.stats.norm.cdf(-d1)

def CF_formula(K, S_t, s, r, L, T, t):
    mu = r - 0.5*s**2
    Phi = scipy.stats.norm.cdf
    tau = T - t
    
    a = np.log(L/S_t)
    m = mu * tau
    K_p = np.log(K/S_t)
    v_tot = s * np.sqrt(tau)
    
    d2 = (K_p - m)/v_tot
    d1 = d2 - v_tot
    e2 = (a - m)/v_tot
    e1 = e2 - v_tot
    
    A = K * np.exp(-r*tau) * (Phi(d2) - Phi(e2)) - S_t * (Phi(d1) - Phi(e1))
    
    C = (L/S_t)**((2*mu)/(s**2))
    mp = 2*a + mu*tau
    d2p = (K_p - mp)/v_tot
    d1p = d2p - v_tot
    e2p = (a - mp)/v_tot
    e1p = e2p - v_tot
    
    B = K * np.exp(-r*tau) * C * (Phi(d2p) - Phi(e2p)) - S_t * C * ((L/S_t)**2) * (Phi(d1p) - Phi(e1p))
    
    return A - B


def monte_carlo_dop_euler(S_t, K, L, r, s, tau, n, M):
    dt = tau / n
    somme_payoffs = 0
    
    for j in range(M):
        S = S_t
        est_en_vie = True
        
        for i in range(n):
            z = generateur_box_muller()
            S = S + r * S * dt + s * S * np.sqrt(dt) * z
            
            if S < L:
                est_en_vie = False
                break
        
        if est_en_vie:
            somme_payoffs += max(K - S, 0)
            
    return np.exp(-r * tau) * (somme_payoffs / M)

def monte_carlo_dop_pont_brownien(S_t, K, L, r, s, tau, n, M):
    dt = tau / n
    somme_payoffs = 0
    
    for j in range(M):
        S = S_t
        S_prev = S_t
        est_en_vie = True
        
        for i in range(n):
            z = generateur_box_muller()
            S = S_prev + r * S_prev * dt + s * S_prev * np.sqrt(dt) * z

            if S < L:
                est_en_vie = False
                break 
            
            if est_en_vie:
                prob_touch = np.exp(-2 * (np.log(S_prev / L) * np.log(S / L)) / (s**2 * dt))
                if np.random.uniform(0, 1) < prob_touch:
                    est_en_vie = False
                    break
            
            S_prev = S
            
        if est_en_vie:
            somme_payoffs += max(K - S, 0)
            
    return np.exp(-r * tau) * (somme_payoffs / M)

def monte_carlo_put_vanilla(S_t, K, r, s, T, n, M):
    dt = T / n
    somme_payoffs = 0
    
    for j in range(M):
        S = S_t
        for i in range(n):
            z = generateur_box_muller()
            S = S + r * S * dt + s * S * np.sqrt(dt) * z
            
        somme_payoffs += max(K - S, 0)
        
    return np.exp(-r * T) * (somme_payoffs / M)


def monte_carlo_dop_euler_crn(S_t, K, L, r, s, T, n, M, Z_matrix):
    dt = T / n
    somme_payoffs = 0
    
    for j in range(M):
        S = S_t
        est_en_vie = True
        
        for i in range(n):
            z = Z_matrix[j, i] 
            S = S + r * S * dt + s * S * np.sqrt(dt) * z
            
            if S < L:
                est_en_vie = False
                break
        
        if est_en_vie:
            somme_payoffs += max(K - S, 0)
            
    return np.exp(-r * T) * (somme_payoffs / M)

def monte_carlo_dop_pont_brownien_crn(S_t, K, L, r, s, T, n, M, Z_matrix):
    dt = T / n
    somme_payoffs = 0
    
    for j in range(M):
        S = S_t
        S_prev = S_t
        est_en_vie = True
        
        for i in range(n):
            z = Z_matrix[j, i] 
            S = S_prev + r * S_prev * dt + s * S_prev * np.sqrt(dt) * z
            
            if S < L:
                est_en_vie = False
                break 
            
            if est_en_vie:
                prob_touch = np.exp(-2 * (np.log(S_prev / L) * np.log(S / L)) / (s**2 * dt))
                if np.random.uniform(0, 1) < prob_touch:
                    est_en_vie = False
                    break
            S_prev = S
            
        if est_en_vie:
            somme_payoffs += max(K - S, 0)
            
    return np.exp(-r * T) * (somme_payoffs / M)


def appliquer_controle(Y, X, E_X_theorique, nom):
    # Matrice de covariance [ [Var(Y), Cov(Y,X)], [Cov(X,Y), Var(X)] ]
    cov_matrix = np.cov(Y, X)
    cov_YX = cov_matrix[0, 1]
    var_X  = cov_matrix[1, 1]
    var_Y  = cov_matrix[0, 0]
    
    # Beta Optimal = Cov(Y, X) / Var(X)
    beta_opt = cov_YX / var_X
    
    # Estimateur Contrôlé : Mean(Y) - beta * (Mean(X) - E[X])
    prix_ajuste = np.mean(Y) - beta_opt * (np.mean(X) - E_X_theorique)
    
    # Estimation de la variance résiduelle théorique : Var(Y_cv) = Var(Y) * (1 - rho^2)
    rho = cov_YX / np.sqrt(var_Y * var_X)
    gain_variance = rho**2
    
    print("-" * 60)
    print(f"CONTROLE : {nom}")
    print(f"  -> Beta Optimal calculé    : {beta_opt:.6f}")
    print(f"  -> Corrélation (rho)       : {rho:.2%}")
    print(f"  -> Réduction de variance   : {gain_variance:.2%}")
    print(f"  -> PRIX AJUSTÉ             : {prix_ajuste:.6f}")
    return prix_ajuste











