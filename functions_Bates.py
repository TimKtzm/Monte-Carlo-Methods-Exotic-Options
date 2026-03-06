#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 10 18:04:04 2026

@author: timothee
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import ndtri
from scipy import integrate
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import math

# ==============================================================================
# 1. CONFIGURATION & PARAMÈTRES
# ==============================================================================

def get_default_params():
    """Retourne un dictionnaire contenant tous les paramètres par défaut."""
    return {
        # Paramètres de simulation
        'S_t': 1.0,
        'v_t': 0.05,
        'T': 5.0,
        't':0,
        'r': 0.02,
        'M': 100000,     
        'n_steps_per_year': 300, 
        
        # Paramètres Heston
        'kappa': 0.03,
        'theta': 0.07,
        'xi': 0.25,      # Vol of Vol
        'rho': -0.5,     # Corrélation
        
        # Paramètres Sauts (Bates)
        'lam': 4.0,      # Intensité
        'mu_z': 0.1,     # Moyenne log-saut
        'sigma_z': 0.3,  # Vol log-saut
        
        # Paramètres Option
        'K': 1.05
        

    }


def precompute_constants(p):
    p['tau'] = p['T'] - p['t']
    p['n'] = int(p['tau'] * p['n_steps_per_year'])
    p['dt'] = p['tau'] / p['n']
    
    # Correction martingale des sauts
    mu_A = np.exp(p['mu_z'] + 0.5 * p['sigma_z']**2)
    p['correction_drift'] = p['lam'] * (mu_A - 1)
    
    return p



# ==============================================================================
# 2. OUTILS DE SIMULATION
# ==============================================================================

def generate_correlated_brownians(n, dt, rho, M):
    """Génère les incréments browniens corrélés via Cholesky."""
    corr_matrix = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(corr_matrix)
    Z = np.random.normal(0, 1, size=(2, M, n))
    correlated_Z = np.tensordot(L, Z, axes=1) 
    dW = np.transpose(correlated_Z * np.sqrt(dt), (2, 1, 0))
    return dW

def simulate_jumps(n, M, dt, lam, mu_z, sigma_z):
    """Génère la composante de saut (log-return) pour chaque pas de temps."""
    N_sauts = np.random.poisson(lam * dt, size=(n, M))
    mean_jump = N_sauts * mu_z
    std_jump = np.sqrt(N_sauts) * sigma_z
    Z_saut = np.random.normal(0, 1, size=(n, M))
    saut_log = mean_jump + std_jump * Z_saut
    return saut_log



_TG_CACHE = None

def _generate_tg_cache(n_points=1000, psi_max=500.0):
#Résolution de l'équation r(psi)
    psi_grid = np.linspace(1e-5, psi_max, n_points)
    f_mu_vals = []
    f_sigma_vals = []
    
    # Définition de l'équation non-linéaire pour r (Andersen)
    # r*phi(r) + Phi(r)*(1+r^2) = (1+Psi)*(phi(r) + r*Phi(r))^2
    def equation_to_solve(r, psi):
        pdf = norm.pdf(r)
        cdf = norm.cdf(r)
        lhs = r * pdf + cdf * (1 + r**2)
        rhs = (1 + psi) * (pdf + r * cdf)**2
        return lhs - rhs

    for psi in psi_grid:
        # Recherche de racine pour r 
        try:
            r = brentq(equation_to_solve, -20.0, 20.0, args=(psi,))
        except ValueError:
            r = 0.0 
            
        pdf = norm.pdf(r)
        cdf = norm.cdf(r)
        denom = pdf + r * cdf
        
        # Calcul de f_mu et f_sigma 
        f_mu = r / denom
        f_sigma = np.sqrt(1/psi) / denom
        
        f_mu_vals.append(f_mu)
        f_sigma_vals.append(f_sigma)
        
    # Fonctions d'interpolation
    interp_mu = interp1d(psi_grid, f_mu_vals, kind='linear', fill_value="extrapolate")
    interp_sigma = interp1d(psi_grid, f_sigma_vals, kind='linear', fill_value="extrapolate")
    
    return interp_mu, interp_sigma

# ==============================================================================
# 3. SCHÉMAS D'EULER (ABSORPTION & RÉFLEXION)
# ==============================================================================
def simulate_bates_euler(p, scheme='absorption'):
    """Simule Bates avec Euler. schema: 'absorption' ou 'reflection'."""
    print(f"Simulation Euler ({scheme})...")
    S = np.full((p['n'] + 1, p['M']), p['S_t'])
    v = np.full((p['n'] + 1, p['M']), p['v_t'])
    
    dW = generate_correlated_brownians(p['n'], p['dt'], p['rho'], p['M'])
    sauts_log = simulate_jumps(p['n'], p['M'], p['dt'], p['lam'], p['mu_z'], p['sigma_z'])
    
    for i in range(1, p['n'] + 1):
        v_prev = v[i-1]
        
        if scheme == 'absorption':
            v_process = np.maximum(v_prev, 0)
            drift_v = p['kappa'] * (p['theta'] - v_process) * p['dt']
            diff_v = p['xi'] * np.sqrt(v_process) * dW[i-1, :, 1]
            v[i] = np.maximum(v_prev + drift_v + diff_v, 0)
            v_used_for_S = np.maximum(v_prev, 0)
            
        elif scheme == 'reflection':
            v_process = np.abs(v_prev)
            drift_v = p['kappa'] * (p['theta'] - v_process) * p['dt']
            diff_v = p['xi'] * np.sqrt(v_process) * dW[i-1, :, 1]
            v[i] = np.abs(v_prev + drift_v + diff_v)
            v_used_for_S = np.abs(v_prev)
            
        drift_S = (p['r'] - p['correction_drift'] - 0.5 * v_used_for_S) * p['dt']
        diffusion_S = np.sqrt(v_used_for_S) * dW[i-1, :, 0]
        S[i] = S[i-1] * np.exp(drift_S + diffusion_S + sauts_log[i-1])
        
    return S, v, None, np.sum(sauts_log, axis=0)


# ==============================================================================
# 4. SCHÉMA QUADRATIC EXPONENTIAL (QE)
# ==============================================================================

def simulate_bates_qe(p):
    """Simule Bates avec QE (Andersen). Retourne S, v, et Z_S_mat."""
    print("Simulation QE (Andersen)...")
    S = np.full((p['n'] + 1, p['M']), p['S_t'])
    v = np.full((p['n'] + 1, p['M']), p['v_t'])
    
    # Constantes QE
    exp_kdt = np.exp(-p['kappa'] * p['dt'])
    C0 = p['theta'] * (1 - exp_kdt)
    C1 = (p['xi']**2 * exp_kdt / p['kappa']) * (1 - exp_kdt)
    C2 = (p['theta'] * p['xi']**2 / (2 * p['kappa'])) * (1 - exp_kdt)**2
    
    # Constantes Prix
    gamma1, gamma2 = 0.5, 0.5
    k0_p = -(p['rho'] * p['kappa'] * p['theta'] * p['dt']) / p['xi']
    k1_p = gamma1 * p['dt'] * (p['kappa'] * p['rho'] / p['xi'] - 0.5) - p['rho'] / p['xi']
    k2_p = gamma2 * p['dt'] * (p['kappa'] * p['rho'] / p['xi'] - 0.5) + p['rho'] / p['xi']
    k3_p = gamma1 * p['dt'] * (1 - p['rho']**2)
    k4_p = gamma2 * p['dt'] * (1 - p['rho']**2)
    PSI_CRITIC = 1.5

    # Aleas
    U_V_mat = np.random.uniform(size=(p['n'], p['M']))
    Z_S_mat = np.random.normal(size=(p['n'], p['M']))
    sauts_log = simulate_jumps(p['n'], p['M'], p['dt'], p['lam'], p['mu_z'], p['sigma_z'])

    for i in range(1, p['n'] + 1):
        v_prev = v[i-1]
        
        m = C0 + v_prev * exp_kdt
        s2 = v_prev * C1 + C2
        psi = s2 / m**2
        v_next = np.zeros(p['M'])
        mask_quad = (psi <= PSI_CRITIC)
        mask_exp = ~mask_quad
        
        if np.any(mask_quad):
            psi_q = psi[mask_quad]
            m_q = m[mask_quad]
            u_q = U_V_mat[i-1, mask_quad]
            inv_psi = 1.0 / psi_q
            b2 = 2 * inv_psi - 1 + np.sqrt(2 * inv_psi * (2 * inv_psi - 1))
            b = np.sqrt(b2)
            a = m_q / (1 + b2)
            z_v = ndtri(u_q)
            v_next[mask_quad] = a * (b + z_v)**2
            
        if np.any(mask_exp):
            psi_e = psi[mask_exp]
            m_e = m[mask_exp]
            u_e = U_V_mat[i-1, mask_exp]
            p_switch = (psi_e - 1) / (psi_e + 1)
            beta = (1 - p_switch) / m_e
            val_exp = np.where(u_e <= p_switch, 0.0, np.log((1 - p_switch) / (1 - u_e)) / beta)
            v_next[mask_exp] = val_exp
            
        v[i] = v_next

        drift_rate = (p['r'] - p['correction_drift']) * p['dt']
        term_sqrt = np.sqrt(k3_p * v_prev + k4_p * v_next)
        log_S_next = np.log(S[i-1]) + drift_rate + k0_p + \
                     k1_p * v_prev + k2_p * v_next + \
                     term_sqrt * Z_S_mat[i-1] + \
                     sauts_log[i-1]
        S[i] = np.exp(log_S_next)
        
    return S, v, Z_S_mat, np.sum(sauts_log, axis=0)

# ==============================================================================
# 5. SCHEMA TRUNCATED-GAUSSIAN
# ==============================================================================
def simulate_bates_tg(p):
    """
    Simule le modèle de Bates avec le schéma Truncated Gaussian.
    """
    print("Simulation Truncated Gaussian (TG)...")
    
    global _TG_CACHE
    if _TG_CACHE is None:
        print("   -> Génération du cache TG...")
        _TG_CACHE = _generate_tg_cache()
    f_mu_func, f_sigma_func = _TG_CACHE
    
    X = np.full((p['n'] + 1, p['M']), np.log(p['S_t'])) 
    v = np.full((p['n'] + 1, p['M']), p['v_t'])
    
    # Constantes Variance (Andersen)
    dt = p['dt']
    exp_kdt = np.exp(-p['kappa'] * dt)
    C_var_1 = (p['xi']**2 * exp_kdt / p['kappa']) * (1 - exp_kdt)
    C_var_2 = (p['theta'] * p['xi']**2 / (2 * p['kappa'])) * (1 - exp_kdt)**2
    
    # Constantes Prix 
    k0_p = -(p['rho'] * p['kappa'] * p['theta'] * dt) / p['xi']
    k1_p = 0.5 * dt * (p['kappa'] * p['rho'] / p['xi'] - 0.5) - p['rho'] / p['xi']
    k2_p = 0.5 * dt * (p['kappa'] * p['rho'] / p['xi'] - 0.5) + p['rho'] / p['xi']
    k3_p = 0.5 * dt * (1 - p['rho']**2)
    k4_p = 0.5 * dt * (1 - p['rho']**2)
    
    # Aléas
    U_V_mat = np.random.uniform(size=(p['n'], p['M']))
    Z_S_mat = np.random.normal(size=(p['n'], p['M']))
    sauts_log = simulate_jumps(p['n'], p['M'], p['dt'], p['lam'], p['mu_z'], p['sigma_z'])
    
    drift_rate_term = (p['r'] - p['correction_drift']) * dt + k0_p

    for i in range(1, p['n'] + 1):
        v_prev = v[i-1]
        
        # Etape Variance  
        m = p['theta'] + (v_prev - p['theta']) * exp_kdt
        s2 = v_prev * C_var_1 + C_var_2

        psi = np.divide(s2, m**2, out=np.zeros_like(m), where=m!=0)
        
        f_mu = f_mu_func(psi)
        f_sigma = f_sigma_func(psi)
        
        mu_vec = f_mu * m
        sigma_vec = f_sigma * np.sqrt(s2)
        
        Z_V = ndtri(U_V_mat[i-1])
        v_next = np.maximum(0, mu_vec + sigma_vec * Z_V)
        v[i] = v_next
        
        # Etape Prix 
        term_sqrt = np.sqrt(k3_p * v_prev + k4_p * v_next)
        
        X[i] = X[i-1] + drift_rate_term + \
               k1_p * v_prev + k2_p * v_next + \
               term_sqrt * Z_S_mat[i-1] + \
               sauts_log[i-1]

    return np.exp(X), v, Z_S_mat, np.sum(sauts_log, axis=0)

# ==============================================================================
# 6. FONCTIONS DE PRICING & RÉDUCTION DE VARIANCE
# ==============================================================================
def price_european_put_mc(S_final, K, r, tau):
    """Pricing standard Monte Carlo."""
    payoffs = np.maximum(K - S_final, 0)
    prices = np.exp(-r * tau) * payoffs
    mean_price = np.mean(prices)
    std_err = np.std(prices) / np.sqrt(len(prices))
    return mean_price, 1.96 * std_err


def black_scholes_put_formula(S_t, K, r, tau, sigma):
    """Formule fermée de Black-Scholes pour le Put."""
    sigma = np.maximum(sigma, 1e-6) 
    
    d1 = (np.log(S_t / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return K * np.exp(-r * tau) * norm.cdf(-d2) - S_t * norm.cdf(-d1)

def price_merton_analytique(p):
    """
    Prix Analytique du modèle de Merton
    Utilisé comme cible pour la variable de contrôle.
    """
    S0 = p['S_t']
    K = p['K']
    r = p['r']
    tau = p['tau']
    lam = p['lam']
    mu_z = p['mu_z']
    sigma_z = p['sigma_z']
    
    # Volatilité constante du proxy (racine de theta)
    sigma_bs = np.sqrt(p['theta']) 
    
    # Compensateur de saut 
    # k_bar = E[e^J] - 1
    k_bar = np.exp(mu_z + 0.5 * sigma_z**2) - 1
    
    price = 0
    lam_tau = lam * tau
    
    # Somme pondérée 
    for n in range(30):
        weight = (np.exp(-lam_tau) * (lam_tau**n)) / math.factorial(n)
        
        if weight < 1e-9: continue
        var_totale = (sigma_bs**2 * tau) + (n * sigma_z**2)
        sigma_n = np.sqrt(var_totale / tau)
        mean_log = np.log(S0) + (r - lam * k_bar - 0.5 * sigma_bs**2) * tau + n * mu_z
        var_log  = sigma_bs**2 * tau + n * sigma_z**2
        d1 = (mean_log - np.log(K) + var_log) / np.sqrt(var_log)
        d2 = d1 - np.sqrt(var_log)
        d2_gen = (mean_log - np.log(K)) / np.sqrt(var_log)
        d1_gen = d2_gen + np.sqrt(var_log)
        
        price_n = np.exp(-r * tau) * (K * norm.cdf(-d2_gen) - np.exp(mean_log + 0.5 * var_log) * norm.cdf(-d1_gen))
        
        price += weight * price_n
        
    return price

def price_bates_conditional(v_paths, p):
    """
    Pricing par Conditionnement
    """
    S0 = p['S_t']
    K = p['K']
    r = p['r']
    tau = p['tau']
    M = p['M']
    lam = p['lam']
    mu_z = p['mu_z']
    sigma_z = p['sigma_z']
    
    # Intégrale de la variance
    dt = p['dt']
    int_v = np.sum(0.5 * (v_paths[:-1, :] + v_paths[1:, :]), axis=0) * dt
    
    # Terme de corrélation 
    v_T = v_paths[-1, :]
    v_0 = v_paths[0, :]
    terme_correl = (p['rho'] / p['xi']) * (v_T - v_0 - p['kappa']*p['theta']*tau + p['kappa']*int_v)
    
    # Variance résiduelle 
    var_ortho = (1 - p['rho']**2) * int_v
    
    # Compensateur de saut
    k_bar = np.exp(mu_z + 0.5 * sigma_z**2) - 1
    
    conditional_prices = np.zeros(M)
    lam_tau = lam * tau
    

    for n in range(30):
        weight = (np.exp(-lam_tau) * (lam_tau**n)) / math.factorial(n)
        if weight < 1e-9: continue
        
        var_totale = var_ortho + (n * sigma_z**2)
        vol_totale = np.sqrt(var_totale) # Écart-type total
        mean_log = np.log(S0) + r*tau - lam*k_bar*tau - 0.5*int_v + terme_correl + n*mu_z
        d2 = (mean_log - np.log(K)) / vol_totale
        d1 = d2 + vol_totale
        
        F_n = np.exp(mean_log + 0.5 * var_totale)
        bs_price = np.exp(-r * tau) * (K * norm.cdf(-d2) - F_n * norm.cdf(-d1))
        conditional_prices += weight * bs_price
        
    return np.mean(conditional_prices), 1.96 * np.std(conditional_prices) / np.sqrt(M)

def price_bates_control_variable(S_final_bates, Z_S_mat, sauts_log_total, p):
    """
    Pricing par Variable de Contrôle (avec proxy du Modèle de Merton).
    """
    price_proxy_exact = price_merton_analytique(p)
    sigma_fixed = np.sqrt(p['theta'])
    W_T_ortho = np.sum(Z_S_mat, axis=0) * np.sqrt(p['dt'])
    
    drift_proxy = (p['r'] - p['correction_drift'] - 0.5 * sigma_fixed**2) * p['tau']
    S_T_proxy = p['S_t'] * np.exp(drift_proxy + sigma_fixed * W_T_ortho + sauts_log_total)
    payoff_proxy = np.exp(-p['r'] * p['tau']) * np.maximum(p['K'] - S_T_proxy, 0)
    payoff_bates = np.exp(-p['r'] * p['tau']) * np.maximum(p['K'] - S_final_bates, 0)
    cov_mat = np.cov(payoff_bates, payoff_proxy)
    var_proxy = cov_mat[1, 1]
    cov_bp = cov_mat[0, 1]
    beta = cov_bp / var_proxy
    payoff_cv = payoff_bates - beta * (payoff_proxy - price_proxy_exact)
    
    return np.mean(payoff_cv), 1.96 * np.std(payoff_cv) / np.sqrt(p['M']), beta



#Formule Quasi-Fermée

def compute_bates_char_func(u, params):
    if np.abs(u) < 1e-9:#condition phi(0) = 1, cf article
        return 1.0
    p = params
    tau = p['T'] - p['t']
    v_t = p['v_t']
    x_t = np.log(p['S_t'])
    i = 1j 
    kappa, theta, xi, rho = p['kappa'], p['theta'], p['xi'], p['rho']
    lam, mu_z, sigma_z = p['lam'], p['mu_z'], p['sigma_z']
    r = p['r']
    k_bar = p['correction_drift'] 
    


    alpha = -0.5 * (u**2 + i * u)
    #beta = rho * xi * i * u - kappa
    beta = kappa - rho*xi*i*u #Forme Stable d'Albrecher et al.
    gamma = 0.5 * (xi**2)
    r_bar = r - k_bar
    phi_Xu = np.exp(i * u * mu_z - 0.5 * (sigma_z**2) * (u**2))
    delta = np.sqrt((beta**2) - 4 * alpha * gamma)
    #g = (-beta - delta) / (-beta + delta)
    g = (beta - delta) / (beta + delta)#Forme Stable d'Albrecher et al.

    #D = ((kappa - rho * xi * i * u - delta) / (xi**2)) * ((1 - np.exp(-delta * tau)) / (1 - g * np.exp(-delta * tau)))
    D = ((beta - delta) / (xi**2)) * ((1 - np.exp(-delta * tau)) / (1 - g * np.exp(-delta * tau)))#Forme Stable d'Albrecher et al.

    #C = i * u * r_bar * tau + lam * tau * (phi_Xu - 1) + (kappa * theta) / (xi**2) * ((-beta - delta) * tau - 2 * np.log((1 - g * np.exp(-delta * tau)) / (1 - g)))
    C = i * u * r_bar * tau + lam * tau * (phi_Xu - 1) + (kappa * theta) / (xi**2) * ((beta - delta) * tau - 2 * np.log((1 - g * np.exp(-delta * tau)) / (1 - g)))#Forme Stable d'Albrecher et al.
    

    phi = np.exp(C + D * v_t + i * u * x_t)
    return phi

def price_bates_QCF(params):
    params = precompute_constants(params)
    K = params['K']
    S0 = params['S_t']
    r = params['r']
    tau = params['T'] - params['t']
    


    def get_phi2(u):#On reste sous la proba risque-neutre
        return compute_bates_char_func(u, params)

    def get_phi1(u):#On est sous la nouvelle mesure actif risqué
        num = compute_bates_char_func(u - 1j, params)
        #denom = compute_bates_char_func(-1j, params).real #Problème de point de singularité
        denom = S0*np.exp(r*tau)                           #Solution : sa forme explicite
        # 2. On normalise
        return num / denom

    # ---------- Définition des intégrandes (Gil-Pelaez)
    def integrand_P2(u):
        if u == 0: return 0.0 
        phi2 = get_phi2(u)
        return np.real(np.exp(-1j * u * np.log(K)) * phi2 / (1j * u))

    def integrand_P1(u):
        if u == 0: return 0.0
        phi1 = get_phi1(u)
        return np.real(np.exp(-1j * u * np.log(K)) * phi1 / (1j * u))

    # -------------Intégration et Prix
    limit = 100.0 
    # Calcul des intégrales
    val_int1, _ = quad(integrand_P1, 0, limit)
    val_int2, _ = quad(integrand_P2, 0, limit)
    
    # Calcul des probabilités 
    P1 = 0.5 + (1 / np.pi) * val_int1
    P2 = 0.5 + (1 / np.pi) * val_int2
    
    put_price = K * np.exp(-r * tau) * (1 - P2) - S0 * (1 - P1)
    
    return put_price, P1, P2




# ==============================================================================
# 7. FONCTIONS POUR ANALYSE DE SENSIBILITÉ 
# ==============================================================================

def simulate_euler_sensitivity(p):
 
    np.random.seed(123) 
    
   
    n_steps = p['n']
    dt = p['tau'] / n_steps 
    
    corr_matrix = np.array([[1.0, p['rho']], [p['rho'], 1.0]])
    L = np.linalg.cholesky(corr_matrix)
    Z_uncorr = np.random.normal(0, 1, size=(2, p['M'], n_steps))
    Z_corr = np.tensordot(L, Z_uncorr, axes=1)
    dW = np.transpose(Z_corr * np.sqrt(dt), (2, 1, 0))
    
    N_sauts = np.random.poisson(p['lam'] * dt, size=(n_steps, p['M']))
    Z_taille = np.random.normal(0, 1, size=(n_steps, p['M']))
    sauts_log = N_sauts * p['mu_z'] + np.sqrt(N_sauts) * p['sigma_z'] * Z_taille

    mu_A = np.exp(p['mu_z'] + 0.5 * p['sigma_z']**2)
    correction_drift = p['lam'] * (mu_A - 1)
    
    S = np.full(p['M'], p['S_t'])
    v = np.full(p['M'], p['v_t'])
    
    
    for i in range(n_steps):
        v_prev = v
        v_pos = np.abs(v_prev)
        
        drift_v = p['kappa'] * (p['theta'] - v_pos) * dt
        diff_v = p['xi'] * np.sqrt(v_pos) * dW[i, :, 1]
        v = np.abs(v_prev + drift_v + diff_v)
        
        drift_S = (p['r'] - correction_drift - 0.5 * v_pos) * dt
        diff_S = np.sqrt(v_pos) * dW[i, :, 0]
        S = S * np.exp(drift_S + diff_S + sauts_log[i])
        
    return S


def simulate_qe_sensitivity(p):
    
    np.random.seed(123) 
    n_steps = p['n']
    dt = p['tau'] / n_steps

    U_V = np.random.uniform(size=(n_steps, p['M']))
    Z_S = np.random.normal(size=(n_steps, p['M']))
    N_sauts = np.random.poisson(p['lam'] * dt, size=(n_steps, p['M']))
    Z_taille = np.random.normal(0, 1, size=(n_steps, p['M']))
    sauts_log = N_sauts * p['mu_z'] + np.sqrt(N_sauts) * p['sigma_z'] * Z_taille

    exp_kdt = np.exp(-p['kappa'] * dt)
    C0 = p['theta'] * (1 - exp_kdt)
    C1 = (p['xi']**2 * exp_kdt / p['kappa']) * (1 - exp_kdt)
    C2 = (p['theta'] * p['xi']**2 / (2 * p['kappa'])) * (1 - exp_kdt)**2
    
    gamma1, gamma2 = 0.5, 0.5
    k0_p = -(p['rho'] * p['kappa'] * p['theta'] * dt) / p['xi']
    k1_p = gamma1 * dt * (p['kappa'] * p['rho'] / p['xi'] - 0.5) - p['rho'] / p['xi']
    k2_p = gamma2 * dt * (p['kappa'] * p['rho'] / p['xi'] - 0.5) + p['rho'] / p['xi']
    k3_p = gamma1 * dt * (1 - p['rho']**2)
    k4_p = gamma2 * dt * (1 - p['rho']**2)
    PSI_CRITIC = 1.5
    
    mu_A = np.exp(p['mu_z'] + 0.5 * p['sigma_z']**2)
    correction_drift = p['lam'] * (mu_A - 1)

    X = np.full(p['M'], np.log(p['S_t'])) 
    v = np.full(p['M'], p['v_t'])
    
    for i in range(n_steps):
        v_prev = v
        m = C0 + v_prev * exp_kdt
        s2 = v_prev * C1 + C2
        psi = s2 / m**2
        
        v_next = np.zeros(p['M'])
        mask_quad = (psi <= PSI_CRITIC)
        mask_exp = ~mask_quad
        
        if np.any(mask_quad):
            psi_q = psi[mask_quad]
            m_q = m[mask_quad]
            u_q = U_V[i, mask_quad]
            inv_psi = 1.0 / psi_q
            b2 = 2 * inv_psi - 1 + np.sqrt(2 * inv_psi * (2 * inv_psi - 1))
            b = np.sqrt(b2)
            a = m_q / (1 + b2)
            z_v = ndtri(u_q)
            v_next[mask_quad] = a * (b + z_v)**2
            
        if np.any(mask_exp):
            psi_e = psi[mask_exp]
            m_e = m[mask_exp]
            u_e = U_V[i, mask_exp]
            p_switch = (psi_e - 1) / (psi_e + 1)
            beta = (1 - p_switch) / m_e
            val_exp = np.where(u_e <= p_switch, 0.0, np.log((1 - p_switch) / (1 - u_e)) / beta)
            v_next[mask_exp] = val_exp
            
        v = v_next
        
        
        drift_rate = (p['r'] - correction_drift) * dt
        term_sqrt = np.sqrt(k3_p * v_prev + k4_p * v_next)
        
  
        X += drift_rate + k0_p + \
             k1_p * v_prev + k2_p * v_next + \
             term_sqrt * Z_S[i] + \
             sauts_log[i]
    

    return np.exp(X)


# ==============================================================================
# 8. REDUCTION DU BIAIS, METHODE DE ROMBERG-RICHARDSON
# ==============================================================================
def price_bates_romberg(p, scheme_func, **kwargs):
    params_h = p.copy()
    result_h = scheme_func(params_h, **kwargs) if 'scheme' in kwargs else scheme_func(params_h)
    
    S_h = result_h[0] 
    price_h, _ = price_european_put_mc(S_h[-1], p['K'], p['r'], p['tau'])
    
    # Estimation avec le pas h/2 
    params_h2 = p.copy()
    params_h2['n'] = p['n'] * 2
    params_h2['dt'] = p['tau'] / params_h2['n']
    
    result_h2 = scheme_func(params_h2, **kwargs) if 'scheme' in kwargs else scheme_func(params_h2)
    S_h2 = result_h2[0]
    
    price_h2, _ = price_european_put_mc(S_h2[-1], p['K'], p['r'], p['tau'])
    price_RR = 2 * price_h2 - price_h
    
    return price_RR, price_h, price_h2