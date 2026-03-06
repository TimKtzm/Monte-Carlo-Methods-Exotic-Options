#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 10 18:10:09 2026

@author: timothee
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd 

import sys
import os
try:
    dossier_projet = os.path.dirname(os.path.abspath(__file__))
except NameError:
    dossier_projet = os.getcwd()
if dossier_projet not in sys.path:
    sys.path.append(dossier_projet)
#sys.path.append("/Users/timothee/Documents/Université Lille/M2/Méthodes de Monte-Carlo/Projet")
import functions_Bates as f 

if __name__ == "__main__":
    np.random.seed(123)
    random.seed(123)
    
    # 1. Chargement des paramètres
    params = f.get_default_params()
    params = f.precompute_constants(params)
    
    print(f"Paramètres: S_t={params['S_t']}, K={params['K']}, T={params['T']}, M={params['M']}")
    print("-" * 60)
    
    # --- 2. Simulations ---
    S_abs, v_abs, _, _ = f.simulate_bates_euler(params, scheme='absorption')
    


    S_ref, v_ref, _, _ = f.simulate_bates_euler(params, scheme='reflection')
    S_qe, v_qe, Z_S_mat, sauts_qe = f.simulate_bates_qe(params)
    S_tg, v_tg, _, _ = f.simulate_bates_tg(params)
    
    # --- 3. Test Martingalité ---
    print("\n" + "="*30 + " 5.1 TEST DE MARTINGALITÉ " + "="*30)
    
    martingale_abs = np.mean(S_abs[-1]) * np.exp(-params['r'] * params['tau'])
    martingale_ref = np.mean(S_ref[-1]) * np.exp(-params['r'] * params['tau'])
    martingale_qe = np.mean(S_qe[-1]) * np.exp(-params['r'] * params['tau'])
    martingale_tg = np.mean(S_tg[-1]) * np.exp(-params['r'] * params['tau'])
    
    print("\n" + "="*30 + " 5.2 RÉDUCTION DE VARIANCE " + "="*30)
    
    # A. Standard-tous les schemas
    price_abs, ci_abs = f.price_european_put_mc(S_abs[-1], params['K'], params['r'], params['tau'])
    price_ref, ci_ref = f.price_european_put_mc(S_ref[-1], params['K'], params['r'], params['tau'])
    price_qe, ci_qe = f.price_european_put_mc(S_qe[-1], params['K'], params['r'], params['tau'])
    price_tg, ci_tg = f.price_european_put_mc(S_tg[-1], params['K'], params['r'], params['tau'])
    price_QCF, p1, p2 = f.price_bates_QCF(params)
    print(f"Prix Théorique (QCF) : {price_QCF:.5f}")

    # B. Calculs du biais relatif de chaque schema
    biais_abs = (price_abs / price_QCF) - 1
    biais_ref = (price_ref / price_QCF) - 1
    biais_qe = (price_qe / price_QCF) - 1
    biais_tg = (price_tg / price_QCF) - 1
    
    # --- 4. Pricing & Réduction de Variance ---
    # A. Conditionnel-base sur qe
    price_cond, ci_cond = f.price_bates_conditional(v_qe, params)
    # B. Contrôle-base sur qe 
    price_cv, ci_cv, beta = f.price_bates_control_variable(S_qe[-1], Z_S_mat, sauts_qe, params)
    
    # Calcul des gains de variance
    var_qe = (ci_qe * np.sqrt(params['M']) / 1.96)**2
    var_cond = (ci_cond * np.sqrt(params['M']) / 1.96)**2
    var_cv = (ci_cv * np.sqrt(params['M']) / 1.96)**2
 

    # --- 5. Réduction du Biais : Romberg-Richardson  ---
    print("\n" + "="*30 + " 5.4 RÉDUCTION DU BIAIS (ROMBERG) " + "="*30)

    params_bias = params.copy()
    params_bias['n_steps_per_year'] = 10 
    params_bias['M'] = 1000000
    params_bias = f.precompute_constants(params_bias)

    price_QCF_bias, _, _ = f.price_bates_QCF(params_bias)

    # Application sur Euler Absorption
    price_RR, p_h, p_h2 = f.price_bates_romberg(params_bias, f.simulate_bates_euler, scheme='reflection')
    
    print(f"Prix Théorique (QCF) : {price_QCF_bias:.6f}")
    print("-" * 40)
    print(f"Estimation h   (n={params_bias['n']})   : {p_h:.6f} (Biais: {p_h - price_QCF_bias:.6f})")
    print(f"Estimation h/2 (n={params_bias['n']*2}) : {p_h2:.6f} (Biais: {p_h2 - price_QCF_bias:.6f})")
    print(f"Estimateur Romberg-Richardson : {price_RR:.6f} (Biais: {price_RR - price_QCF_bias:.6f})")        
  
  
    # --- 6.Résultats Finaux ---
    # --- A. Tableau Récapitulatif du biais ---
    print("\n" + "="*45 + " TABLEAU RÉCAPITULATIF " + "="*45)
    
    print("\n" + "="*30 + " Comparaison des schémas " + "="*30)
    data = {
        'Schéma': ['Euler Absorption', 'Euler Réflexion', 'QE (Andersen)', 'TG (Truncated)'],
        'Martingalité': [martingale_abs, martingale_ref, martingale_qe, martingale_tg],
        'Prix Put': [price_abs, price_ref, price_qe, price_tg],
        'Biais Relatif (%)': [biais_abs*100, biais_ref*100, biais_qe*100, biais_tg*100],
        'IC (demi-largeur)': [ci_abs, ci_ref, ci_qe, ci_tg],
        'Théo inclus ?': []
    }
    
    for px, ci in zip(data['Prix Put'], data['IC (demi-largeur)']):
        if (px - ci) <= price_QCF <= (px + ci):
            data['Théo inclus ?'].append("OUI")
        else:
            data['Théo inclus ?'].append("NON")
    
    df_biais = pd.DataFrame(data)
    pd.set_option('display.float_format', '{:.5f}'.format)
    print(df_biais)    
    
    
    # --- B. Tableau Récapitulatif de la variance ---
    print("\n" + "="*55 + " TABLEAU 5.2 : RÉDUCTION DE VARIANCE " + "="*55)
    
    # 2. Calcul des Gains de variance
    gain_cond = var_qe / var_cond
    gain_cv   = var_qe / var_cv
    
    data_vr = {
        'Méthode': ['Standard (QE)', 'Conditionnement', 'Variable Contrôle'],
        'Prix Put': [price_qe, price_cond, price_cv],
        'IC (demi-largeur)': [ci_qe, ci_cond, ci_cv],
        'Variance Empirique': [var_qe, var_cond, var_cv],
        'Gain de Variance': [1.0, gain_cond, gain_cv]
    }
    df_vr = pd.DataFrame(data_vr)
    
    format_mapping = {
        'Prix Put': '{:.5f}',
        'IC (demi-largeur)': '{:.5f}',
        'Variance Empirique': '{:.2e}',
        'Gain de Variance': 'x {:.1f}'
    }
    
    for key, fmt in format_mapping.items():
        df_vr[key] = df_vr[key].apply(lambda x: fmt.format(x) if isinstance(x, (float, int)) else x)
    
    print(df_vr)    
    
    
    
    
    


# --- 7. Analyse de Sensibilité ---
    print("\n" + "="*30 + " 5.3 ANALYSE DE SENSIBILITÉ " + "="*30)
    print("Comparaison : Euler (Orange) vs QE (Bleu) vs Théorique (Noir)...")

    sim_params = params.copy()
    sim_params['M'] = 50000      
    sim_params['n'] = 200  
    sim_params = f.precompute_constants(sim_params) 
    # Liste des paramètres
    parametres = [
        ('v_t', '$v_0$ (Variance Initiale)', np.linspace(0.01, 0.20, 10)),
        ('theta', '$\\theta$ (Variance Long Terme)', np.linspace(0.01, 0.20, 10)),
        ('kappa', '$\\kappa$ (Retour moyenne)', np.linspace(0.1, 5.0, 10)),
        ('xi', '$\\xi$ (Vol of Vol)', np.linspace(0.05, 1.0, 10)), 
        ('rho', '$\\rho$ (Corrélation)', np.linspace(-0.95, 0.95, 10)),
        ('lam', '$\\lambda$ (Intensité sauts)', np.linspace(0.1, 10, 10)),
        ('mu_z', '$\\mu_z$ (Moyenne sauts)', np.linspace(-0.3, 0.3, 10)),
        ('sigma_z', '$\\sigma_z$ (Volatilité sauts)', np.linspace(0.01, 0.6, 10))
    ]
    
    fig, axes = plt.subplots(4, 2, figsize=(14, 20))
    axes = axes.flatten()
    
    for idx, (name, label, values) in enumerate(parametres):
        prices_euler = []
        prices_qe = []
        prices_theo = []  
        
        for val in values:
            p_loc = sim_params.copy()
            p_loc[name] = val
            
            # --- CALCUL 1 : EULER RÉFLEXION ---
            S_euler = f.simulate_euler_sensitivity(p_loc)
            payoff_e = np.maximum(p_loc['K'] - S_euler, 0)
            prices_euler.append(np.mean(payoff_e) * np.exp(-p_loc['r']*p_loc['tau']))
            
            # --- CALCUL 2 : QE (ANDERSEN) ---
            S_qe_sens = f.simulate_qe_sensitivity(p_loc) 
            payoff_q = np.maximum(p_loc['K'] - S_qe_sens, 0)
            prices_qe.append(np.mean(payoff_q) * np.exp(-p_loc['r']*p_loc['tau']))
            
            # --- CALCUL 3 : THÉORIQUE (QCF) --- 
            pt, _, _ = f.price_bates_QCF(p_loc)
            prices_theo.append(pt)
            
        ax = axes[idx]
        ax.plot(values, prices_euler, 'o--', color='darkorange', label='Euler (Réflexion)', alpha=0.8)
        ax.plot(values, prices_qe, 's-', color='royalblue', label='QE (Andersen)', linewidth=2)
        ax.plot(values, prices_theo, 'k-', label='Théorique (QCF)', linewidth=1.5, alpha=0.7)
        ax.set_title(f"Sensibilité : {label}")
        ax.grid(True, alpha=0.5, linestyle=':')
        if idx == 0:
            ax.legend()
            
        base_val = params[name]
        base_price = np.interp(base_val, values, prices_theo)
        ax.plot(base_val, base_price, 'r+', markersize=12, markeredgewidth=2)

    plt.tight_layout()
    plt.show()
     
     
     
    












































