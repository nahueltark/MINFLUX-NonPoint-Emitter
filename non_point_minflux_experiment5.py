# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 15:57:04 2025

@author: Nahuel
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import tools_simulations as tools

# Parámetros de la simulación
SBR = 20  # Signal-to-background ratio
L = 100 # Diámetro de los centros de los haces (nm)
Ntotal = 500  # Número total de fotones
samples = 250
rCM_nm = np.array([20, 0, 0])  # Posición del emisor en nm
size_nm = 512  # Tamaño del campo de visión (FOV) en nm
step_nm = 1  # Resolución del FOV en nm por paso

# Definir geometría del patrón de excitación
d = 'triangleCenter'  # Puedes cambiarlo a 'triangle', 'hexagon', etc.

# Generar patrones de excitación
pos_nm, K, h = tools.beams(L, d)  
Ns = int(Ntotal * SBR / (SBR + 1))  # Fotones detectados
Nb = int(Ntotal / (SBR + 1))
size = int(size_nm / step_nm)  # Número de puntos de la malla

# Definir planos centrales para visualización
x_plane = y_plane = z_plane = size // 2  

# Simular PSFs
PSFs = np.array([tools.psf(pos_nm[i], size_nm, step_nm, np.zeros(3), d, Zratio=1) for i in range(K)])
PSFs_2D = PSFs[:, :, :, size // 2]  
# np.save(f'PSFs_pount_L{L}nm512x512.npy', PSFs_2D)
# sys.exit()

# Lista de radios de vesícula a evaluar
vesicle_radii = [15]

for vesicle_radius in vesicle_radii:
    print(f"Calculando para vesicle_radius = {vesicle_radius} nm")

    radius_px = int(vesicle_radius / step_nm)  # Convertir radio de nm a píxeles
    PSFs_weighted = np.zeros_like(PSFs[:, :, :, z_plane])  # Inicializar matriz de PSFs ponderadas

    # Crear máscara 2D de pesos
    X, Y = np.ogrid[:size, :size]
    for k in range(K):
        print(f"K = {k}")
        for i in range(size):
            print(i)
            for j in range(size):
                # Máscara de pesos basada en la distancia
                weights = np.sqrt(np.maximum(radius_px**2 - (X - i)**2 - (Y - j)**2, 0))
                mask_2D = weights > 0
                sum_weights = np.sum(weights[mask_2D])
                if sum_weights > 0:  # Evitar división por cero
                    PSFs_weighted[k, i, j] = np.sum(PSFs_2D[k, :, :] * weights) / sum_weights

    # Guardar archivos con los resultados
    # np.save(f'PSFs_pount_L{L}nm.npy', PSFs_2D)
    np.save(f'PSFs_weighted_R{vesicle_radius}nm_L{L}nm512x512.npy', PSFs_weighted)



#==============================================================================
# Eemision en un area dada por la proyección de la esfera
# rCM_nm = np.array([20, 0])  # position of the CM emmiter molecule in nm
λ = np.zeros((K))
p = np.zeros((K,Ns))
photons = np.zeros(K)


#==============================================================================

sbr_point = SBR * np.sum(PSFs[:, :, :, z_plane], axis=0)/(np.sum(PSFs[:, :, :, z_plane], axis=0)[int(size/2), int(size/2)])
sbr_pud   = SBR * np.sum(PSFs_weighted, axis=0)/(np.sum(PSFs_weighted, axis=0)[int(size/2), int(size/2)])


prob = (sbr_point / (sbr_point + 1)) * PSFs[:, :, :, z_plane] / np.sum(PSFs[:, :, :, z_plane],axis=0) + (1 / (sbr_point + 1)) * (1 / K)
logP = np.log(prob)
prob_weighted = (sbr_pud / (sbr_pud + 1)) * PSFs_weighted / np.sum(PSFs_weighted,axis=0) + (1 / (sbr_pud + 1)) * (1 / K)
logP_weighted = np.log(prob_weighted)


# Inicializar listas para almacenar las posiciones estimadas y reales
rCM_nm_list = []
r0_est_nm_point_list = []
r0_est_nm_weighted_list = []
r0 = tools.spaceToIndex(rCM_nm, size_nm, step_nm)

for k in range(K):
    λ[k] = np.array([PSFs_weighted[k, x, y] for x, y, in r0[:,:2]])
normλ = np.sum(λ,axis=0)
# normλ[normλ == 0] = 1
p = λ / normλ


for m in range(samples):
    print(m)
    photons = n_array = np.zeros(4)
    
    for n in range(Ns):
        photons += np.random.multinomial(1, p)  # Sumar en cada iteración
    # Agrego el background
    n_array = photons + np.random.multinomial(Nb, np.zeros(K) + 1/K)
    
    r0_est_weighted, likelihood_weighted = tools.pos_MINFLUX(n_array, logP_weighted, K=K, size=size, prior=None, L=L)
    r0_est_weighted = np.append(r0_est_weighted, z_plane)
    r0_est_nm_weighted = tools.indexToSpace(r0_est_weighted, size_nm, step_nm)
    
    r0_est_point, likelihood_point = tools.pos_MINFLUX(n_array, logP, K=K, size=size, prior=None, L=L)
    r0_est_point = np.append(r0_est_point, z_plane)
    r0_est_nm_point = tools.indexToSpace(r0_est_point, size_nm, step_nm)

    # Guardar en listas
    rCM_nm_list.append(rCM_nm)  # La posición del centro de masa siempre es la misma
    r0_est_nm_point_list.append(r0_est_nm_point)  
    r0_est_nm_weighted_list.append(r0_est_nm_weighted)


#==============================================================================

# Graficar la función likelihood en el plano XY
plt.figure(figsize=(6, 6))
plt.imshow(likelihood_weighted.transpose(), extent=[(-size_nm)//2, (size_nm)//2, (-size_nm)//2, (size_nm)//2], origin='lower', cmap='viridis')
plt.xlabel('x (nm)')
plt.ylabel('y (nm)')
plt.grid(visible=True, linestyle='--', alpha=0.5)
plt.title('$Likelihood$')

# Dibujar el círculo
circle = plt.Circle((0, 0), L / 2, color='black', fill=False, linestyle='dashed', linewidth=1)
plt.gca().add_patch(circle)

# Convertir listas en arrays para mejor manejo
r0_est_nm_weighted_array = np.array(r0_est_nm_weighted_list)  # (samples, 3)
r0_est_nm_point_array = np.array(r0_est_nm_point_list)  # (samples, 3)

# Graficar todas las posiciones estimadas (solo coordenadas X e Y)
plt.scatter(r0_est_nm_point_array[:, 0], r0_est_nm_point_array[:, 1], 
            color='blue', marker='x', s=50, alpha=0.6, label='Estimación puntual')
plt.scatter(r0_est_nm_weighted_array[:, 0], r0_est_nm_weighted_array[:, 1], 
            color='red', marker='x', s=50, alpha=0.6, label='Estimación no puntual')
plt.legend()
plt.show()

#==============================================================================

# # Graficar la función likelihood en el plano XY
# plt.figure(figsize=(6, 6))
# plt.imshow(likelihood_weighted.transpose(), extent=[(-size_nm)//2, (size_nm)//2, (-size_nm)//2, (size_nm)//2], origin='lower', cmap='viridis')
# plt.xlabel('x (nm)')
# plt.ylabel('y (nm)')
# plt.grid(visible=True, linestyle='--', alpha=0.5)
# # plt.colorbar(label='$Likelihood$')
# plt.title('$Likelihood$')
# # Dibujar el círculo
# circle = plt.Circle((0, 0), L / 2, color='black', fill=False, linestyle='dashed', linewidth=1)
# plt.gca().add_patch(circle)
# # Agregar una marca en la posición estimada r0_est_nm (solo en X e Y)
# plt.scatter(r0_est_nm_weighted[0], r0_est_nm_weighted[1], color='red', marker='x', s=100, label='Posición estimada no punt')
# plt.scatter(r0_est_nm_point[0], r0_est_nm_point[1], color='blue', marker='x', s=100, label='Posición estimada puntual')
# plt.show()


#==============================================================================

# CRB = tools.crb_minflux(K, PSFs_weighted, SBR, step_nm, size_nm, Ntotal, method='1')

# vmin=0
# vmax=10
# # Graficar la función CRB en el plano XY
# plt.figure(figsize=(6, 6))
# plt.imshow(CRB.transpose(), extent=[(-size_nm)//2, (size_nm)//2, (-size_nm)//2, (size_nm)//2], origin='lower', cmap='viridis',vmin=vmin, vmax=vmax)
# plt.colorbar(label='$\sigma_{CRB}$ (nm)')
# plt.xlabel('x (nm)')
# plt.ylabel('y (nm)')
# plt.grid(visible=True, linestyle='--', alpha=0.5)
# # Dibujar el círculo
# circle = plt.Circle((0, 0), L / 2, color='black', fill=False, linestyle='dashed', linewidth=1)
# plt.gca().add_patch(circle)
# plt.show()


# #==============================================================================

# filename = f"estimaciones_minflux_R{vesicle_radius}nm_L{L}nm.npz"
# np.savez(filename,  
#           rCM_nm_list=rCM_nm_list, 
#           r0_est_nm_point_list=r0_est_nm_point_list, 
#           r0_est_nm_weighted_list=r0_est_nm_weighted_list)
