import numpy as np
import nibabel as nib
import os
import logging

# Désactiver les warnings de division par zéro (on les gère manuellement)
np.seterr(divide='ignore', invalid='ignore')

from dipy.io.image import load_nifti, save_nifti
from dipy.segment.mask import median_otsu
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_trk

# =============================================================================
# FONCTIONS D'IMPLEMENTATION MANUELLE (ROBUSTIFIÉES)
# =============================================================================

def fit_tensor_ols(data, bvals, bvecs, mask):
    """
    Estimation manuelle du tenseur par OLS avec nettoyage des NaNs/Infs.
    """
    print("  -> Estimation mathématique OLS en cours...")
    
    # 1. Séparation b0 et diffusion
    b0_idx = bvals < 10
    dwi_idx = ~b0_idx
    
    # Calcul du S0 moyen
    S0 = np.mean(data[..., b0_idx], axis=-1)
    # Protection critique : Remplacer 0 par un epsilon pour éviter division par zéro
    S0[S0 <= 0] = 1e-6 
    
    # Préparation du signal Y : ln(S / S0)
    S_dwi = data[..., dwi_idx]
    S_dwi[S_dwi <= 0] = 1e-6 # Protection log(0)
    
    # Calcul du ratio avec protection
    ratio = S_dwi / S0[..., None]
    ratio[ratio <= 0] = 1e-6 # Double sécurité
    
    Y = np.log(ratio)
    
    # Nettoyage des NaNs/Infs générés par le log
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    
    # 2. Construction de la Matrice de Design X
    b_dwi = bvals[dwi_idx]
    g_dwi = bvecs[dwi_idx]
    N = len(b_dwi)
    X = np.zeros((N, 6))
    
    for i in range(N):
        b = b_dwi[i]
        gx, gy, gz = g_dwi[i]
        X[i, :] = -b * np.array([gx**2, 2*gx*gy, 2*gx*gz, gy**2, 2*gy*gz, gz**2])
        
    # 3. Résolution OLS
    mask_bool = mask.astype(bool)
    Y_masked = Y[mask_bool, :] 
    
    X_pinv = np.linalg.pinv(X)
    D_coeffs_masked = np.dot(Y_masked, X_pinv.T)
    
    # Reconstruire le volume 4D
    D_vol = np.zeros(data.shape[:3] + (6,), dtype=np.float32)
    D_vol[mask_bool, :] = D_coeffs_masked
    
    # Nettoyage final du volume de tenseurs
    D_vol = np.nan_to_num(D_vol, nan=0.0, posinf=0.0, neginf=0.0)
    
    return D_vol

def compute_metrics_and_evecs(tensor_vol, mask):
    """
    Calcule manuellement les métriques avec gestion des erreurs d'algèbre linéaire.
    """
    print("  -> Décomposition en valeurs propres (avec gestion d'erreurs)...")
    dims = tensor_vol.shape[:3]
    FA = np.zeros(dims, dtype=np.float32)
    ADC = np.zeros(dims, dtype=np.float32)
    RGB = np.zeros(dims + (3,), dtype=np.float32)
    principal_evecs = np.zeros(dims + (3,), dtype=np.float32)
    
    mask_indices = np.where(mask)
    num_voxels = len(mask_indices[0])
    
    # Boucle sur les voxels du masque
    for i in range(num_voxels):
        x, y, z = mask_indices[0][i], mask_indices[1][i], mask_indices[2][i]
        
        c = tensor_vol[x, y, z]
        
        # Vérification si le tenseur est vide ou corrompu
        if np.all(c == 0) or not np.all(np.isfinite(c)):
            continue

        # Matrice symétrique
        D_mat = np.array([
            [c[0], c[1], c[2]],
            [c[1], c[3], c[4]],
            [c[2], c[4], c[5]]
        ])
        
        try:
            # eigh est plus stable pour les matrices symétriques
            evals, evecs = np.linalg.eigh(D_mat)
        except np.linalg.LinAlgError:
            # Si la décomposition échoue pour ce voxel, on passe au suivant
            continue
        
        # Trier décroissant
        idx = evals.argsort()[::-1]
        evals = evals[idx]
        evecs = evecs[:, idx]
        
        # Éviter les valeurs propres négatives (physiquement impossible en diffusion simple)
        evals[evals < 0] = 0
        
        # --- ADC ---
        md = np.mean(evals)
        ADC[x, y, z] = md
        
        # --- FA ---
        if md > 0:
            num = np.sqrt((evals[0]-md)**2 + (evals[1]-md)**2 + (evals[2]-md)**2)
            den = np.sqrt(evals[0]**2 + evals[1]**2 + evals[2]**2)
            if den > 0:
                fa = np.sqrt(1.5) * (num / den)
                FA[x, y, z] = np.clip(fa, 0, 1)
        
        # --- V1 & RGB ---
        v1 = evecs[:, 0]
        principal_evecs[x, y, z] = v1
        RGB[x, y, z] = FA[x, y, z] * np.abs(v1)

    return FA, ADC, RGB, principal_evecs

def manual_tracking(seeds, fa_map, evecs_map, affine, step_size=0.5, fa_thresh=0.2):
    """
    Tractographie simple (Euler)
    """
    print(f"  -> Lancement du tracking manuel sur {len(seeds)} graines...")
    streamlines = []
    inv_affine = np.linalg.inv(affine)
    dims = fa_map.shape
    min_cos = np.cos(np.deg2rad(60)) # Angle max 60 deg
    
    for seed in seeds:
        seed_vox = nib.affines.apply_affine(inv_affine, seed)
        
        for direction_sign in [1, -1]:
            pts = [seed]
            curr_pos_mm = seed
            curr_pos_vox = seed_vox
            prev_dir = None
            
            # Limite de sécurité (ex: 400 pas = 200mm)
            for _ in range(400):
                ix, iy, iz = int(round(curr_pos_vox[0])), int(round(curr_pos_vox[1])), int(round(curr_pos_vox[2]))
                
                # Vérifications limites et FA
                if not (0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]): break
                if fa_map[ix, iy, iz] < fa_thresh: break
                
                # Direction
                direction = evecs_map[ix, iy, iz].copy()
                if np.all(direction == 0): break # Pas de direction définie
                
                if prev_dir is None:
                    direction *= direction_sign
                else:
                    if np.dot(direction, prev_dir) < 0: direction = -direction
                    if np.dot(direction, prev_dir) < min_cos: break
                
                # Avancer
                new_pos_mm = curr_pos_mm + step_size * direction
                new_pos_vox = nib.affines.apply_affine(inv_affine, new_pos_mm)
                
                pts.append(new_pos_mm)
                curr_pos_mm = new_pos_mm
                curr_pos_vox = new_pos_vox
                prev_dir = direction
            
            if len(pts) > 1:
                streamlines.append(np.array(pts))

    return streamlines

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("--- Étape 1 : Chargement des données ---")
    if not os.path.exists('dmri.nii.gz'):
        print("ERREUR: dmri.nii.gz introuvable.")
        exit()

    data, affine = load_nifti('dmri.nii.gz')
    grad_data = np.loadtxt('gradient_directions_b-values.txt')
    bvecs = grad_data[:, 0:3]
    bvals = grad_data[:, 3]

    print("--- Étape 2 : Génération du masque (Otsu) ---")
    maskdata, mask = median_otsu(data, vol_idx=[0], median_radius=3, numpass=1)
    save_nifti('brain_mask.nii.gz', mask.astype(np.uint8), affine)

    print("--- Étape 3 : Estimation des Tenseurs (Code Manuel) ---")
    tensors_vol = fit_tensor_ols(data, bvals, bvecs, mask)
    save_nifti('tensors.nii.gz', tensors_vol.astype(np.float32), affine)

    print("--- Étape 4 : Calcul des métriques (Code Manuel) ---")
    FA, ADC, RGB, EVECS = compute_metrics_and_evecs(tensors_vol, mask)
    save_nifti('fa.nii.gz', FA.astype(np.float32), affine)
    save_nifti('adc.nii.gz', ADC.astype(np.float32), affine)
    save_nifti('rgb_fa.nii.gz', RGB, affine)

    print("--- Étape 5 : Tractographie Déterministe (Code Manuel) ---")
    whm_indices = np.where((FA > 0.2) & (mask > 0))
    seeds = []
    # Sous-échantillonnage (1 graine tous les 2 voxels) pour rapidité
    step_seed = 2 
    for i in range(0, len(whm_indices[0]), step_seed):
        vx, vy, vz = whm_indices[0][i], whm_indices[1][i], whm_indices[2][i]
        pt_mm = nib.affines.apply_affine(affine, [vx, vy, vz])
        seeds.append(pt_mm)
    
    streamlines = manual_tracking(seeds, FA, EVECS, affine)
    print(f"  -> Fibres générées : {len(streamlines)}")

    print("--- Étape 6 : Sauvegarde .trk ---")
    sft = StatefulTractogram(streamlines, 'dmri.nii.gz', Space.RASMM)
    save_trk(sft, "tractography_deterministic.trk", bbox_valid_check=False)

    print("Terminé ! Analyse dMRI complète.")