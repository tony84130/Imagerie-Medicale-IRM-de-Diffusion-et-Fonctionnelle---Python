import os
import subprocess
import sys
import nibabel as nib

def check_file(path):
    if not os.path.exists(path):
        print(f"ERREUR: Manquant -> {path}")
        return False
    return True

def run_command(cmd):
    print(f"RUNNING: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"ERREUR lors de l'exécution : {e}")
        sys.exit(1)

# =============================================================================
# CONFIGURATION
# =============================================================================
# Images fixes (Espace de destination = Diffusion)
fixed_image = "fa.nii.gz"  # La référence géométrique

# Images mobiles (Espace source = Anatomique)
moving_t1 = "t1.nii.gz"
moving_fmri = "fmri_correlation_map_reg.nii.gz" # Celle que vous avez recalée sur le T1 en Q1

# Sorties
output_prefix = "Anat_to_DWI_"
output_t1 = "t1_in_dwi.nii.gz"
output_fmri = "fmri_in_dwi.nii.gz"

# =============================================================================
# 1. VERIFICATIONS
# =============================================================================
print("--- Vérification des fichiers ---")
if not (check_file(fixed_image) and check_file(moving_t1)):
    print("Arrêt : Fichiers requis manquants.")
    sys.exit(1)

fmri_exists = check_file(moving_fmri)
if not fmri_exists:
    print("ATTENTION: La carte fMRI recalée (Q1) est absente.")
    print("On essaiera avec la carte brute 'fmri_correlation_map.nii.gz' si elle existe.")
    moving_fmri = "fmri_correlation_map.nii.gz"
    if check_file(moving_fmri):
        fmri_exists = True

# =============================================================================
# 2. RECALAGE T1 -> DIFFUSION
# =============================================================================
print("\n--- Étape 1 : Calcul du Recalage (T1 -> Diffusion) ---")
# On utilise 'SyN' (déformable) ou 'a' (Affine).
# Pour la diffusion qui a des distorsions EPI, 'SyN' est souvent mieux,
# mais 'Affine' est plus robuste si le contraste est très différent.
# On va utiliser Affine (-t a) pour la rapidité et la robustesse intra-sujet.

cmd_reg = [
    "antsRegistrationSyNQuick.sh",
    "-d", "3",
    "-f", fixed_image,
    "-m", moving_t1,
    "-o", output_prefix,
    "-t", "a"  # Affine (Rigide + Scale/Shear)
]
run_command(cmd_reg)

# Le fichier de transformation généré
transform_mat = output_prefix + "0GenericAffine.mat"

# =============================================================================
# 3. APPLICATION AUX IMAGES
# =============================================================================
print("\n--- Étape 2 : Application de la transformation ---")

# A. Appliquer sur le T1 (Normalement fait par le script Quick, mais on renomme pour clarté)
# Le script Quick a généré "Anat_to_DWI_Warped.nii.gz"
if os.path.exists(output_prefix + "Warped.nii.gz"):
    os.rename(output_prefix + "Warped.nii.gz", output_t1)
    print(f"  -> T1 recalé : {output_t1}")

# B. Appliquer sur la fMRI
if fmri_exists:
    print(f"  -> Application sur la fMRI ({moving_fmri})...")
    cmd_apply = [
        "antsApplyTransforms",
        "-d", "3",
        "-e", "0",              # Scalar
        "-i", moving_fmri,
        "-r", fixed_image,      # On veut la grille de la FA
        "-o", output_fmri,
        "-t", transform_mat,
        "-n", "Linear"
    ]
    run_command(cmd_apply)
    print(f"  -> fMRI recalée : {output_fmri}")

print("\n--- TERMINÉ ---")
print("Ouvrez MI-Brain et chargez :")
print(f"1. {output_t1} (Background)")
print(f"2. {output_fmri} (Overlay, seuil 0.5)")
print(f"3. tractography_deterministic.trk")