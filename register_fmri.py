import nibabel as nib
import numpy as np
import os
import subprocess
import sys

def compute_mean_fmri(fmri_path, output_mean_path):
    """
    Génère une image moyenne à partir de la fMRI 4D.
    Nécessaire car on ne peut pas bien recaler une carte de corrélation (trop vide).
    On recale l'anatomie moyenne de la fMRI vers le T1.
    """
    print(f"--- Création de l'image moyenne pour : {fmri_path} ---")
    
    if not os.path.exists(fmri_path):
        print(f"Erreur : Le fichier {fmri_path} est introuvable.")
        sys.exit(1)

    img = nib.load(fmri_path)
    data = img.get_fdata()

    # Calcul de la moyenne sur l'axe temporel (axis=3)
    mean_data = np.mean(data, axis=3)

    # Sauvegarde
    mean_img = nib.Nifti1Image(mean_data, img.affine, img.header)
    nib.save(mean_img, output_mean_path)
    print(f"  -> Image moyenne sauvegardée : {output_mean_path}")

def run_ants_registration(fixed_path, moving_path, output_prefix):
    """
    Lance antsRegistrationSyNQuick.sh pour calculer la transformation.
    Type de transfo : 'a' (Rigide + Affine) - suffisant pour intra-sujet.
    """
    print("\n--- Lancement du Recalage (ANTs) ---")
    print(f"  Fixe (Reference) : {fixed_path}")
    print(f"  Mobile (Source)  : {moving_path}")
    
    cmd = [
        "antsRegistrationSyNQuick.sh",
        "-d", "3",                # Dimension
        "-f", fixed_path,         # Image Fixe (T1)
        "-m", moving_path,        # Image Mobile (fMRI Moyenne)
        "-o", output_prefix,      # Préfixe de sortie
        "-t", "a"                 # Type : Affine (suffisant pour même patient)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("  -> Recalage calculé avec succès.")
    except subprocess.CalledProcessError as e:
        print(f"Erreur lors de l'exécution de ANTs : {e}")
        print("Assurez-vous que antsRegistrationSyNQuick.sh est dans votre PATH.")
        sys.exit(1)

def apply_transform_to_map(map_path, ref_path, transform_matrix, output_path):
    """
    Applique la matrice de transformation calculée (sur la moyenne) 
    à la carte de corrélation statistique.
    """
    print(f"\n--- Application de la transformation sur la carte : {map_path} ---")
    
    cmd = [
        "antsApplyTransforms",
        "-d", "3",
        "-e", "0",                  # Scalar image type
        "-i", map_path,             # Input: Carte de corrélation
        "-r", ref_path,             # Reference: T1 (pour la grille/résolution)
        "-o", output_path,          # Output
        "-t", transform_matrix,     # La matrice calculée précédemment
        "-n", "Linear"              # Interpolation Linéaire (ok pour carte continue)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"  -> Carte recalée générée : {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"Erreur lors de l'application de la transfo : {e}")

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # Fichiers d'entrée
    f_fmri = "fmri.nii.gz"
    f_t1 = "t1.nii.gz"
    f_corr_map = "fmri_correlation_map.nii.gz"
    
    # Fichiers intermédiaires et de sortie
    f_mean_fmri = "fmri_mean.nii.gz"
    prefix_ants = "fMRI_to_T1_"
    f_corr_map_reg = "fmri_correlation_map_reg.nii.gz"
    
    # 1. Créer la moyenne fMRI (intermédiaire de recalage)
    compute_mean_fmri(f_fmri, f_mean_fmri)
    
    # 2. Calculer la transformation (fMRI Mean -> T1)
    # Cela va générer un fichier fMRI_to_T1_0GenericAffine.mat
    run_ants_registration(f_t1, f_mean_fmri, prefix_ants)
    
    # 3. Appliquer cette transformation à la carte de corrélation
    # Le fichier de matrice généré par ANTs se termine par '0GenericAffine.mat'
    transform_file = prefix_ants + "0GenericAffine.mat"
    
    if os.path.exists(transform_file):
        apply_transform_to_map(f_corr_map, f_t1, transform_file, f_corr_map_reg)
        print("\nTerminé ! Chargez 'fmri_correlation_map_reg.nii.gz' dans MI-Brain sur le T1.")
    else:
        print(f"\nErreur : Le fichier de transformation {transform_file} n'a pas été trouvé.")