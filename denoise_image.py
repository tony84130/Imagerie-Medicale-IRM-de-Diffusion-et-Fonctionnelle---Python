import nibabel as nib
import numpy as np
import argparse
import os
import SimpleITK as sitk
from dipy.denoise.non_local_means import non_local_means

# Pour le filtrage médian et gaussien, on peut utiliser scipy.ndimage ou SimpleITK
from scipy import ndimage

def normalize_intensities(data, output_range=(0, 255)):
    data = data.astype(np.float32)
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val - min_val == 0:
        return np.zeros_like(data)
    normalized_data = (data - min_val) / (max_val - min_val) * (output_range[1] - output_range[0]) + output_range[0]
    return normalized_data

def estimate_noise_sigma(img_data, noise_roi_coords=None):
    if noise_roi_coords:
        try:
            noise_region = img_data[noise_roi_coords].flatten()
            if noise_region.size == 0:
                print("Avertissement : La ROI de bruit spécifiée est vide. Tentative d'estimation globale du bruit.")
                return np.std(img_data)
            return np.std(noise_region)
        except IndexError as e:
            print(f"Erreur d'indexation pour la ROI de bruit : {e}. Tentative d'estimation globale du bruit.")
            return np.std(img_data)
    else:
        print("Avertissement : Aucune ROI de bruit spécifiée. Estimation globale du bruit (moins précise).")
        return np.std(img_data)

def denoise_image(image_path, output_dir, method, sigma=None, gaussian_sigma=None, median_radius=None, noise_roi_coords=None):
    if not os.path.exists(image_path):
        print(f"Erreur : Le fichier {image_path} n'existe pas.")
        return

    try:
        img_nifti = nib.load(image_path)
        data = img_nifti.get_fdata()
        affine = img_nifti.affine
        header = img_nifti.header
    except Exception as e:
        print(f"Erreur lors du chargement de l'image NIFTI : {e}")
        return

    # Gérer la 4ème dimension si elle existe
    if data.ndim == 4:
        print("Image 4D détectée. Débruitage appliqué sur la première tranche de la 4ème dimension.")
        data_3d = data[:, :, :, 0]
    elif data.ndim == 3:
        data_3d = data
    elif data.ndim == 2:
        print("Image 2D détectée. Conversion en 3D (ajout d'une dimension singleton pour Z).")
        data_3d = data[:, :, np.newaxis]
    else:
        print(f"Format d'image non supporté ({data.ndim}D). Seules les images 2D, 3D ou 4D sont prises en charge.")
        return

    denoised_data = None
    
    # Assurer que le répertoire de sortie existe
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_filename = os.path.join(output_dir, f"denoised_{method}_{os.path.basename(image_path)}")

    print(f"Débruitage de '{os.path.basename(image_path)}' avec la méthode '{method}'...")

    if method == 'nlmeans':
        if sigma is None:
            # Estimer sigma si non fourni
            estimated_sigma = estimate_noise_sigma(data_3d, noise_roi_coords)
            if estimated_sigma == 0:
                print("Avertissement : Sigma de bruit estimé à 0. Utilisation d'une petite valeur par défaut pour éviter l'erreur.")
                sigma = 1e-6
            else:
                sigma = estimated_sigma
            print(f"Sigma utilisé pour NL-Means (estimé) : {sigma:.4f}")
        else:
            print(f"Sigma utilisé pour NL-Means (fourni) : {sigma:.4f}")
            
        denoised_data = non_local_means(data_3d.astype(np.float32), sigma=sigma, mask=None,
                                        patch_radius=1, block_radius=5)
    
    elif method == 'gaussian':
        if gaussian_sigma is None:
            gaussian_sigma = 1.0
            print(f"Attention: 'gaussian_sigma' non spécifié pour le filtre Gaussien. Utilisation de la valeur par défaut: {gaussian_sigma}")
        else:
            print(f"Gaussian sigma utilisé : {gaussian_sigma:.2f}")
        
        #sitk_image = sitk.GetImageFromArray(data_3d.astype(np.float32))
        #denoised_sitk_image = sitk.SmoothingRecursiveGaussian(sitk_image, gaussian_sigma)
        #denoised_data = sitk.GetArrayFromImage(denoised_sitk_image)

        denoised_data = ndimage.gaussian_filter(data_3d.astype(np.float32), sigma=gaussian_sigma)

    elif method == 'median':
        if median_radius is None:
            median_radius = 1 # Valeur par défaut
            print(f"Attention: 'median_radius' non spécifié pour le filtre Médian. Utilisation de la valeur par défaut: {median_radius}")
        else:
            print(f"Median filter radius utilisé : {median_radius}")
        
        kernel_size = tuple([2 * median_radius + 1] * data_3d.ndim)
        denoised_data = ndimage.median_filter(data_3d.astype(np.float32), size=kernel_size)
    
    else:
        print(f"Méthode de débruitage '{method}' non reconnue.")
        return

    if denoised_data is not None:
        denoised_data = denoised_data.astype(data.dtype) if data.dtype in [np.float32, np.float64, np.int16, np.int32] else denoised_data.astype(np.float32)

        # Sauvegarder l'image débruitée
        denoised_nifti = nib.Nifti1Image(denoised_data, affine, header)
        nib.save(denoised_nifti, output_filename)
        print(f"Image débruitée sauvegardée sous : {output_filename}")
    else:
        print("Aucune donnée débruitée générée.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Applique différentes méthodes de débruitage à une image NIFTI.")
    parser.add_argument("image_path", type=str,
                        help="Chemin vers le fichier image NIFTI (.nii ou .nii.gz) à débruiter.")
    parser.add_argument("output_dir", type=str,
                        help="Répertoire où sauvegarder l'image débruitée.")
    parser.add_argument("--method", type=str, default="nlmeans", 
                        choices=["nlmeans", "gaussian", "median", "all"],
                        help="Méthode de débruitage à utiliser: 'nlmeans', 'gaussian', 'median', ou 'all' pour toutes.")
    parser.add_argument("--sigma", type=float,
                        help="Paramètre Sigma (estimation du bruit) pour NL-Means. Si non fourni, sera estimé.")
    parser.add_argument("--gaussian_sigma", type=float, default=1.0,
                        help="Écart-type pour le filtre Gaussien (diffusion isotrope).")
    parser.add_argument("--median_radius", type=int, default=1,
                        help="Rayon du voisinage pour le filtre Médian.")
    parser.add_argument("--noise_roi", nargs=6, type=int,
                        help="Coordonnées de la ROI de bruit (x_start x_end y_start y_end z_start z_end) "
                             "pour une estimation plus précise de sigma. Ex: 0 5 0 5 0 5")

    args = parser.parse_args()

    # Convertir les arguments de la ROI en un tuple de slices si fournis
    noise_roi_coords = None
    if args.noise_roi:
        if len(args.noise_roi) == 6:
            noise_roi_coords = (
                slice(args.noise_roi[0], args.noise_roi[1]), # dim0 (ex: X/Sagittal)
                slice(args.noise_roi[2], args.noise_roi[3]), # dim1 (ex: Y/Coronal)
                slice(args.noise_roi[4], args.noise_roi[5])  # dim2 (ex: Z/Axial)
            )
            print(f"ROI de bruit spécifiée: {noise_roi_coords}")
        else:
            print("Erreur: --noise_roi nécessite 6 arguments (x_start x_end y_start y_end z_start z_end).")
            exit()

    # Créer le répertoire de sortie si nécessaire
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"Répertoire de sortie créé : {args.output_dir}")

    methods_to_run = []
    if args.method == 'all':
        methods_to_run = ['nlmeans', 'gaussian', 'median']
    else:
        methods_to_run = [args.method]

    for m in methods_to_run:
        print(f"\n--- Exécution du débruitage avec la méthode : {m} ---")
        if m == 'nlmeans':
            denoise_image(args.image_path, args.output_dir, m, sigma=args.sigma, noise_roi_coords=noise_roi_coords)
        elif m == 'gaussian':
            denoise_image(args.image_path, args.output_dir, m, gaussian_sigma=args.gaussian_sigma)
        elif m == 'median':
            denoise_image(args.image_path, args.output_dir, m, median_radius=args.median_radius)
        
    print("\nProcessus de débruitage terminé.")


# Commandes terminal 
# python denoise_image.py dmri.nii.gz resultats_debruitage --method all
