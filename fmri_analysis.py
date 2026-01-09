import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr

# 1. Chargement des données
print("Chargement des données...")
fmri_img = nib.load('fmri.nii.gz')
fmri_data = fmri_img.get_fdata() # Dimensions: (X, Y, Z, Time)
affine = fmri_img.affine

# Chargement du régresseur idéal (le modèle de la tâche)
# Le fichier ideal.txt contient un vecteur 85x1 
ideal_time_course = np.loadtxt('ideal.txt')

print(f"Dimensions FMRI : {fmri_data.shape}")
print(f"Dimensions Ideal : {ideal_time_course.shape}")

# 2. Prétraitement : Masquage simple
# On calcule la moyenne sur le temps pour créer un masque
mean_vol = np.mean(fmri_data, axis=3)
# Seuil arbitraire pour isoler le cerveau du fond (ajustable)
mask = mean_vol > np.percentile(mean_vol, 15) 

# 3. Prétraitement : Lissage Spatial (Smoothing)
# On applique un filtre gaussien sur chaque volume temporel
print("Application du lissage spatial...")
sigma = 1.5 # Environ 3.5mm FWHM (sigma = FWHM / 2.355)
fmri_smoothed = np.zeros_like(fmri_data)
for t in range(fmri_data.shape[3]):
    fmri_smoothed[:,:,:,t] = gaussian_filter(fmri_data[:,:,:,t], sigma=sigma)

# 4. Analyse : Calcul de la carte de corrélation
print("Calcul de la corrélation voxel à voxel...")
rows, cols, slices, timepoints = fmri_smoothed.shape
correlation_map = np.zeros((rows, cols, slices))

# Aplatir les données pour itérer plus vite ou utiliser des opérations matricielles
# Ici, boucle explicite simple pour la compréhension
for x in range(rows):
    for y in range(cols):
        for z in range(slices):
            if mask[x, y, z]:
                # Extraction de la série temporelle du voxel
                voxel_time_course = fmri_smoothed[x, y, z, :]
                
                # Detrending simple (retirer la moyenne)
                voxel_time_course = voxel_time_course - np.mean(voxel_time_course)
                regressor = ideal_time_course - np.mean(ideal_time_course)
                
                # Calcul de la corrélation (Pearson)
                # On évite la division par zéro si le signal est plat
                if np.std(voxel_time_course) > 0 and np.std(regressor) > 0:
                    corr, _ = pearsonr(voxel_time_course, regressor)
                    correlation_map[x, y, z] = corr

# 5. Sauvegarde des résultats
# On sauvegarde la carte de corrélation comme une image Nifti
# Cette carte servira pour la segmentation à l'étape 1b [cite: 16]
corr_img = nib.Nifti1Image(correlation_map, affine)
nib.save(corr_img, 'fmri_correlation_map.nii.gz')

print("Terminé. Carte d'activation sauvegardée sous 'fmri_correlation_map.nii.gz'")

# python fmri_analysis.py