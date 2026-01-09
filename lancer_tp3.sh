#!/bin/bash

# ==============================================================================
# Script d'automatisation du TP3 - Fusion IRM de diffusion et fonctionnelle
# Auteur : Tony Besse
# ==============================================================================

# Arrêter le script si une commande échoue
set -e

echo "========================================================"
echo "  Lancement du pipeline complet pour le TP3"
echo "========================================================"
echo ""

# ---------------------------------------------------------
# QUESTION 1 : IRM Fonctionnelle
# ---------------------------------------------------------
echo "--- [1/4] Lancement Question 1 : Analyse fMRI ---"
if [ -f "fmri_analysis.py" ]; then
    python fmri_analysis.py
    echo "OK : Carte d'activation fMRI générée."
else
    echo "ERREUR : Le script fmri_analysis.py est introuvable."
    exit 1
fi
echo ""

# ---------------------------------------------------------
# QUESTION 2 : IRM de Diffusion (Tenseurs & Tracto)
# ---------------------------------------------------------
echo "--- [2/4] Lancement Question 2 : Traitement dMRI ---"
# Note: Ce script gère l'estimation OLS, les métriques (FA/ADC) et la tractographie
if [ -f "dmri_processing.py" ]; then
    python dmri_processing.py
    echo "OK : Tenseurs, métriques et tractographie générés."
else
    echo "ERREUR : Le script dmri_processing.py est introuvable."
    exit 1
fi
echo ""

# ---------------------------------------------------------
# PRÉ-RECALAGE : fMRI -> T1 (Pour Q1b/Q1c précis)
# ---------------------------------------------------------
echo "--- [3/4] Lancement Pré-Recalage : fMRI vers T1 (ANTs) ---"
# Cette étape aligne la fMRI sur l'anatomique pour faciliter la segmentation des ROIs
if [ -f "register_fmri.py" ]; then
    python register_fmri.py
    echo "OK : Carte fMRI recalée sur l'anatomie T1."
else
    echo "ERREUR : Le script register_fmri.py est introuvable."
    exit 1
fi
echo ""

# ---------------------------------------------------------
# QUESTION 3 : FUSION (Tout vers l'espace Diffusion)
# ---------------------------------------------------------
echo "--- [4/4] Lancement Question 3 : Fusion Multimodale ---"
# Cette étape aligne T1 et fMRI vers l'espace de la tractographie (dMRI)
if [ -f "fusion_processing.py" ]; then
    python fusion_processing.py
    echo "OK : Fusion terminée. Fichiers prêts pour MI-Brain."
else
    echo "ERREUR : Le script fusion_processing.py est introuvable."
    exit 1
fi
echo ""

# ---------------------------------------------------------
# FIN
# ---------------------------------------------------------
echo "========================================================"
echo "  Pipeline terminé avec succès !"
echo "========================================================"
echo "Fichiers à charger dans MI-Brain :"
echo "  1. Background : t1_in_dwi.nii.gz"
echo "  2. Overlay    : fmri_in_dwi.nii.gz (Seuil ~0.5, Palette Jet)"
echo "  3. Fibres     : tractography_deterministic.trk"
echo "========================================================"