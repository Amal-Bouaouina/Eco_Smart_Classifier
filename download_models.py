import os
import zipfile
import requests

FILE_ID = "1AiaU5_af9fnNZER2N9CyMItH_q8cxocu"
ZIP_PATH = "model_files.zip"

if not os.path.exists("data/processed/scaler.pkl"):
    print("Téléchargement des modèles depuis Google Drive...")
    
    # URL de téléchargement direct
    url = f"https://drive.usercontent.google.com/download?id={FILE_ID}&confirm=t"
    
    # Télécharger le fichier
    response = requests.get(url, stream=True, allow_redirects=True)
    
    # Sauvegarder le fichier
    with open(ZIP_PATH, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    
    # Vérifier que le fichier a été téléchargé
    if os.path.exists(ZIP_PATH) and os.path.getsize(ZIP_PATH) > 1000000:
        print(f"Fichier téléchargé: {os.path.getsize(ZIP_PATH)} bytes")
        print("Extraction du fichier ZIP...")
        
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(".")
        
        print("Modèles téléchargés avec succès.")
        os.remove(ZIP_PATH)
    else:
        print(f"Erreur: Fichier non téléchargé correctement. Taille: {os.path.getsize(ZIP_PATH) if os.path.exists(ZIP_PATH) else 0}")
        exit(1)
else:
    print("Modèles déjà présents.")