import os
import librosa
import numpy as np
from pathlib import Path

CARTELLA_AUDIO_PULITI = 'code\Vocali_trimmed' 
CARTELLA_OUTPUT_NPY = 'spettrogrammi'

# Parametri tecnici
N_MELS = 128
SR = 22050 

def genera_spettrogrammi():
    # Crea la cartella di output se non esiste
    Path(CARTELLA_OUTPUT_NPY).mkdir(parents=True, exist_ok=True)
    
    count = 0
    print(f"--- Inizio elaborazione dalla cartella: {CARTELLA_AUDIO_PULITI} ---")

    # Scansiona tutte le cartelle e sottocartelle
    for root, dirs, files in os.walk(CARTELLA_AUDIO_PULITI):
        for file in files:
            if file.endswith('.wav'):
                # Percorso completo del file audio
                path_audio = os.path.join(root, file)
                
                # Creiamo lo stesso percorso nella cartella di output
                rel_path = os.path.relpath(root, CARTELLA_AUDIO_PULITI)
                target_dir = os.path.join(CARTELLA_OUTPUT_NPY, rel_path)
                Path(target_dir).mkdir(parents=True, exist_ok=True)
                
                # Nome del file finale (.npy invece di .wav)
                nome_npy = file.replace('.wav', '.npy')
                path_salvataggio = os.path.join(target_dir, nome_npy)

                try:
                    # Caricamento e conversione
                    y, sr = librosa.load(path_audio, sr=SR)
                    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
                    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
                    
                    # Salvataggio
                    np.save(path_salvataggio, mel_db)
                    
                    print(f"[OK] Creato: {path_salvataggio}")
                    count += 1
                except Exception as e:
                    print(f"[ERRORE] Su {file}: {e}")

    print(f"\n--- Finito! Processati {count} file. ---")
    print(f"Controlla ora la cartella: {os.path.abspath(CARTELLA_OUTPUT_NPY)}")

if __name__ == "__main__":
    genera_spettrogrammi()