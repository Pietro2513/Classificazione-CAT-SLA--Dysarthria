import numpy as np
import matplotlib.pyplot as plt
import librosa.display

def visualizza(percorso_npy):
    # Carica lo spettrogramma
    data = np.load(percorso_npy)
    
    # Crea il grafico
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(data, x_axis='time', y_axis='mel', sr=22050, hop_length=512)
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'Spettrogramma Mel: {percorso_npy.split("/")[-1]}')
    plt.tight_layout()
    plt.show()

# Cambia questo percorso con uno dei file che hai generato!
percorso = 'spettrogrammi/phonationA/CT001_phonationA.npy' 

if __name__ == "__main__":
    visualizza(percorso)