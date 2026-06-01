import pandas as pd

import numpy as np
import matplotlib.pylab as plt
import librosa
import librosa.display
import os
from glob import glob
import soundfile as sf
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

#riproduzione file audio senza doverli scaricare

#y dati grezzi, sr frequenza di campionamento
y,sr=librosa.load('Vocali/phonationA/CT001_phonationA.wav')


#visualizzazione del segnale audio

#plt.figure(figsize=(14,5))
#librosa.display.waveshow(y, sr=sr)
#plt.title('Segnale audio')
#plt.show()


#prova rimozione silenzio e confronto con segnale originale
y_trim=librosa.effects.trim(y, top_db=20) 
#plt.figure(figsize=(14,5))
#librosa.display.waveshow(y[0], sr=sr)
#plt.title('Segnale audio senza silenzio')
#plt.show()


    
#otteniamo le frequenze ad ogni istante di tempo
d=stft = librosa.stft(y_trim[0])
#trasformiamo le frequenze in decibel
to_db=librosa.amplitude_to_db(np.abs(d), ref=np.max)
to_db.shape

#visualizziamo lo spettrogramma
plt.figure(figsize=(14,5))
librosa.display.specshow(to_db, sr=sr, x_axis='time', y_axis='hz')
plt.colorbar(format='%+2.0f dB')
plt.title('Spettrogramma')
#plt.show()


#convertimao lo spettrogramma in quello mel 
mel_spectrogram=librosa.feature.melspectrogram(y=y_trim[0], sr=sr, n_mels=128)
mel_spectrogram_db=librosa.power_to_db(mel_spectrogram, ref=np.max)
plt.figure(figsize=(14,5))
librosa.display.specshow(mel_spectrogram_db, sr=sr, x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title('Spettrogramma Mel')
#plt.show()
    

#rimuoviamo il silenzio da tutti i file audio di tutte le cartelle sotto Vocali
def trim_all_files(path):
    os.makedirs('Vocali_trimmed', exist_ok=True)
    for folder in os.listdir(path):
        folder_path=os.path.join(path,folder)
        if os.path.isdir(folder_path):
            folder_output=os.path.join('Vocali_trimmed',folder)
            for file in os.listdir(folder_path):
                file_path=os.path.join(folder_path,file)
                y,sr=librosa.load(file_path)
                y_trim=librosa.effects.trim(y, top_db=20) 
                output_file=os.path.join(folder_output,file)
                os.makedirs(folder_output, exist_ok=True)
                sf.write(output_file, y_trim[0], sr)


#trim_all_files('Vocali')


#caricamento del modello per l'estrazione dei vettori caratteristici dagli spettrogrammi mel
model=torch.hub.load('harritaylor/torchvggish', 'vggish')
model.eval()

def extract_features(audio):
    with torch.no_grad():
        embedding=model.forward(audio)
    return embedding


vector=extract_features('Vocali_trimmed/phonationA/CT001_phonationA.wav')
print(vector)

#estrazione vettori caratteristici per visualizzarli graficamente
pca=PCA(n_components=2)
embeddings=pca.fit_transform(vector)

plt.figure(figsize=(10,10))
plt.scatter(embeddings[:,0], embeddings[:,1],c=range(len(embeddings)), cmap='viridis',edgecolors='k')
plt.title('Vettori caratteristici estratti dallo spettrogramma mel')


plt.xlabel('Componente 1')
plt.ylabel('Componente 2')

plt.grid(True,alpha=0.3)
plt.show()




