import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def main():
    #definizione estrazione dati (label e audio grezzo)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Inizializzazione del dataset reale per recuperare gli id e le etichette (sani vs malati) per il bilanciamento dello split
    dataset = pd.read_excel('dataset/VOC-ALS.xlsx')

    print(dataset.head())  # Controllo rapido dei dati


    # Genera un nuovo dataset semplificato con ID paziente, ProgressionRate e Condizione (sano/malato)
    
    # Rinomina le colonne usando la prima riga come header
    dataset.columns = dataset.iloc[0]
    dataset = dataset.iloc[1:].reset_index(drop=True)
    
    # Seleziona solo le colonne di interesse: ID e ProgressionRate
    patient_status = dataset[['ID', ' ProgressionRate ']].copy()
    patient_status.columns = ['ID', 'ProgressionRate']
    
    # Converti ProgressionRate a numerico (sostituisce '-' con NaN)
    patient_status['ProgressionRate'] = pd.to_numeric(patient_status['ProgressionRate'], errors='coerce')
    
    # Crea colonna 'Condizione': 0 = Sano (ProgressionRate = 0 o NaN), 1 = Malato (ProgressionRate > 0)
    patient_status['Condizione'] = patient_status['ProgressionRate'].apply(
        lambda x: 0 if (x == 0 or pd.isna(x)) else (1 if x > 0 else 0)
    )
    
    # Salva il dataset semplificato
    patient_status.to_csv('dataset/Patient_Status.csv', index=False)
    

    print(f"Totale pazienti: {len(patient_status)}")
    print(f"\nDistribuzione condizioni:")
    print(f"Sani (Condizione=0): {(patient_status['Condizione']==0).sum()}")
    print(f"Malati (Condizione=1): {(patient_status['Condizione']==1).sum()}")
    print(f"\nStatistiche ProgressionRate (pazienti malati):")
    print(patient_status['ProgressionRate'].describe())
    
    

