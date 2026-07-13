import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import os

def main():
    #definizione estrazione dati (label e audio grezzo)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Inizializzazione del dataset reale per recuperare gli id e le etichette (sani vs malati) per il bilanciamento dello split
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # Sale di un livello rispetto a DataPreparation
    excel_path = os.path.join(base_dir, 'dataset', 'VOC-ALS.xlsx')
    dataset = pd.read_excel(excel_path)

    print(dataset.head())  # Controllo rapido dei dati


    # Genera un nuovo dataset semplificato con ID paziente, ProgressionRate e Condizione (sano/malato)
    
    # Rinomina le colonne usando la prima riga come header
    dataset.columns = dataset.iloc[0]
    dataset = dataset.iloc[1:].reset_index(drop=True)
    
    idx_id = 0               # Colonna 0: ID
    idx_progression = 12     # Colonna 12: ProgressionRate
    idx_score = 13          # Colonna 14: Speech Score (1-5)

    # Estrazione delle colonne tramite indici di posizione (.iloc)
    patient_status = pd.DataFrame({
        'ID': dataset.iloc[:, idx_id],
        'ProgressionRate': dataset.iloc[:, idx_progression],
        'ScoreOriginale': dataset.iloc[:, idx_score]
    }).copy()
    
    # Sanificazione numerica: converte stringhe vuote, trattini o spazi in NaN
    patient_status['ProgressionRate'] = pd.to_numeric(patient_status['ProgressionRate'], errors='coerce')
    patient_status['ScoreOriginale'] = pd.to_numeric(patient_status['ScoreOriginale'], errors='coerce')
    
    # MAPPATURA CLINICA MULTICLASSE (Da 1-5 originale a 0-4 per PyTorch)
    def mappatura_punteggio_fun(row):
        score = row['ScoreOriginale']
        
        # Classe 0: Healthy Controls (Sani)
        if score == 5:   return 0  
        # Classe 1: Non-Dysarthric (Pazienti SLA con parlato integro)
        elif score == 4: return 1  
        # Classe 2: Mild-Dysarthric (Disartria Lieve)
        elif score == 3: return 2  
        # Classe 3: Moderate-Dysarthric (Disartria Moderata)
        elif score == 2: return 3  
        # Classe 4: Severe-Dysarthric (Disartria Grave/Compromessa)
        elif score == 1: return 4  
        else:
            # in casi di dati descrittivi mancanti 
            if row['ProgressionRate'] == 0 or pd.isna(row['ProgressionRate']):
                return 0
            return 1 # Nel dubbio, se malato ma senza punteggio, lo inserisce come non-disartrico 

    # Generazione della colonna target finale 'Condizione'
    patient_status['Condizione'] = patient_status.apply(mappatura_punteggio_fun, axis=1)
    
    # Salvataggio del file CSV che verrà digerito dal dataset del Transformer
    csv_out_path = os.path.join(base_dir, 'dataset', 'Patient_Status.csv')
    patient_status.to_csv(csv_out_path, index=False)
  
    print(f"Totale pazienti elaborati: {len(patient_status)}")
    print(f"Classe 0 (HC - Sani):           {(patient_status['Condizione']==0).sum()} pazienti")
    print(f"Classe 1 (Non-Dysarthric):      {(patient_status['Condizione']==1).sum()} pazienti")
    print(f"Classe 2 (Mild - Lieve):        {(patient_status['Condizione']==2).sum()} pazienti")
    print(f"Classe 3 (Moderate - Moderato): {(patient_status['Condizione']==3).sum()} pazienti")
    print(f"Classe 4 (Severe - Grave):      {(patient_status['Condizione']==4).sum()} pazienti")
    
if __name__ == "__main__":
    main()

