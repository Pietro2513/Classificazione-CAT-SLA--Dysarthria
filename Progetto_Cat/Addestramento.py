import os
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import autocast, GradScaler
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score
import torchaudio 
import torchaudio.transforms as T
#import moduli personalizzati per il modello e la loss causale
from Transformer_Cat.Custom_Transformer import CustomTransformer
from Transformer_Cat.ReconstructionBlock import CausalLoss
from multiprocessing import freeze_support


class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4, checkpoint_path='best_cat_model.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss, model, optimizer):
        if val_loss < self.best_loss - self.min_delta:
            print(f"Nuovo miglior loss rilevato: {val_loss:.4f} (precedente: {self.best_loss:.4f}). Salvataggio checkpoint...")
            self.best_loss = val_loss
            self.counter = 0
            #salvataggio del modello al punto ottimo per poter fare inferenza successivamente senza dover rifare tutto l'addestramento
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': self.best_loss
            }, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

#caricamento dati 
class VOCALSAudioDataset(Dataset):
    #definizione caricamento audio non in memoria ma tramite path e label associata, con bilanciamento dei dati e gestione del target di durata per l'addestramento
    def __init__(self, csv_path, audio_root_dir, sample_rate=32000, duration_sec=7.0):
        self.audio_root_dir = audio_root_dir
        self.sample_rate = sample_rate
        self.target_samples = int(sample_rate * duration_sec)
        
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        df['ID'] = df['ID'].astype(str).str.strip()
        df['Condizione'] = df['Condizione'].astype(str).str.strip()
        
        self.id_to_category = dict(zip(df['ID'], df['Condizione']))
        
        self.audio_files = []
        self.labels = []
        self.patient_groups = []  
        
        if not os.path.exists(audio_root_dir):
            raise FileNotFoundError(f"La cartella radice specificata non esiste: {audio_root_dir}")
        
        if not os.path.exists(audio_root_dir):
            raise FileNotFoundError(f"La cartella specificata non esiste: {audio_root_dir}")

        #si memorizza i path dei file audio corrispondenti per ogni paziente e li salva in un gruppo in modo che poi lo utilizza come guida per lo split nella group k-fold cross validation, 
        #in questo modo si evita il data leakage tra train e validation 
        for root, dirs, files in os.walk(audio_root_dir):
            for filename in files:
                if filename.lower().endswith(('.wav', '.mp3', '.flac')):
                    # Estraiamo il codice del paziente (es. PZ001) dal nome del file
                    patient_id = filename.split('_')[0].strip()
                    
                    if patient_id in self.id_to_category:
                        file_path = os.path.join(root, filename)
                        category = self.id_to_category[patient_id]
                        
                        # Codifica binaria: 1 per ALS (SLA), 0 per Sani (HC)
                        label = 1 if "ALS" in category.upper() else 0
                        
                        self.audio_files.append(file_path)
                        self.labels.append(label)
                        self.patient_groups.append(patient_id)
        #memorizza un insieme di tutti i pazienti raggruppando tutte le attività relative come array                
        self.labels = np.array(self.labels)
        self.patient_groups = np.array(self.patient_groups)

        print(f"--- DATI CARICATI DALLA CARTELLA RADICE ---")
        print(f"File audio totali trovati: {len(self.audio_files)}")
        print(f"Pazienti unici mappati: {len(np.unique(self.patient_groups))}")
        print(f"-------------------------------------------")

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        file_path = self.audio_files[idx]
        label = self.labels[idx]

        #pre-elaborazione audio con taglio se necessario o padding per raggiungere la durata target, e conversione in mono se stereo, oltre al resampling se necessario
        
        waveform, sr = torchaudio.load(file_path)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        if sr != self.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)
            
        waveform = waveform.squeeze(0)
        if waveform.shape[0] > self.target_samples:
            waveform = waveform[:self.target_samples]
        elif waveform.shape[0] < self.target_samples:
            pad_len = self.target_samples - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
            
        return waveform, label

#appredimento con discesa del gradiente e early stopping
def train_one_epoch(model, dataloader, optimizer, criterion_cls, loss_fn_causal, scaler, device, accumulation_steps=4):
    model.train()
    criterion_recon = nn.MSELoss()
    alpha, beta, gamma = 1.0, 0.5, 0.1
    running_loss = 0.0
    correct_preds = 0
    total_samples = 0

    #per ogni training di ciascun epoca azzerra tutti i pesi e calcoli che hanno riempito la memoria GPU durante l'epoca precedente, 
    #in questo modo si evita di incorrere in errori di out of memory 
    
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (audio, labels) in enumerate(dataloader):
        if batch_idx == 0:
            print(f"DEBUG LABELS -> Valori unici nel batch: {torch.unique(labels)} | Tipo: {labels.dtype}")
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
            # Estrazione dei 4 blocchi di output del Causal Audio Transformer
            logits, reconstructed_X, x_target, z_latent = model(audio)
            logits = torch.clamp(logits, min=-10.0, max=10.0)
            #loss medica composta da 3 componenti: classificazione, ricostruzione e causale, con pesi di bilanciamento per ciascuna componente,
            #  e normalizzazione per l'accumulo del gradiente
            loss_cls = criterion_cls(logits, labels)
            if batch_idx == 0:
                print(f"Loss Classificazione Pura: {loss_cls.item():.8f}")
                print(f"I Logit sono congelati? {logits[0].detach().cpu().numpy()}")
                print(f"----")
            #loss di ricostruzione MSE tra l'output ricostruito e lo spettrogramma target originale,
            # che aiuta il modello a mantenere informazioni acustiche rilevanti durante l'addestramento

            x_target_aligned = x_target.permute(0, 2, 3, 1).contiguous()
            loss_recon = criterion_recon(reconstructed_X, x_target_aligned)
            #loss causale che incoraggia le rappresentazioni latenti a essere informative per la classificazione, 
            #migliorando così la capacità del modello di distinguere tra classi sane e malate
            loss_causal = loss_fn_causal(z_latent, logits, labels)
            
            total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal
            #normalizzazione del loss totale per l'accumulo del gradiente, in modo che quando si accumulano i gradienti su più batch, 
            #il valore del loss rimanga bilanciato e non causi problemi di overflow o underflow durante la retropropagazione
            total_loss = total_loss / accumulation_steps

        #retropropagazione con accumulo del gradiente per gestire batch più grandi di quelli che la GPU può processare in una sola volta
        scaler.scale(total_loss).backward()
        
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            #ad ogni passo di aggiornamento dei pesi, si esegue un passo di ottimizzazione scalato e si aggiorna lo scaler per la precisione mista,
            #così che al prossimo training si possa continuare ad accumulare i gradienti senza problemi di overflow o underflow, e si azzerano i gradienti per il prossimo ciclo di accumulo
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
        #parametro perdita totale per monitorare l'andamento dell'addestramento e metriche di accuratezza per valutare le prestazioni del modello durante l'epoca
        running_loss += total_loss.item() * audio.size(0) * accumulation_steps
        
        _, preds = torch.max(logits, dim=1)
        correct_preds += torch.sum(preds == labels).item()
        total_samples += audio.size(0)
        
    return running_loss / total_samples, correct_preds / total_samples

#funzione che valida l'andamento del training del modello, verificando la loss totale e le metriche di accuratezza e F1-score,
# restituendo questi valori per monitorare le prestazioni del modello che può raggiungere una condizione di earlystopping
def validate(model, dataloader, criterion_cls, loss_fn_causal, device):
    model.eval() 
    criterion_recon = nn.MSELoss()
    
    # Usiamo una CrossEntropy normale senza pesi. La validazione deve misurare le performance reali
    criterion_cls_val = nn.CrossEntropyLoss() 
    
    alpha, beta, gamma = 1.0, 0, 0
    val_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad(): 
        for audio, labels in dataloader:
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device,dtype=torch.long, non_blocking=True)
            
            with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                #i parametri calcolati e restituiti dal transformer
                logits, reconstructed_X, x_target, z_latent = model(audio)
                logits = torch.clamp(logits, min=-10.0, max=10.0)
                
                if logits.dim() == 1:
                # Se è uscita piatta (es. shape [2]), significa che ha perso la dimensione del batch
                    logits = logits.unsqueeze(0) 
                elif logits.shape[0] != labels.shape[0]:
                # Se c'è un mismatch tra la dimensione del batch di logits e labels, la riallineiamo
                    logits = logits.view(labels.shape[0], -1)
                # Assicuriamoci che x_target sia allineato come abbiamo fatto nel train
                if x_target.dim() == 4:
                    x_target_aligned = x_target.permute(0, 2, 3, 1).contiguous()
                    loss_recon = criterion_recon(reconstructed_X, x_target_aligned)
                else:
                # Se in modalità eval() il modello sputa un x_target fittizio (1D), 
                # assegniamo un valore neutro (0) alla loss di ricostruzione per non far crashare il ciclo
                    loss_recon = torch.tensor(0.0, device=device)
                
                # USIAMO IL CRITERIO LOCALE NEUTRO
                loss_cls = criterion_cls_val(logits, labels) 
                loss_recon = criterion_recon(reconstructed_X, x_target_aligned)
                loss_causal = loss_fn_causal(z_latent, logits, labels)
                
                #loss combinata finale
                total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal
                
            val_loss += total_loss.item() * audio.size(0)
            
            #estrazione delle predizioni e delle etichette per il calcolo dell'accuratezza e del F1-score alla fine della validazione
            _, preds = torch.max(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = np.mean(all_preds == all_labels)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    
    #loss media globale calcolata su ogni campione del validation set, insieme all'accuratezza e al F1-score per monitorare
    #le prestazioni del modello durante la validazione
    return val_loss / len(all_labels), accuracy, f1

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True 
    
    # Passiamo la cartella contenente gli audio './Vocali' e specifichiamo l'attività 'phonationA'
    full_dataset = VOCALSAudioDataset(
        csv_path='dataset/Patient_Status.csv', 
        audio_root_dir='./Vocali',
    )

    audio_labels = full_dataset.labels
    audio_groups = full_dataset.patient_groups
    
    # MODIFICA: Inizializzazione StratifiedGroupKFold per garantire fold bilanciati
    n_splits = 5
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    
    fold_losses = []
    fold_accuracies = []
    fold_f1_scores = []
    
    print(f"Dataset caricato correttamente: {len(full_dataset)} campioni audio totali trovati.")
    print(f"Inizio Stratified Group {n_splits}-Fold Cross-Validation...")

    # MODIFICA: applichiamo lo split passandogli sia le etichette sia i gruppi dei pazienti
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.zeros(len(full_dataset)), audio_labels, groups=audio_groups)):
        print(f"\n FOLD {fold + 1}/{n_splits} ")
        
        unique_train_pats = len(np.unique(audio_groups[train_idx]))
        unique_val_pats = len(np.unique(audio_groups[val_idx]))
        
        # Controllo di data-leakage per evitare che uno stesso paziente venga valutato sia in training che in validazione 
        assert len(set(audio_groups[train_idx]).intersection(set(audio_groups[val_idx]))) == 0, "DATA LEAKAGE RILEVATO!"
        
        print(f"Pazienti nel Train: {unique_train_pats} | Pazienti esclusivi nel Validation: {unique_val_pats}")
        
        train_sub = Subset(full_dataset, train_idx)
        val_sub = Subset(full_dataset, val_idx)
        
        train_loader = DataLoader(train_sub, batch_size=4, shuffle=True, pin_memory=True, num_workers=2)
        val_loader = DataLoader(val_sub, batch_size=4, shuffle=False, pin_memory=True, num_workers=2)
        
        # Calcolo dinamico dei pesi
        labels_in_train = audio_labels[train_idx]
        num_hc = max(np.sum(labels_in_train == 0), 1)
        num_als = max(np.sum(labels_in_train == 1), 1)
        class_weights = torch.tensor([num_als / num_hc, 1.0]).to(device).float()
        criterion_cls = nn.CrossEntropyLoss()
        
        model = CustomTransformer(num_classes=2, depth=2, embed_dim=768, num_heads=12, n_mels=64).to(device)
        loss_fn_causal = CausalLoss(embed_dim=768).to(device)
        scaler = GradScaler()
        optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        
        checkpoint_name = f'best_cat_model_fold_{fold + 1}.pt'
        early_stopping = EarlyStopping(patience=5, checkpoint_path=checkpoint_name)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        
        max_epochs = 30
        best_acc_in_fold = 0.0
        best_f1_in_fold = 0.0
        
        for epoch in range(max_epochs):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion_cls, loss_fn_causal, scaler, device
            )
            val_loss, val_acc, val_f1 = validate(model, val_loader, criterion_cls, loss_fn_causal, device)
            
            print(f"Epoca {epoch+1:02d} | Train Loss: {train_loss:.4f} (Acc: {train_acc*100:.1f}%) | "
                  f"Val Loss: {val_loss:.4f} (Acc: {val_acc*100:.1f}% - F1: {val_f1*100:.1f}%)")
            
            scheduler.step(val_loss)
            #in base al valore della loss nella fase di validizione, si verifica se è necessario attivare l'early stopping 
            #per interrompere l'addestramento se il modello non sta più migliorando
            early_stopping(val_loss, model, optimizer)
            
            if val_acc > best_acc_in_fold:
                best_acc_in_fold = val_acc
                best_f1_in_fold = val_f1
            
            if early_stopping.early_stop:
                print(f" Early Stopping attivato al Fold {fold + 1}, Epoca {epoch + 1}.")
                break
                
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        #salvataggio delle metriche dopo ogni fold per il calcolo della media globale alla fine della cross-validation
        fold_losses.append(early_stopping.best_loss)
        fold_accuracies.append(best_acc_in_fold)
        fold_f1_scores.append(best_f1_in_fold)
        
        print(f"Fold {fold + 1} completato. Miglior Loss: {early_stopping.best_loss:.4f} | "
              f"Max Acc: {best_acc_in_fold*100:.2f}% | Max F1: {best_f1_in_fold*100:.2f}%")
        
        del model, optimizer, loss_fn_causal, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Loss media globale:         {np.mean(fold_losses):.4f} (+/- {np.std(fold_losses):.4f})")
    print(f"Accuratezza media globale:  {np.mean(fold_accuracies)*100:.2f}% (+/- {np.std(fold_accuracies)*100:.2f}%)")
    print(f"F1-Score medio globale:     {np.mean(fold_f1_scores)*100:.2f}% (+/- {np.std(fold_f1_scores)*100:.2f}%)")

#esecuzione del main per avviare l'addestramento del modello con la cross-validation
if __name__ == "__main__":
    main()

