import os
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import autocast, GradScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
import torchaudio
import torchaudio.transforms as T

# Importazione dei moduli custom sincronizzati dal tuo progetto
from Custom_Transformer import CustomTransformer
from Strato_Modulo_Causale import CausalLoss

# =====================================================================
# 1. EARLY STOPPING CLASS (GESTIONE CHECKPOINT PER SINGOLO FOLD)
# =====================================================================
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
            print(f" -> ⭐️ Nuovo minimo di Loss ({val_loss:.4f})! Salvataggio Checkpoint... ⭐️")
            self.best_loss = val_loss
            self.counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': self.best_loss
            }, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# =====================================================================
# 2. DEFINIZIONE DEL DATASET AUDIO REALE PILOTATO DA EXCEL (CSV)
# =====================================================================
class VOCALSAudioDataset(Dataset):
    """
    Dataset PyTorch per caricare dinamicamente i file audio mappati 
    dal file CSV di VOC-ALS, associandoli all'ID Paziente per il GroupKFold.
    """
    def __init__(self, excel_path, audio_root_dir, sample_rate=32000, duration_sec=3.0):
        self.audio_root_dir = audio_root_dir
        self.sample_rate = sample_rate
        self.target_samples = int(sample_rate * duration_sec)
        
        # Carica il file excel/csv indicato dall'utente
        df = pd.read_csv(excel_path)
        # Pulisce i nomi delle colonne da spazi bianchi nascosti
        df.columns = df.columns.str.strip()
        
        # Identifica le colonne fondamentali nel file VOC-ALS (ID e Category/Diagnosi)
        # Assumiamo 'ID' per il codice paziente e 'Category' o simile per la diagnosi (ALS o HC)
        df['ID'] = df['ID'].astype(str).str.strip()
        df['Category'] = df['Category'].astype(str).str.strip()
        
        # Dizionario di mappatura veloce ID -> Diagnosi
        self.id_to_category = dict(zip(df['ID'], df['Category']))
        
        # Le 8 cartelle degli esercizi fonetici strutturate nel database VOC-ALS
        self.folders = [
            'phonationA', 'phonationE', 'phonationI', 'phonationO', 'phonationU',
            'rhythmPA', 'rhythmTA', 'rhythmKA'
        ]
        
        self.audio_files = []
        self.labels = []
        self.patient_groups = []  # Lista parallela per tracciare a quale paziente appartiene l'audio
        
        # Scansione controllata delle cartelle e accoppiamento con l'Excel
        for folder_name in self.folders:
            folder_path = os.path.join(audio_root_dir, folder_name)
            if not os.path.exists(folder_path):
                continue
                
            for filename in os.listdir(folder_path):
                if filename.lower().endswith(('.wav', '.mp3', '.flac')):
                    # Estrae l'ID (Es: "PZ_001_phonationA.wav" -> "PZ_001")
                    patient_id = filename.split('_')[0].strip()
                    
                    if patient_id in self.id_to_category:
                        file_path = os.path.join(folder_path, filename)
                        category = self.id_to_category[patient_id]
                        
                        # Mappatura binaria standard: 1 = SLA (ALS), 0 = Controllo Sano (HC)
                        label = 1 if "ALS" in category.upper() else 0
                        
                        self.audio_files.append(file_path)
                        self.labels.append(label)
                        self.patient_groups.append(patient_id)
                        
        self.labels = np.array(self.labels)
        self.patient_groups = np.array(self.patient_groups)

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        file_path = self.audio_files[idx]
        label = self.labels[idx]
        
        # Caricamento effettivo della traccia audio tramite torchaudio
        waveform, sr = torchaudio.load(file_path)
        
        # Downmix in mono se il file è registrato in stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Resampling alla frequenza nativa del Transformer (32kHz)
        if sr != self.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)
            
        # Forzatura della lunghezza temporale (padding o troncamento)
        waveform = waveform.squeeze(0)
        if waveform.shape[0] > self.target_samples:
            waveform = waveform[:self.target_samples]
        elif waveform.shape[0] < self.target_samples:
            pad_len = self.target_samples - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
            
        return waveform, label

# =====================================================================
# 3. TRAINING LOOP UNIFICATO CON MIXED PRECISION & GRADIENT ACCUMULATION
# =====================================================================
def train_one_epoch(model, dataloader, optimizer, criterion_cls, loss_fn_causal, scaler, device, accumulation_steps=4):
    model.train()
    criterion_recon = nn.MSELoss()
    alpha, beta, gamma = 1.0, 0.5, 0.1
    running_loss = 0.0
    correct_preds = 0
    total_samples = 0
    
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (audio, labels) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
            # Estrazione dei 4 blocchi di output del Causal Audio Transformer
            logits, reconstructed_X, x_target, z_latent = model(audio)
            
            loss_cls = criterion_cls(logits, labels)
            loss_recon = criterion_recon(reconstructed_X, x_target)
            loss_causal = loss_fn_causal(z_latent, logits, labels)
            
            total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal
            total_loss = total_loss / accumulation_steps

        scaler.scale(total_loss).backward()
        
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
        running_loss += total_loss.item() * audio.size(0) * accumulation_steps
        
        _, preds = torch.max(logits, dim=1)
        correct_preds += torch.sum(preds == labels).item()
        total_samples += audio.size(0)
        
    return running_loss / total_samples, correct_preds / total_samples

# =====================================================================
# 4. VALIDATION LOOP SUL FOLD REALE (ESTRAZIONE ACCURACY E F1-SCORE)
# =====================================================================
def validate(model, dataloader, criterion_cls, loss_fn_causal, device):
    model.eval() 
    criterion_recon = nn.MSELoss()
    alpha, beta, gamma = 1.0, 0.5, 0.1
    val_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad(): 
        for audio, labels in dataloader:
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                logits, reconstructed_X, x_target, z_latent = model(audio)
                
                loss_cls = criterion_cls(logits, labels)
                loss_recon = criterion_recon(reconstructed_X, x_target)
                loss_causal = loss_fn_causal(z_latent, logits, labels)
                
                total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal
                
            val_loss += total_loss.item() * audio.size(0)
            
            _, preds = torch.max(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = np.mean(all_preds == all_labels)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    
    return val_loss / len(all_labels), accuracy, f1

# =====================================================================
# 5. PIPELINE PRINCIPALE (MAIN PIPELINE)
# =====================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True 
    
    # --- CONFIGURAZIONE DEI PERCORSI REALI AGGIORNATI ---
    PATH_EXCEL = "dataset/VOC-ALS.xlsx - VOC-ALS_Data.csv"  # Il tuo file Excel/CSV riposizionato
    PATH_AUDIO_ROOT = "./Vocali"                            # La cartella principale contenente phonationA, phonationE, ecc.
    
    print("Caricamento e indicizzazione del dataset in corso...")
    full_dataset = VOCALSAudioDataset(excel_path=PATH_EXCEL, audio_root_dir=PATH_AUDIO_ROOT)
    
    if len(full_dataset) == 0:
        print(f"❌ Errore: Nessun file audio trovato in '{PATH_AUDIO_ROOT}' corrispondente alle entry del CSV.")
        return

    # Estrazione dei vettori di controllo per il partizionamento GroupKFold
    audio_labels = full_dataset.labels
    audio_groups = full_dataset.patient_groups
    
    # Inizializzazione GroupKFold: garantisce che lo stesso paziente non sia contemporaneamente in Train e Val
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    
    fold_losses = []
    fold_accuracies = []
    fold_f1_scores = []
    
    print(f"Dataset caricato: {len(full_dataset)} campioni audio totali.")
    print(f"Inizio Group {n_splits}-Fold Cross-Validation (Rigorosa separazione dei Pazienti)...")

    # Ciclo di addestramento sui 5 Fold stagni
    for fold, (train_idx, val_idx) in enumerate(gkf.split(np.zeros(len(full_dataset)), audio_labels, groups=audio_groups)):
        print(f"\n=================== FOLD {fold + 1}/{n_splits} ===================")
        
        # Controllo scientifico degli ID estratti
        unique_train_pats = len(np.unique(audio_groups[train_idx]))
        unique_val_pats = len(np.unique(audio_groups[val_idx]))
        print(f"Pazienti nel Train: {unique_train_pats} | Pazienti esclusivi nel Validation: {unique_val_pats}")
        
        # Creazione dei sotto-dataset reali basati sugli indici del Fold corrente
        train_sub = Subset(full_dataset, train_idx)
        val_sub = Subset(full_dataset, val_idx)
        
        # DataLoaders ottimizzati per non saturare la VRAM della RTX 4050 (Batch Size piccolo + Pin Memory)
        train_loader = DataLoader(train_sub, batch_size=4, shuffle=True, pin_memory=True, num_workers=2)
        val_loader = DataLoader(val_sub, batch_size=4, shuffle=False, pin_memory=True, num_workers=2)
        
        # --- CALCOLO DINAMICO DEI PESI DI CLASSE PER SCONGIURARE LO SBILANCIAMENTO ---
        labels_in_train = audio_labels[train_idx]
        num_hc = max(np.sum(labels_in_train == 0), 1)
        num_als = max(np.sum(labels_in_train == 1), 1)
        class_weights = torch.tensor([num_als / num_hc, 1.0]).to(device)
        criterion_cls = nn.CrossEntropyLoss(weight=class_weights)
        
        # RESET COMPLETO DEI PESI AD OGNI INIZIO FOLD
        model = CustomTransformer(num_classes=2, depth=2, embed_dim=768, num_heads=12, n_mels=128).to(device)
        loss_fn_causal = CausalLoss(embed_dim=768).to(device)
        scaler = GradScaler()
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
        
        checkpoint_name = f'best_cat_model_fold_{fold + 1}.pt'
        early_stopping = EarlyStopping(patience=5, checkpoint_path=checkpoint_name)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        
        max_epochs = 30
        best_acc_in_fold = 0.0
        best_f1_in_fold = 0.0
        
        for epoch in range(max_epochs):
            # 1. Esecuzione Addestramento Reale
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion_cls, loss_fn_causal, scaler, device
            )
            
            # 2. Esecuzione Validazione Reale
            val_loss, val_acc, val_f1 = validate(model, val_loader, criterion_cls, loss_fn_causal, device)
            
            print(f"Epoca {epoch+1:02d} | Train Loss: {train_loss:.4f} (Acc: {train_acc*100:.1f}%) | "
                  f"Val Loss: {val_loss:.4f} (Acc: {val_acc*100:.1f}% - F1: {val_f1*100:.1f}%)")
            
            scheduler.step(val_loss)
            early_stopping(val_loss, model, optimizer)
            
            if val_acc > best_acc_in_fold:
                best_acc_in_fold = val_acc
                best_f1_in_fold = val_f1
            
            if early_stopping.early_stop:
                print(f"✋ Early Stopping attivato al Fold {fold + 1}, Epoca {epoch + 1}.")
                break
                
            # Svuotamento preventivo dei residui di memoria sulla GPU
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        fold_losses.append(early_stopping.best_loss)
        fold_accuracies.append(best_acc_in_fold)
        fold_f1_scores.append(best_f1_in_fold)
        
        print(f"Fold {fold + 1} completato. Miglior Loss: {early_stopping.best_loss:.4f} | "
              f"Max Acc: {best_acc_in_fold*100:.2f}% | Max F1: {best_f1_in_fold*100:.2f}%")
        
        # Eliminazione delle istanze del vecchio fold per non riempire la RAM
        del model, optimizer, loss_fn_causal, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- REPORT FINALE METRICHE AGGREGATE ---
    print("\n=================== VALUTAZIONE FINALE K-FOLD SUL PAZIENTE ===================")
    print(f"Loss media globale:         {np.mean(fold_losses):.4f} (+/- {np.std(fold_losses):.4f})")
    print(f"Accuratezza media globale:  {np.mean(fold_accuracies)*100:.2f}% (+/- {np.std(fold_accuracies)*100:.2f}%)")
    print(f"F1-Score medio globale:     {np.mean(fold_f1_scores)*100:.2f}% (+/- {np.std(fold_f1_scores)*100:.2f}%)")

if __name__ == '__main__':
    main()