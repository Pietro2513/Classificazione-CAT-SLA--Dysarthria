import os
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import autocast, GradScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import torchaudio 
import torchaudio.transforms as T
from Transformer_Cat.Custom_Transformer import CustomTransformer
from Transformer_Cat.ReconstructionBlock import CausalLoss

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
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': self.best_loss
            }, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

class VOCALSAudioDataset(Dataset):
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
        
        for root, dirs, files in os.walk(audio_root_dir):
            for filename in files:
                if filename.lower().endswith(('.wav', '.mp3', '.flac')):
                    patient_id = filename.split('_')[0].strip()
                    
                    if patient_id in self.id_to_category:
                        file_path = os.path.join(root, filename)
                        category = self.id_to_category[patient_id]
                        
                        label = 1 if "ALS" in category.upper() else 0
                        
                        self.audio_files.append(file_path)
                        self.labels.append(label)
                        self.patient_groups.append(patient_id)
                        
        self.labels = np.array(self.labels)
        self.patient_groups = np.array(self.patient_groups)

        print(f"\n--- DATI CARICATI DALLA CARTELLA RADICE ---")
        print(f"File audio totali trovati: {len(self.audio_files)}")
        print(f"Pazienti unici mappati: {len(np.unique(self.patient_groups))}")
        print(f"-------------------------------------------\n")

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        file_path = self.audio_files[idx]
        label = self.labels[idx]
        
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

def train_one_epoch(model, dataloader, optimizer, criterion_cls, loss_fn_causal, scaler, device, accumulation_steps=4):
    model.train()
    criterion_recon = nn.MSELoss()
    alpha, beta, gamma = 1.0, 0.5, 0.1  # Riattivate le loss ausiliarie stabili in fase di Train
    running_loss = 0.0
    correct_preds = 0
    total_samples = 0
    
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (audio, labels) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        
        with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
            logits, reconstructed_X, x_target, z_latent = model(audio)
            logits = torch.clamp(logits, min=-10.0, max=10.0)
            
            loss_cls = criterion_cls(logits, labels)
            
            if batch_idx == 0:
                print(f"\nDEBUG LABELS -> Valori unici nel batch: {torch.unique(labels)} | Tipo: {labels.dtype}")
                print(f"Loss Classificazione Pura: {loss_cls.item():.6f}")
                print(f"I Logit sono congelati? {logits[0].detach().cpu().numpy()}\n---")

            x_target_aligned = x_target.permute(0, 2, 3, 1).contiguous()
            loss_recon = criterion_recon(reconstructed_X, x_target_aligned)
            loss_causal = loss_fn_causal(z_latent, logits, labels)
            
            total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal
            
            # Controllo immediato per evitare l'infezione latente del gradiente
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                continue
                
            scaled_loss = total_loss / accumulation_steps

        scaler.scale(scaled_loss).backward()
        
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
        # Calcolo stabile basato sul valore scalato reale e ripulito
        running_loss += scaled_loss.item() * audio.size(0) * accumulation_steps
        
        _, preds = torch.max(logits, dim=1)
        correct_preds += torch.sum(preds == labels).item()
        total_samples += audio.size(0)
        
    return (running_loss / total_samples) if total_samples > 0 else 0.0, (correct_preds / total_samples) if total_samples > 0 else 0.0

def validate(model, dataloader, loss_fn_causal, device):
    model.eval() 
    criterion_recon = nn.MSELoss()
    criterion_cls_val = nn.CrossEntropyLoss() 
    
    alpha, beta, gamma = 1.0, 0.0, 0.0  # Isolamento diagnostico sterile della classificazione
    val_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad(): 
        for audio, labels in dataloader:
            audio = audio.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)
            
            with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                logits, reconstructed_X, x_target, z_latent = model(audio)
                logits = torch.clamp(logits, min=-10.0, max=10.0)
                
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0) 
                elif logits.shape[0] != labels.shape[0]:
                    logits = logits.view(labels.shape[0], -1)
                
                loss_cls = criterion_cls_val(logits, labels)
                
                # CORREZIONE CHIRURGICA: Calcoliamo i blocchi ausiliari solo se attivi (evita 0 * nan = nan)
                loss_recon = criterion_recon(reconstructed_X, x_target.permute(0, 2, 3, 1).contiguous()) if beta > 0 else torch.tensor(0.0, device=device)
                loss_causal = loss_fn_causal(z_latent, logits, labels) if gamma > 0 else torch.tensor(0.0, device=device)
                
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

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True 
    
    full_dataset = VOCALSAudioDataset(
        csv_path=os.path.abspath('dataset/Patient_Status.csv'), 
        audio_root_dir=os.path.abspath('./Vocali'),
    )

    audio_labels = full_dataset.labels
    audio_groups = full_dataset.patient_groups
    
    n_splits = 5
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    
    fold_losses = []
    fold_accuracies = []
    fold_f1_scores = []
    
    print(f"Dataset caricato correttamente: {len(full_dataset)} campioni audio totali trovati.")
    print(f"Inizio Stratified Group {n_splits}-Fold Cross-Validation...")

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.zeros(len(full_dataset)), audio_labels, groups=audio_groups)):
        print(f"\n===== FOLD {fold + 1}/{n_splits} =====")
        
        unique_train_pats = len(np.unique(audio_groups[train_idx]))
        unique_val_pats = len(np.unique(audio_groups[val_idx]))
        
        assert len(set(audio_groups[train_idx]).intersection(set(audio_groups[val_idx]))) == 0, "DATA LEAKAGE RILEVATO!"
        print(f"Pazienti nel Train: {unique_train_pats} | Pazienti esclusivi nel Validation: {unique_val_pats}")
        
        train_sub = Subset(full_dataset, train_idx)
        val_sub = Subset(full_dataset, val_idx)
        
        train_loader = DataLoader(train_sub, batch_size=4, shuffle=True, pin_memory=True, num_workers=2)
        val_loader = DataLoader(val_sub, batch_size=4, shuffle=False, pin_memory=True, num_workers=2)
        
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
            val_loss, val_acc, val_f1 = validate(model, val_loader, loss_fn_causal, device)
            
            print(f"Epoca {epoch+1:02d} | Train Loss: {train_loss:.4f} (Acc: {train_acc*100:.1f}%) | "
                  f"Val Loss: {val_loss:.4f} (Acc: {val_acc*100:.1f}% - F1: {val_f1*100:.1f}%)")
            
            scheduler.step(val_loss)
            early_stopping(val_loss, model, optimizer)
            
            if val_acc > best_acc_in_fold:
                best_acc_in_fold = val_acc
                best_f1_in_fold = val_f1
            
            if early_stopping.early_stop:
                print(f"Early Stopping attivato al Fold {fold + 1}, Epoca {epoch + 1}.")
                break
                
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        fold_losses.append(early_stopping.best_loss)
        fold_accuracies.append(best_acc_in_fold)
        fold_f1_scores.append(best_f1_in_fold)
        
        print(f"Fold {fold + 1} completato. Miglior Loss: {early_stopping.best_loss:.4f} | "
              f"Max Acc: {best_acc_in_fold*100:.2f}% | Max F1: {best_f1_in_fold*100:.2f}%")
        
        del model, optimizer, loss_fn_causal, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n===== REPORT FINALE CROSS-VALIDATION =====")
    print(f"Loss media globale:         {np.mean(fold_losses):.4f} (+/- {np.std(fold_losses):.4f})")
    print(f"Accuratezza media globale:  {np.mean(fold_accuracies)*100:.2f}% (+/- {np.std(fold_accuracies)*100:.2f}%)")
    print(f"F1-Score medio globale:     {np.mean(fold_f1_scores)*100:.2f}% (+/- {np.std(fold_f1_scores)*100:.2f}%)")

if __name__ == "__main__":
    main()