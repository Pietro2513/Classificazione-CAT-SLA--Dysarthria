import os
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import torchaudio
import torchaudio.transforms as T
from Transformer_Cat.Custom_Transformer import CustomTransformer
from Transformer_Cat.ReconstructionBlock import CausalLoss


LOSS_ALPHA = 1.0
LOSS_BETA = 0.01
LOSS_GAMMA = 0.05 #forza a separare quanto meglio geometricamente i vari cluster


def _stable_reconstruction_loss(reconstructed_x, target_x):
    recon = reconstructed_x.float()
    target = target_x.float()

    recon = torch.nan_to_num(recon, nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)

    recon = (recon - recon.mean()) / (recon.std(unbiased=False) + 1e-6)
    target = (target - target.mean()) / (target.std(unbiased=False) + 1e-6)

    return F.mse_loss(recon, target)

#salvataggio della migliore versione del modello valutata in base ai cambiamenti delle loss e metriche
class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4, checkpoint_path='best_cat_model.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss, model, optimizer):
        if val_loss < self.best_loss - self.min_delta:
            print(f"Nuovo miglior loss rilevato: {val_loss:.4f} (precedente: {self.best_loss:.4f}). Salvataggio checkpoint...")
            self.best_loss = val_loss
            self.counter = 0
            checkpoint_path = os.path.abspath(self.checkpoint_path)
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': self.best_loss
            }, checkpoint_path)
            print(f"Checkpoint salvato in: {checkpoint_path}")
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

#preparazione dei dati grezzi e recupero informazioni utili dal dataset personalizzato per organizzare audio in base all'id paziente e alla label di classificazione multiclasse reale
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

                        cat_str = str(category).strip()
                        if cat_str.isdigit():
                            try:
                                label = int(cat_str)
                            except Exception:
                                label = 1 if 'ALS' in cat_str.upper() else 0
                        else:
                            label = 1 if 'ALS' in cat_str.upper() else 0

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


def train_one_epoch(model, dataloader, optimizer, criterion_cls, loss_fn_causal, scaler, device, accumulation_steps=1, use_amp=False):
    """Training con classificazione + reconstruction loss + causal loss attive."""
    model.train()
    alpha, beta, gamma = LOSS_ALPHA, LOSS_BETA, LOSS_GAMMA
    running_loss = 0.0
    correct_preds = 0
    total_samples = 0

    optimizer.zero_grad(set_to_none=True)
    #divisione in batch e calcolo dei risultati provienenti dai vari strati del modello per confrontari i risultati inferiti con i dati reali
    for batch_idx, (audio, labels) in enumerate(dataloader):
        audio = audio.to(device, non_blocking=True).to(torch.float32)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)

        logits, reconstructed_X, x_target, z_latent = model(audio)
        logits = logits.to(torch.float32)
        z_latent = z_latent.to(torch.float32)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print(f"Skipping training batch {batch_idx} due to NaN/Inf in logits")
            optimizer.zero_grad(set_to_none=True)
            continue
        #calcolo perdita di classificazione in base alle importanze assunte dal modello in relazione alle varie classi e alle etichette target reali 
        loss_cls = criterion_cls(logits, labels)

        x_target_aligned = x_target.permute(0, 2, 3, 1).contiguous()
        loss_recon = _stable_reconstruction_loss(reconstructed_X, x_target_aligned)
        loss_causal = loss_fn_causal(z_latent, logits, labels)

        if batch_idx == 0:
            try:
                print(f"\nDEBUG LABELS -> Valori unici nel batch: {torch.unique(labels)} | Tipo: {labels.dtype}")
                print(f"Loss Classificazione: {loss_cls.item():.6f}")
                print(f"Loss Ricostruzione: {loss_recon.item():.6f}")
                print(f"Loss Causale: {loss_causal.item():.6f}")
                print(f"I Logit sono congelati? {logits[0].detach().cpu().numpy()}\n---")
            except Exception:
                pass

        total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"Invalid total_loss at batch {batch_idx}, skipping")
            optimizer.zero_grad(set_to_none=True)
            continue

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        running_loss += total_loss.item() * audio.size(0)

        _, preds = torch.max(logits, dim=1)
        correct_preds += torch.sum(preds == labels).item()
        total_samples += audio.size(0)

    return (running_loss / total_samples) if total_samples > 0 else 0.0, (correct_preds / total_samples) if total_samples > 0 else 0.0


def validate(model, dataloader, loss_fn_causal, device,subset_indices,full_dataset):
    model.eval()
    criterion_cls_val = nn.CrossEntropyLoss()

    alpha, beta, gamma = LOSS_ALPHA, LOSS_BETA, LOSS_GAMMA
    val_loss = 0.0
    all_preds = []
    all_labels = []
    first_batch = True

    #recupero degli id dei pazienti nel validation per aggregare le metriche di tutti gli audio relativi
    val_patient_ids = [full_dataset.patient_groups[idx] for idx in subset_indices]
    with torch.no_grad():
        for audio, labels in dataloader:
            audio = audio.to(device, non_blocking=True).to(torch.float32)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)

            logits, reconstructed_X, x_target, z_latent = model(audio)
            logits = torch.clamp(logits.detach(), min=-1e4, max=1e4).to(torch.float32)
            z_latent = z_latent.to(torch.float32)

            if first_batch:
                try:
                    print(f"VALIDATE DEBUG -> logits.shape={tuple(logits.shape)} logits.dtype={logits.dtype}")
                    print(f"VALIDATE DEBUG -> unique labels in batch: {torch.unique(labels)}")
                    if logits.numel() < 200:
                        print(f"VALIDATE DEBUG -> sample logits (cpu): {logits.detach().cpu().numpy()}")
                except Exception as e:
                    print(f"Errore debug validate: {e}")
                first_batch = False

            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            elif logits.shape[0] != labels.shape[0]:
                logits = logits.view(labels.shape[0], -1)

            loss_cls = criterion_cls_val(logits, labels)
            loss_recon = _stable_reconstruction_loss(reconstructed_X, x_target.permute(0, 2, 3, 1).contiguous()) if beta > 0 else torch.tensor(0.0, device=device)
            loss_causal = loss_fn_causal(z_latent, logits, labels) if gamma > 0 else torch.tensor(0.0, device=device)
            total_loss = alpha * loss_cls + beta * loss_recon + gamma * loss_causal

            val_loss += total_loss.item() * audio.size(0)

            _, preds = torch.max(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = np.mean(all_preds == all_labels) if len(all_labels) > 0 else 0.0
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if len(all_labels) > 0 else 0.0

    
    #recupero di tutti gli audio già classificati di un paziente per ottenere una media delle metriche di performance di classificazione multiclasse
    patient_results = {}
    for idx, p_id in enumerate(val_patient_ids):
        if p_id not in patient_results:
            patient_results[p_id] = {'preds': [], 'label': all_labels[idx]}
        patient_results[p_id]['preds'].append(all_preds[idx])

    patient_preds = []
    patient_labels = []


    #procedura tecnica di selezione classe finale per voto di maggioranza in base alla classificazione indipendente eseguita
    for p_id, data in patient_results.items():
        voti = data['preds']
        # Calcolo del voto di maggioranza (la classe predetta più frequente tra gli audio del paziente)
        predizione_finale_paziente = max(set(voti), key=voti.count)
        
        patient_preds.append(predizione_finale_paziente)
        patient_labels.append(data['label'])

    patient_preds = np.array(patient_preds)
    patient_labels = np.array(patient_labels)

    #calcolo metriche in relazione alle classi target reali di ciascun paziente in base alle singole predizioni aggregate (voto maggioranza) sui vari audio correlati
    accuracy_patient = np.mean(patient_preds == patient_labels)
    f1_patient = f1_score(patient_labels, patient_preds, average='macro', zero_division=0)

    return (val_loss / len(all_labels)) if len(all_labels) > 0 else float('inf'), accuracy, f1,accuracy_patient,f1_patient


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_cwd = os.path.abspath('dataset/Patient_Status.csv')
    audio_cwd = os.path.abspath('./Vocali')

    if os.path.exists(csv_cwd):
        csv_path = csv_cwd
    else:
        csv_path = os.path.join(base_dir, 'dataset', 'Patient_Status.csv')

    if os.path.exists(audio_cwd):
        audio_root = audio_cwd
    else:
        audio_root = os.path.join(base_dir, 'Vocali')

    print("Caricamento e indicizzazione del dataset in corso...")
    full_dataset = VOCALSAudioDataset(csv_path=csv_path, audio_root_dir=audio_root)

    if len(full_dataset) == 0:
        print(f" Errore: Nessun file audio trovato in '{audio_root}' corrispondente alle entry del CSV.")
        return

    audio_labels = full_dataset.labels
    audio_groups = full_dataset.patient_groups

    try:
        unique, counts = np.unique(full_dataset.labels, return_counts=True)
        dist = dict(zip(unique.tolist(), counts.tolist()))
        print(f"Distribuzione label dataset: {dist}")
    except Exception as e:
        print(f"Impossibile calcolare la distribuzione delle label: {e}")

    n_splits = 5
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    fold_losses = []
    fold_accuracies = []
    fold_f1_scores = []
    fold_accuracies_patient = []
    fold_f1_scores_patient = []

    #salvataggio distribuzione reale classi in base al calcolo degli audio totali per attività vocale dei vari pazienti
    contatori = torch.tensor([408.0, 424.0, 248.0, 104.0, 40.0], device=device)
    # Calcolo dell'inverso delle frequenze
    pesi_classi = 1.0 / contatori
    pesi_classi = pesi_classi / pesi_classi.sum() * 5.0 

    #aggiunta importanza per classificazioni errate su classi con minor numero di pazienti
    criterion_cls = nn.CrossEntropyLoss(weight=pesi_classi)

    print(f"Dataset caricato correttamente: {len(full_dataset)} campioni audio totali trovati.")
    print(f"Inizio Stratified Group {n_splits}-Fold Cross-Validation...")
    #suddivisione convalida incrociata per set di training e test mappando gli audio dei pazienti in modo bilanciato e univoco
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

        #metrica di valutazitone della classificazione e misura di errore
        criterion_cls_transformer = criterion_cls

        model = CustomTransformer(num_classes=5, depth=2, embed_dim=768, num_heads=12, n_mels=64).to(device)
        #loss modello casuale che monitora quanto sono differenti le ricostruzioni degli audio in relazione alle rappresentazioni latenti prodotte dal modello
        loss_fn_causal = CausalLoss(embed_dim=768).to(device)

        scaler = None
        optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

        #salvataggio dei diversi checkpoint per ciascun fold di addestramento con salvataggio di tutte le informazioni necessarie
        checkpoint_dir = os.path.join(base_dir, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_name = os.path.join(checkpoint_dir, f'best_cat_model_fold_{fold + 1}.pt')
        checkpoint_name = os.path.abspath(checkpoint_name)
        print(f"Fold {fold + 1}: checkpoint previsto in {checkpoint_name}")
        early_stopping = EarlyStopping(patience=5, checkpoint_path=checkpoint_name)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

        max_epochs = 30
        best_acc_in_fold = 0.0
        best_f1_in_fold = 0.0

        for epoch in range(max_epochs):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion_cls_transformer, loss_fn_causal, scaler, device,
                accumulation_steps=1, use_amp=False
            )
            val_loss, val_acc, val_f1,val_acc_p, val_f1_p = validate(model, val_loader, loss_fn_causal, device,val_idx,full_dataset)

            print(f"Epoca {epoch+1:02d} | Train Loss: {train_loss:.4f} (Acc: {train_acc*100:.1f}%) | "
                  f"Val Loss: {val_loss:.4f}") 
            print(f"Risultati metriche singole classificazioni:   Acc={val_acc*100:.1f}% - F1-Macro={val_f1*100:.1f}%")
            print(f"Risultati metriche classificazioni pazienti accorpate: Acc={val_acc_p*100:.1f}% - F1-Macro={val_f1_p*100:.1f}%")

            scheduler.step(val_loss)
            early_stopping(val_loss, model, optimizer)

            #aggiornamenti delle metriche in relazione alla valutazione sulla f1-score macro calcolata sulla base delle singole classificazioni
            #aggiornamento migliore versione modello più accurata
            if val_f1 > best_f1_in_fold:
                best_acc_in_fold = val_acc
                best_f1_in_fold = val_f1
                best_acc_pat = val_acc_p
                best_f1_pat = val_f1_p

            if early_stopping.early_stop:
                print(f"Early Stopping attivato al Fold {fold + 1}, Epoca {epoch + 1}.")
                break

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        best_loss_val = early_stopping.best_loss if np.isfinite(early_stopping.best_loss) else np.nan
        fold_losses.append(best_loss_val)
        fold_accuracies.append(best_acc_in_fold)
        fold_f1_scores.append(best_f1_in_fold)
        fold_accuracies_patient.append(best_acc_pat)
        fold_f1_scores_patient.append(best_f1_pat)

        print(f"Fold {fold + 1} completato. Miglior Loss: {early_stopping.best_loss:.4f} | "
              f"Max Acc: {best_f1_in_fold*100:.2f}% | Max F1: {best_f1_pat*100:.2f}%")

        del model, optimizer, loss_fn_causal, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n RISULTATI FINALI CROSS-VALIDATION")
    print(f"Loss media globale:         {np.nanmean(fold_losses):.4f} (+/- {np.nanstd(fold_losses):.4f})")
    print(f"Accuratezza media globale:  {np.mean(fold_accuracies)*100:.2f}% (+/- {np.std(fold_accuracies)*100:.2f}%)")
    print(f"F1-Score medio globale:     {np.mean(fold_f1_scores)*100:.2f}% (+/- {np.std(fold_f1_scores)*100:.2f}%)")
    print(f"Accuratezza media globale (Paziente):{np.mean(fold_accuracies_patient)*100:.2f}% (+/- {np.std(fold_accuracies_patient)*100:.2f}%)")
    print(f"F1-Score medio globale (Paziente):   {np.mean(fold_f1_scores_patient)*100:.2f}% (+/- {np.std(fold_f1_scores_patient)*100:.2f}%)")

if __name__ == "__main__":
    main()
