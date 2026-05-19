# DeepAttNet — Generazione dei dataset modificati SAM40 e STEW

Questo file descrive come vengono generati i dataset modificati usati dal progetto DeepAttNet.

---

## 1) Dataset SAM40 modificato

Il dataset SAM40 viene riorganizzato dallo script `SAM40_DS/organize_sam40.py`.

### Obiettivo
Trasformare il dataset originale in una versione a **2 label**:
- `Relax`
- `Stress`

### Input atteso
Lo script legge file grezzi `.npy` o `.mat` presenti nella cartella configurata in `INPUT_DIR`.

Naming atteso dei file:

```text
<task>_sub_<subject_id>_trial<trial_id>.(npy|mat)
```

Esempi:

```text
Relax_sub_1_trial1.npy
Arithmetic_sub_10_trial2.mat
```

### Canali usati
Vengono estratti solo i canali EEG corrispondenti a **T7** e **T8**.

Indici usati nello script:
- `.npy`: `CH_NPY = [9, 24]`
- `.mat`: `CH_MAT = [10, 25]`

### Preprocessing applicato
Per ogni trial:
1. caricamento del file
2. estrazione dei canali T7/T8
3. filtro **notch 50 Hz**
4. filtro **notch 60 Hz**
5. filtro **bandpass 4–45 Hz**
6. truncation o padding a lunghezza fissa:
   - `TOTAL_SAMPLES = 3200`
   - corrispondenti a **25 secondi** a `SFREQ = 128 Hz`

### Assegnazione delle classi di stress
Le trial di stress vengono distribuite in modo bilanciato tra tre task:
- `Arithmetic`
- `Mirror_image`
- `Stroop`

Distribuzione usata:
- 13 soggetti → `Arithmetic`
- 13 soggetti → `Mirror_image`
- 14 soggetti → `Stroop`

L'assegnazione è randomica ma riproducibile grazie a:

```python
RANDOM_SEED = 42
```

### Normalizzazione
Se `NORMALIZE = True`, viene applicata una normalizzazione **z-score per canale**.

### Modalità di output
Lo script può generare due tipi di dataset:

#### A. Trial separati
Se:

```python
SPLIT_TRIALS = True
```

l'output viene salvato in:

```text
SAM40_DS_T7T8/2label_split/
├── Relax/
└── Stress/
```

Ogni soggetto ha una propria sottocartella:
- `Relax/sub_<id>/`
- `Stress/sub_<id>/`

#### B. Trial uniti
Se:

```python
SPLIT_TRIALS = False
```

i tre trial di ogni soggetto vengono concatenati in un unico file.

Se inoltre:

```python
USE_60S = True
```

vengono presi i **20 secondi centrali** di ogni trial:
- 20s + 20s + 20s = **60 secondi** totali

Output:

```text
SAM40_DS_T7T8/2label_merged_60s/
├── Relax/
└── Stress/
```

Se invece:

```python
USE_60S = False
```

vengono concatenati i trial completi:
- 25s + 25s + 25s = **75 secondi** totali

Output:

```text
SAM40_DS_T7T8/2label_merged_75s/
├── Relax/
└── Stress/
```

---

## 2) Dataset STEW modificato

Nel progetto STEW viene usata una logica analoga per creare dataset preprocessati e compatibili con DeepAttNet.

### Classi disponibili
Lo script di inferenza supporta i seguenti mapping:

#### Versione a 3 classi
- `Relaxed`
- `NormalWL`
- `HighWL`

#### Versione a 4 classi
- `Relaxed`
- `NormalWL`
- `ModerateWL`
- `HighWL`

### Preprocessing comune
Anche per STEW la pipeline usata nel progetto segue la stessa logica generale:
1. selezione dei canali EEG utili
2. filtro bandpass / notch
3. eventuale normalizzazione
4. segmentazione in finestre o trial preprocessati
5. salvataggio in cartelle dedicate al dataset modificato

### Obiettivo
Portare i dati STEW in un formato coerente con il resto del progetto, in modo da poterli usare direttamente con i modelli DeepAttNet e con il sistema di inferenza.

---

## 3) Parametri principali di `organize_sam40.py`

```python
INPUT_DIR        = "Raw_SAM40_NPY"
OUTPUT_BASE_DIR  = "SAM40_DS_T7T8"
SPLIT_TRIALS     = False
USE_60S          = True
NORMALIZE        = False
RANDOM_SEED      = 42
SFREQ            = 128
TRIAL_DURATION_S = 25
TOTAL_SAMPLES    = 3200
```

---

## 4) File generati

Per ogni soggetto e condizione vengono generati file `.npy` contenenti:
- solo i canali `T7` e `T8`
- segnale filtrato
- eventuale normalizzazione
- durata fissa o concatenata in base alla configurazione scelta

---

## 5) Log

Lo script salva anche un file di log con:
- parametri utilizzati
- soggetti trovati
- assegnazione delle task di stress
- file scritti
- eventuali errori
- struttura finale delle directory

---

## 6) Sintesi

### SAM40
Viene convertito in un dataset binario:
- `Relax`
- `Stress`

con preprocessing su T7/T8 e possibilità di:
- trial separati
- trial concatenati a 60s
- trial concatenati a 75s

### STEW
Viene organizzato in versioni a 3 o 4 classi di workload, con preprocessing coerente con il resto del progetto.

---

Se vuoi, posso anche creare una versione più breve e più “pulita da repository”, oppure aggiungere un esempio di struttura finale delle cartelle generata dallo script.
