# Documentazione Ufficiale Modulo `VALIDATION.py`

Guida tecnica ed esplicativa al funzionamento del modulo di validazione statistica, confronto cross-modale e generazione reportistica EEG.

---

## 1. Obiettivo Scientifico e Architettura

Il modulo `VALIDATION.py` ha lo scopo di validare le serie temporali dei biomarcatori EEG estratti (potenze di banda e indici di ratio) confrontandoli con serie di riferimento (*target* o *ground truth*):
1. **Metriche cognitive proprietarie Emotiv Performance Metrics (PM)**: indici di stress e attenzione.
2. **Predizioni di modelli di Deep Learning (TSception)**: modelli addestrati su dataset scientifici pubblici benchmark (*STEW* per il carico cognitivo, *MSD* e *SAM40* per lo stress).

L'analisi valuta quale serie candidata EEG sia **maggiormente covariante e vicina al rispettivo riferimento**.

---

## 2. Mappatura Target e Candidati (19 Coppie)

Tutte le valutazioni statistiche sono calcolate su 19 coppie candidato-target suddivise in 5 target:

| Target di Riferimento | Descrizione Costrutto | Candidati EEG Valutati |
|---|---|---|
| `tsc.stew` | Carico cognitivo stimato da rete neurale TSception (dataset STEW) | `band.theta.avg`<br>`ratio.tli.avg` |
| `pm.stress.scaled` | Livello di stress normalizzato stimato da Emotiv PM | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.bar.avg` |
| `tsc.msd` | Livello di stress stimato da rete neurale TSception (dataset MSD) | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.bar.avg` |
| `stress_combined` | **Target derivato**: media aritmetica degli score di `pm.stress.scaled` e `tsc.msd` | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.bar.avg` |
| `pm.attention.scaled` | Livello di attenzione normalizzato stimato da Emotiv PM | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.ei.avg`<br>`ratio.btr.avg` |

> [!NOTE]
> **Convenzione di Segno e Standardizzazione**:
> Prima del calcolo, tutte le serie sono standardizzate a media 0 e deviazione standard 1 (z-score). In letteratura, l'andamento atteso tra i candidati e i relativi costrutti è positivo (es. all'aumentare dello stress aumentano le bande Beta e il ratio Beta/Alpha). Si utilizza pertanto il **valore con segno**: una metrica negativa penalizza il candidato.

---

## 3. Menu Operativo (CLI e Interattivo)

Il modulo supporta l'esecuzione via terminale con il parametro `--mode <N>` (oppure menu testuale interattivo):

```bash
python VALIDATION.py --mode <1|2|3|4|5> [--non-interactive]
```

- **`1` — Visualizza curve di confronto**: Interfaccia grafica Tkinter per ispezione visiva delle serie temporali.
- **`2` — Valutazione per soggetto**: Calcola similarità e distanze intra-soggetto, generando `RESULTS/validation/per_subject.xlsx`.
- **`3` — Valutazione globale**: Statistica di gruppo (Friedman, Wilcoxon + Holm, nomina di $B^*$), generando `RESULTS/validation/global.xlsx`.
- **`4` — Generazione report per soggetto e globale**: Estrae i riepiloghi fisiologici e comportamentali task-by-task salvando `report.xlsx`, `report_closest_group.xlsx` e `global_report.xlsx`.
- **`5` — Valutazione combinata (2 + 3)**: Esegue in cascata la valutazione per soggetto e poi quella globale.

---

## 4. Dettaglio Funzionale delle Opzioni

```mermaid
flowchart TD
    Raw[Dati EEG, PM, TSception] --> Op2[Opzione 2: run_subject_evaluation]
    Op2 --> PerSub[per_subject.xlsx]
    PerSub --> Op3[Opzione 3: run_global_evaluation]
    Op3 --> Global[global.xlsx: closest B*, Wilcoxon, Friedman]
    Global --> Op4[Opzione 4: run_variation_evaluation]
    Op4 --> RepSub[RESULTS/sub/report.xlsx: solo B*]
    Op4 --> RepGrp[RESULTS/sub/report_closest_group.xlsx: gruppo vicini]
    Op4 --> RepGlob[RESULTS/global_report.xlsx: aggregato gruppo B*]
```

---

### Opzione 1: Confronto Visuale delle Curve (`run_plot_curve_comparison`)

Apre l'interfaccia interattiva basata su Tkinter e Matplotlib:
- Consente di navigare tra tutti i task registrati per un soggetto (`baseline`, `stroop`, `sart`, `arithmetic`, `calibration_X`, `visechallenge_X`).
- Permette di selezionare tramite checkbox le bande di potenza (`Alpha`, `Beta`, `BetaL`, `BetaH`, `Theta`), i ratio (`BAR`, `TLI`, `EI`, `BTR`), gli indici Emotiv PM e le probabilità predette dalle reti neurali TSception.
- Applica opzioni di filtraggio, smoothing temporale (mediana mobile o regressione lineare) e scala comune.

---

### Opzione 2: Valutazione per Soggetto (`run_subject_evaluation`)

Calcola per ciascun soggetto le metriche di vicinanza e forma tra le curve su 19 coppie candidato-target.

#### Formule Matematiche Calcolate:
1. **Cosine Similarity (Metrica Primaria `EVALUATION_MODE`)**:
   Misura la covariazione direzionale sui vettori standardizzati a z-score $\mathbf{x}$ e $\mathbf{y}$ di lunghezza $M$:
   $$\text{cosine}(\mathbf{x}, \mathbf{y}) = \frac{\sum_{t=1}^M x_t y_t}{\sqrt{\sum_{t=1}^M x_t^2} \sqrt{\sum_{t=1}^M y_t^2}}$$
   *Interpretazione*: Coincide con la correlazione di Pearson. Valori compresi tra $-1$ e $+1$. Più alto è il valore, più la traiettoria del candidato ricalca quella del riferimento.
2. **Spearman Rho**:
   Correlazione non parametrica calcolata sui ranghi delle epoche temporali, robusta a trasformazioni monotone non lineari e outlier.
3. **Normalized Euclidean Distance**:
   Distanza punto a punto normalizzata:
   $$d_{\text{euc}} = \frac{\|\mathbf{x} - \mathbf{y}\|_2}{\sqrt{2M}}$$
   *Interpretazione*: Minore è la distanza, maggiore è la prossimità dei valori.
4. **Normalized Dynamic Time Warping (DTW)**:
   Distanza calcolata tramite l'algoritmo FastDTW consentendo lievi sfasamenti temporali (time warp), normalizzata per la lunghezza del cammino ottimale.

#### Assegnazione dei Ranghi Intra-Soggetto:
All'interno di ciascun target (tra i suoi $K$ candidati), a ciascuna metrica viene associato un rango:
- Per metriche di similarità (`cosine`, `spearman_rho`): $\text{rank} = \text{rankdata}(-\text{score})$ (**Rank 1 = valore più alto**).
- Per metriche di distanza (`euclidean`, `dtw`): $\text{rank} = \text{rankdata}(\text{score})$ (**Rank 1 = distanza minore**).

#### File Generato: `RESULTS/validation/per_subject.xlsx`
- **Foglio `subXXX`** (uno per soggetto): 19 righe (le coppie), colonne con i valori grezzi delle 4 metriche e i rispettivi 4 ranghi (`rank_cosine`, ecc.).
- **Foglio `summary_stats`**: Sintesi di gruppo che riporta Media e Mediana sia dei valori grezzi che dei ranghi per ciascuna coppia.
- **Foglio `legend`**: Glossario e convenzioni.

---

### Opzione 3: Valutazione Globale Inferenziale (`run_global_evaluation`)

Esegue l'analisi statistica inferenziale di gruppo basandosi sulla metrica attiva (`cosine similarity`).

#### Fasi dell'Algoritmo:
1. **Nomina del Candidato Vincente $B^*$**:
   Per ciascun target, si calcola il rango medio globale $\bar{R}_c$ mediando i ranghi ottenuti dai soggetti:
   $$\bar{R}_c = \frac{1}{N} \sum_{i=1}^N \text{rank}_{i,c}$$
   Il candidato con il **rango medio più basso** ($\min \bar{R}$) è nominato **$B^*$** (la serie sistematicamente più vicina al target). In caso di parità perfetta di rango medio, lo spareggio avviene sul candidato con la media della cosine più alta.
2. **Test Omnibus di Friedman**:
   Test non parametrico per misure ripetute volto a stabilire se esiste una differenza globale statisticamente significativa tra i $K$ candidati del target.
   - Calcola la statistica $Q$, i gradi di libertà $df = K - 1$ e il $p$-value $p_{\text{friedman}}$.
   - Calcola il coefficiente di concordanza di Kendall ($W$), che quantifica la dimensione dell'effetto (effect size da $0$ ad $1$).
3. **Test Post-Hoc di Wilcoxon Signed-Rank Appaiato ($B^*$ vs Competitor)**:
   Per ciascun competitor $c \neq B^*$, si analizza il vettore delle differenze intra-soggetto:
   $$d_i = \text{score}_{B^*, i} - \text{score}_{c, i}$$
   - **Verifica di Simmetria**: Viene eseguito un test di asimmetria (skewness e test binomiale). Se la distribuzione di $d_i$ non è simmetrica rispetto alla mediana, il test di Wilcoxon standard è matematicamente invalido; il codice passa automaticamente al **Sign Test** (`scipy.stats.binomtest`), garantendo rigore formale.
   - **Correzione per Confronti Multipli di Holm-Bonferroni**: I $p$-value dei confronti sono ordinati in modo crescente e corretti iterativamente:
     $$p_{\text{holm}, (j)} = \min\left(1, \, (M - j + 1) \cdot p_{(j)}\right)$$
4. **Classificazione dello Stato Finale (`final_status`)**:
   - Se $p_{\text{holm}} > 0.05$: il candidato è classificato `"gruppo dei più vicini"`. Significa che la differenza rispetto a $B^*$ non è statisticamente distinguibile e il candidato offre una prestazione comparabile.
   - Se $p_{\text{holm}} \le 0.05$: il candidato è classificato `"inferiore"`. Significa che $B^*$ è statisticamente superiore in modo netto.

#### File Generato: `RESULTS/validation/global.xlsx`
- **Foglio `closest`**: Tabella riassuntiva dei 5 target con il vincitore $B^*$, il punteggio medio, il rango medio globale, il distacco sul secondo classificato e il conteggio di candidati appartenenti al gruppo dei più vicini (`n_in_closest_group`).
- **Foglio `wilcoxon`**: Tutti i confronti a coppie $B^*$ vs ciascun competitore, indicando $p$-value grezzo, $p$-value corretto di Holm e `final_status`.
- **Foglio `friedman`**: Classifica completa di tutti i candidati ordinati per rango medio con i risultati del test omnibus ($Q$, $p$, Kendall's $W$).
- **Foglio `legend`**: Guida alla lettura dei risultati statistici.

---

### Opzione 4: Generazione Report per Soggetto e Globale (`run_variation_evaluation`)

Estrae i valori assoluti fisiologici e comportamentali suddividendoli per compiti sperimentali ed epoche temporali, aggregandoli poi a livello di gruppo.

#### 1. File Generati per Soggetto
Nel percorso `RESULTS/{sub}/`:
1. **`report.xlsx`**: Contiene esclusivamente i biomarcatori vincenti $B^*$ estratti dal foglio `closest` di `global.xlsx`.
2. **`report_closest_group.xlsx`**: Contiene esclusivamente i biomarcatori competitori classificati in `gruppo dei più vicini` in `global.xlsx`.

#### 2. File Generato a Livello Globale (Gruppo)
Nel percorso `RESULTS/`:
3. **`global_report.xlsx`**: Aggrega i dati inter-soggetto dei soli biomarcatori vincenti $B^*$ calcolando media e deviazione standard campionaria attraverso tutti i soggetti.

---

## 5. Dettaglio Fogli e Tabelle di Reportistica (Opzione 4)

Tutte le tabelle di tutti i fogli mantengono rigorosamente la struttura standard a 3 colonne:
`Metric` | `Mean` | `Std`

### 5.1 Foglio `baseline`
- **Finestra temporale**: Intervallo `[timestamp, timestamp + duration]` estratto dal file `_intervalMarker.csv` (`type == "Baseline_Closed"`).
- **Contenuto**: Tabella dei soli biomarcatori $B^*$.

### 5.2 Fogli Task Standard (`stroop`, `sart`, `arithmetic`)
Generati solo se il task è presente per il soggetto.
- **Finestra temporale**: Intervallo globale del task letto da `_intervalMarker.csv`.
- **Contenuto**:
  1. Righe Biomarcatori $B^*$ calcolati sulle epoche dell'intervallo.
  2. Righe Metadati comportamentali (aggiunte in coda):
     - `reactionTime`: Tempo di reazione (in secondi). Nel report soggetto è la media intra-task; nel report globale è la media e std inter-soggetto.
     - `error`: Numero di trial errati (`isCorrect == False`).
     - `timeout`: Numero di trial scaduti senza risposta (`isTimeout == True`).

### 5.3 Fogli BCI Calibration (`calibration_1`, `calibration_2`, ...)
Rileva dinamicamente le sessioni delimitate dalla riga `========` nel file `nextmind_calibration_results.csv`:
- **Nel Report Soggetto (`report.xlsx`)**:
  - **A) Tabella Globale**:
    - Biomarcatori $B^*$ sull'intero arco temporale della calibrazione (da `_intervalMarker.csv`).
    - `diff_onset_maxconf_sec`: $|effectiveOnsetTime - maxConfidenceTime|$ calcolato sui soli trial in cui il neurotag è stato attivato (`maxConfidence == 1`).
    - `maxConfidence`: Media e std della confidenza massima sui 12 trial.
    - `neurotag_activated_count`: Numero totale di trial in cui il neurotag è stato attivato con successo (`maxConfidence == 1`).
  - *(2 righe vuote)*
  - **B) 12 Tabelle per Singolo Trial (Trial 0 .. 11)**:
    - Separate tra loro da 1 riga vuota.
    - Biomarcatori $B^*$: calcolati sull'intervallo `[effectiveOnsetTime, maxConfidenceTime]` (se `maxConfidence == 1`) oppure `[effectiveOnsetTime, responseTime]` (se `maxConfidence < 1`, garantendo il monitoraggio continuo del segnale).
    - Metadati del trial: `trialIndex`, `targetPosition`, `diff_onset_maxconf_sec` (se attivato, altrimenti `N/A`), `maxConfidence`.
- **Nel Report Globale (`global_report.xlsx`)**:
  - Presente **unicamente la Tabella Globale** (le tabelle dei singoli trial sono rimosse):
    - Biomarcatori $B^*$: Mean e Std inter-soggetto.
    - `diff_onset_maxconf_sec`: Mean e Std inter-soggetto sui trial attivati.
    - `neurotag_activated_count`: Mean e Std inter-soggetto delle attivazioni riuscite.
    *(La metrica `maxConfidence` è rimossa).*

### 5.4 Fogli BCI Vise Challenge (`visechallenge_1`, `visechallenge_2`, ...)
Rileva dinamicamente le sessioni delimitate da `========` nel file `nextmind_results.csv`:
- **A) Tabella Globale**:
  - Biomarcatori $B^*$ sull'intero intervallo temporale dell'assemblaggio (da `_intervalMarker.csv`).
  - `reactionTime`: Mean e Std della durata complessiva delle azioni.
  - `errorCount`: Mean e Std degli errori commessi.
- *(2 righe vuote)*
- **B) Tabelle per Singola Azione (`Explode Vise`, `Assemble Left`, `Assemble Center`, `Assemble Right`)**:
  - Separate tra loro da 1 riga vuota.
  - Biomarcatori $B^*$: estratti rigorosamente nella finestra temporale di quell'azione `[onsetTime, responseTime]`.
  - Metadati dell'azione:
    - `reactionTime`: Durata dell'azione (in secondi).
    - `errorCount`: Numero di errori commessi durante l'azione.
    - `selectionTriggers_interval_mean`: Media degli intervalli temporali $\Delta_i$ tra i trigger di selezione calcolati dal JSON `selectionTriggers` ($\Delta_0 = t_0 - \text{onsetTime}$, $\Delta_i = t_i - t_{i-1}$).
    - *(Nel report soggetto compare anche `selectionTriggers_interval_std`)*.

---

## 6. Glossario Completo delle Variabili

### Biomarcatori EEG
- `band.theta.avg`: Potenza media della banda Theta (4–8 Hz) sui canali temporali (T7, T8). Associata al carico cognitivo e all'elaborazione della memoria di lavoro.
- `band.alpha.avg`: Potenza media della banda Alpha (8–12 Hz). Associata a rilassamento vigile o inibizione corticale.
- `band.beta.avg`: Potenza media dell'intera banda Beta (12–30 Hz). Indicatore canonico di attivazione corticale e stress.
- `band.betal.avg`: Potenza media della banda Beta bassa (12–18 Hz).
- `band.betah.avg`: Potenza media della banda Beta alta (18–30 Hz). Altamente reattiva a stati di allerta e stress acuto.
- `ratio.bar.avg`: Beta-to-Alpha Ratio ($\text{Beta} / \text{Alpha}$). Indicatore robusto di stress e vigilanza.
- `ratio.tli.avg`: Theta-to-Alpha/Beta Ratio (Task Load Index). Indicatore di carico cognitivo.
- `ratio.ei.avg`: Engagement Index ($\text{Beta} / (\text{Alpha} + \text{Theta})$). Indicatore di coinvolgimento attentivo.
- `ratio.btr.avg`: Beta-to-Theta Ratio ($\text{Beta} / \text{Theta}$). Indicatore di attenzione selettiva e focalizzazione.

### Costrutti e Target
- `tsc.stew`: Predizione di probabilità/indice continuo generato dal modello TSception addestrato su database STEW (Task Load).
- `tsc.msd`: Predizione di stress continuo generata dal modello TSception addestrato su database MSD.
- `pm.stress.scaled`: Indice proprietario di stress fornito da Emotiv PM (scalato 0–1).
- `pm.attention.scaled`: Indice proprietario di attenzione/focus fornito da Emotiv PM (scalato 0–1).
- `stress_combined`: Metrica composita $(score_{\text{pm}} + score_{\text{msd}}) / 2$.

### Parametri Comportamentali e BCI
- `reactionTime`: Durata temporale (secondi) trascorsa tra la comparsa dello stimolo/inizio azione e il completamento della risposta.
- `error`: Conteggio di risposte errate dell'utente.
- `timeout`: Conteggio di stimoli a cui l'utente non ha risposto entro il tempo limite prefissato.
- `effectiveOnsetTime`: Timestamp UNIX in cui lo stimolo di calibrazione NextMind è diventato effettivamente visibile a schermo.
- `maxConfidenceTime`: Timestamp UNIX in cui l'algoritmo di decodifica neurale NextMind ha raggiunto la massima confidenza.
- `diff_onset_maxconf_sec`: Differenza temporale $|effectiveOnsetTime - maxConfidenceTime|$ in secondi; quantifica la latenza di attivazione BCI del neurotag.
- `maxConfidence`: Livello di confidenza massimo raggiunto dal decodificatore neurale durante il trial (compreso tra 0 e 1; $1.0 = \text{neurotag attivato}$).
- `neurotag_activated_count`: Conteggio del numero di trial di una sessione di calibrazione in cui l'utente è riuscito ad attivare il neurotag (`maxConfidence == 1`).
- `selectionTriggers`: Array serializzato JSON che traccia i singoli eventi di trigger/selezione BCI durante i task di montaggio Vise Challenge.
- `selectionTriggers_interval_mean`: Media dei tempi intercorsi tra trigger consecutivi durante un'azione di assemblaggio.
