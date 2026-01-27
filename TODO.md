# TODOs

## Grafici per `plotter.py`


    Beta, TBR
    - https://www.sciencedirect.com/science/article/pii/S0278262611002399
    - https://ieeexplore.ieee.org/abstract/document/7318658
    
    BetaH, ABR
    - https://pubmed.ncbi.nlm.nih.gov/24379166/
    - https://d1wqtxts1xzle7.cloudfront.net/86181083/13221-libre.pdf

    Theta, TLI
    - https://www.sciencedirect.com/science/article/abs/pii/S0149763412001704?via%3Dihub
    - https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2022.861967/full



1. **Bande di potenza**
   - Theta, Alpha, BetaL, BetaH, Beta, Gamma


2. **Ratios**
   - TBR, TLI, EI + bande coinvolte (T7, T8, media)


3. **ERDS**: per banda
   - Baselines T7 e T8
   - Task T7 e T8
   - ERD/ERS (T7, T8, media)


4. **Attention, Stress, Cognitive Load**
   - Bande, ratio, ERDS
     - Cognitive Load → Theta, Alpha, TLI
     - Stress → Theta, Beta, TBR
     - Attention → Alpha, Beta, EI

---

## Code refactoring
- Importare registrazione Emotiv e isolare i valori di Attention e CognitiveStress, con split per intervallo.
- Export dei dati all'interno di metrics.py, con metodi save_to_csv e save_to_json GENERALI, quindi che funzionano per ogni tipo di struttura/dizionario. I nomi dei file esportati (csv o json) devono corrispondere al nome della variabile della struttura da salvare.
- Separare il metodo calculate_task_bp_and_ratios in 2 metodi distinti calculate_task_bp e calculate_task_ratios, che ritornano i valori calcolati per quell'intervallo/task + statistiche (media, mediana, std, min, max)
- Definire la scelta delle bande/indici calcolati per ogni singola metrica all'interno di COSTANTS -> METRIC_NAMES, in modo da modificare solo quello in caso di cambiamenti delle combinazioni.
