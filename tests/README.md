# Suite di test di `python_analysis_tool`

## A cosa serve

Questa suite fissa il comportamento attuale delle funzioni pure della pipeline.
"Fissare" vuol dire registrare cosa fanno oggi, non giudicare se sia corretto.
Serve come rete di sicurezza durante il refactoring: se una modifica cambia un
risultato, un test fallisce e si capisce subito dove.

Non è una suite di validazione scientifica. Non verifica che i biomarcatori
siano quelli giusti né che i numeri in `RESULTS/` siano corretti.

## Come si esegue

Dalla radice del repository, con il `.venv` del progetto attivo:

```
pytest
```

Nessun test legge `RECORDS/`, nessuno scrive in `RESULTS/`, nessuno apre
finestre. La suite completa gira in pochi secondi.

## Cosa copre

| file | modulo sotto test | cosa verifica |
|---|---|---|
| `test_features_utils.py` | `modules/features/utils.py`, `features/variations.py` | statistiche descrittive, appartenenza di un'epoca a un marker, calcolo della variazione nelle tre modalità (percentuale, dB, z-score) |
| `test_metrics_utils.py` | `modules/metrics/utils.py` | rinomina delle colonne di output, interpolazione sui timestamp Unix, normalizzazione in [0, 1], filtraggio dei campi Emotiv PM |
| `test_validation_utils.py` | `modules/validation/utils.py` | le quattro metriche di similarità (cosine, Spearman, euclidea, DTW), formattazione numerica, allineamento delle inferenze di rete, unione dei file `*_norm.csv` |
| `test_plotter_utils.py` | `modules/plotter/utils.py` | etichetta dell'asse delle ordinate, prolungamento dei gradini, taglio a zero |
| `test_real_columns.py` | `modules/metrics/utils.py` | i 741 nomi di colonna presi dai file reali passano per la rinomina e restano canonici e idempotenti |
| `test_duplicate_equivalence.py` | più moduli | che le implementazioni duplicate si comportino in modo identico |

## Il file `test_duplicate_equivalence.py`

Ha uno scopo diverso dagli altri. L'audit del codice ha trovato la stessa logica
scritta due volte in moduli diversi. Prima di unificarla serve dimostrare che le
due copie fanno davvero la stessa cosa, altrimenti unificarle cambierebbe i
risultati.

Coppie coperte:

- `is_epoch_in_valid_infos` in `features/utils.py` e in `metrics/utils.py`
- `get_metric_components` in `plotter/metrics_plotter.py` e in `plotter/data_loader.py`
- `_resolve_results_session_dir` in `ComparisonPlotter` e in `DataLoader`
- `_task_result_candidates` e `_normalize_task_name` in `ComparisonPlotter` e in `DataLoader`
- `_confidence_color`, `_result_kind`, `_numeric_time` in `ComparisonPlotter` e in `MetricPlotter`
- `_autofit_forms_sheet` in `validation/questionnaire_summary.py` e in `validation/utils.py`

Dopo l'unificazione questi test restano validi: confrontano l'unica
implementazione rimasta con se stessa, quindi passano, e continuano a verificare
il comportamento sui casi limite.

## Test che registrano un comportamento discutibile

Tre test documentano di proposito un comportamento che sembra un difetto. Hanno
il nome in maiuscolo nella parte critica e una docstring che spiega il perché.
Non vanno "sistemati" senza una decisione esplicita: servono a far fallire la
suite se un refactoring li cambia per sbaglio.

1. `test_remap_output_column_name_NON_e_idempotente_sulla_regola_ratio`
   La regola `ratio.X.Y` scambia i due campi senza controllare se il primo è un
   canale. Applicata due volte, `ratio.tli.avg` diventa `ratio.avg.tli`. Le
   altre undici regole hanno la guardia che evita il problema.

2. `test_get_stats_senza_dati_NON_restituisce_la_chiave_slope`
   `_get_stats` restituisce 11 chiavi con dati validi e 10 senza: manca
   `slope`. Oggi nessuno legge quella chiave, quindi non si manifesta.

3. `test_to01_center_non_guarda_l_ampiezza_ma_il_modulo`
   La modalità `center` controlla il caso degenere su `max(|p1|, |p2|)` invece
   che sull'ampiezza `p2 - p1`, al contrario di `minmax` e `exp`.

## La passerella Tk in `conftest.py`

Importare `modules.metrics` tira dentro `modules.plotter`, che importa
`matplotlib.backends.backend_tkagg`, che richiede la libreria Tk compilata. Su
una macchina senza interfaccia grafica la suite non partirebbe.

`conftest.py` installa degli stub minimi **solo se Tk manca davvero**. Su una
normale installazione desktop gli stub non si attivano e i test girano sul
codice vero. La funzione `tk_shim_active()` dice in che modalità si è.

Quando la catena `metrics → plotter → backend_tkagg` sarà stata spezzata, quella
parte di `conftest.py` si potrà cancellare.
