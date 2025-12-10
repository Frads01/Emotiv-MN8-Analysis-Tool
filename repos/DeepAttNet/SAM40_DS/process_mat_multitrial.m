% ================= CONFIGURAZIONE UTENTE =================
clear; clc;

% 1. Input/Output
SOURCE_FOLDER = 'Raw_SAM40_MAT';
OUTPUT_ROOT = 'Preprocessed_DAT_MAT_125';

% 2. Mappatura (Lowercase -> Folder Output)
keys = {'relax', 'arithmetic', 'stroop', 'mirror_image'};
values = {'Relax', 'Arithmetic_Stress', 'Stroop_Stress', 'Mirror_Image_Stress'};
TYPE_MAPPING = containers.Map(keys, values);

% 3. Parametri Tecnici
% Frequenza reale dei dati .mat
ORIGINAL_FS = 128;    
TARGET_FS = 125;

% Indici Canali
% ATTENZIONE: MATLAB usa indici che partono da 1. 
% [10, 25] caricherà il 10° e il 25° canale della matrice.
SELECTED_CHANNELS = [10, 25]; 

% Parametri Filtri
BP_FREQ = [1.0, 40.0];    % Hz
NOTCH_FREQ = 60.0;        % Hz

% ================= PROGETTAZIONE FILTRI (R2025b compliant) =================
fprintf('--- Configurazione Filtri ---\n');

% 1. Filtro Notch (Bandstop 59-61 Hz)
% Nyquist a 128Hz è 64Hz. Il filtro a 60Hz è molto vicino al limite ma valido.
d_notch = designfilt('bandstopiir', ...
    'FilterOrder', 2, ...
    'HalfPowerFrequency1', 59, ...
    'HalfPowerFrequency2', 61, ...
    'DesignMethod', 'butter', ...
    'SampleRate', ORIGINAL_FS);

% 2. Filtro Bandpass (1-40 Hz)
d_bp = designfilt('bandpassiir', ...
    'FilterOrder', 6, ...
    'HalfPowerFrequency1', BP_FREQ(1), ...
    'HalfPowerFrequency2', BP_FREQ(2), ...
    'SampleRate', ORIGINAL_FS);

% ================= PROCESSING LOOP =================
% Crea cartella output se non esiste
if ~exist(OUTPUT_ROOT, 'dir')
    mkdir(OUTPUT_ROOT);
end

files = dir(fullfile(SOURCE_FOLDER, '*.mat'));
processed_count = 0;

if isempty(files)
    fprintf('Nessun file .mat trovato in "%s".\n', SOURCE_FOLDER);
    return;
end

fprintf('Trovati %d file. Inizio elaborazione...\n', length(files));

for i = 1:length(files)
    filename = files(i).name;
    filepath = fullfile(files(i).folder, filename);
    
    % --- 1. Parsing Filename (Regex) ---
    pattern = '(.+?)_sub_(\d+)_trial(\d+)\.mat';
    tokens = regexpi(filename, pattern, 'tokens');
    
    if isempty(tokens)
        continue; 
    end
    
    raw_type = lower(tokens{1}{1});
    sub_num = tokens{1}{2};
    trial_num = tokens{1}{3};
    
    % Mapping Cartella Classe
    if isKey(TYPE_MAPPING, raw_type)
        class_folder = TYPE_MAPPING(raw_type);
    else
        class_folder = regexprep(raw_type, '(\<[a-z])', '${upper($1)}');
        fprintf('[WARN] Tipo ''%s'' non mappato. Uso ''%s''\n', raw_type, class_folder);
    end
    
    subject_id = sprintf('S%02d', str2double(sub_num));
    trial_folder = sprintf('Trial_%s', trial_num);
    
    try
        % --- 2. Caricamento Dati ---
        mat_contents = load(filepath);
        raw_data = extract_largest_array(mat_contents);
        
        if isempty(raw_data)
            fprintf('[ERR] Nessun dato in: %s\n', filename);
            continue;
        end
        
        % --- 3. Normalizzazione Orientamento ---
        % Assicuriamo (Canali x Tempo) per la selezione iniziale
        [d1, d2] = size(raw_data);
        if d1 > d2
            raw_data = raw_data';
        end
        
        % Controllo Canali
        if size(raw_data, 1) < max(SELECTED_CHANNELS)
            fprintf('[ERR] %s: Canali insufficienti (%d)\n', filename, size(raw_data, 1));
            continue;
        end
        
        % Selezione Canali
        signal_data = raw_data(SELECTED_CHANNELS, :); 
        
        % --- 4. Pipeline DSP ---
        
        % A. Trasposizione per Filtri (Matlab lavora sulle colonne)
        % Input: (Canali x Tempo) -> Trasponi -> (Tempo x Canali)
        sig_t = signal_data'; 
        
        % B. Applicazione Filtri (Zero-Phase)
        sig_notch = filtfilt(d_notch, sig_t);
        sig_bp    = filtfilt(d_bp, sig_notch);
        
        % C. Resample (128 -> 125 Hz)
        [p, q] = rat(TARGET_FS / ORIGINAL_FS);
        sig_resampled = resample(sig_bp, p, q);
        
        % D. Ritrasposizione Finale (Ritorna a Canali x Tempo)
        processed_data = sig_resampled';
        
        % --- 5. Salvataggio ---
        save_dir = fullfile(OUTPUT_ROOT, class_folder, trial_folder);
        if ~exist(save_dir, 'dir')
            mkdir(save_dir);
        end
        
        out_path = fullfile(save_dir, [subject_id, '.mat']);
        
        % Output Double
        data = double(processed_data); 
        save(out_path, 'data');
        
        fprintf('[OK] %s -> %s\n', filename, fullfile(class_folder, trial_folder, [subject_id '.mat']));
        processed_count = processed_count + 1;
        
    catch ME
        fprintf('[FAIL] Errore su %s: %s\n', filename, ME.message);
    end
end

fprintf('\n--- Completato: %d file elaborati ---\n', processed_count);

% ================= HELPER FUNCTIONS =================

function data = extract_largest_array(S)
    fields = fieldnames(S);
    max_el = 0;
    data = [];
    for k = 1:numel(fields)
        val = S.(fields{k});
        if isnumeric(val) && numel(val) > max_el
            max_el = numel(val);
            data = val;
        end
    end
end