% ================= CONFIGURAZIONE UTENTE =================
clear; clc;

% 1. Input/Output
SOURCE_FOLDER = 'Raw_SAM40_MAT'; 
OUTPUT_ROOT = 'BP+Notch+StdCh_SAM40_MAT';

% 2. Mappatura Task (Lowercase -> Folder Output)
keys = {'relax', 'arithmetic', 'stroop', 'mirror_image'};
values = {'Relax', 'Arithmetic_Stress', 'Stroop_Stress', 'Mirror_Image_Stress'};
TYPE_MAPPING = containers.Map(keys, values);

% 3. Parametri Tecnici
ORIGINAL_FS = 128;      % Frequenza di input
TARGET_FS = 128;        % Frequenza di output

% Finestra temporale
TRIAL_DURATION_KEEP = 20; % Secondi da tenere per OGNI trial (centrale)
SAMPLES_PER_SEGMENT = TARGET_FS * TRIAL_DURATION_KEEP; % 2500 campioni

% Indici Canali (MATLAB 1-based)
SELECTED_CHANNELS = [10, 25]; % T7 e T8

% Parametri Filtri
BP_FREQ = [4.0, 45.0];    % Hz
NOTCH_FREQ = [50.0, 60.0];        % Hz

% ================= PROGETTAZIONE FILTRI (R2025b compliant) =================
fprintf('--- Configurazione Filtri ---\n');

% 1. Filtro Notch (50-60Hz)
d_notch_50 = designfilt('bandstopiir', ...
    'FilterOrder', 4, ...
    'HalfPowerFrequency1', NOTCH_FREQ(1)-1, ...
    'HalfPowerFrequency2', NOTCH_FREQ(1)+1, ...
    'DesignMethod', 'butter', ...
    'SampleRate', ORIGINAL_FS);

d_notch_60 = designfilt('bandstopiir', ...
    'FilterOrder', 4, ...
    'HalfPowerFrequency1', NOTCH_FREQ(2)-1, ...
    'HalfPowerFrequency2', NOTCH_FREQ(2)+1, ...
    'DesignMethod', 'butter', ...
    'SampleRate', ORIGINAL_FS);

% 2. Filtro Bandpass (1-45 Hz)
d_bp = designfilt('bandpassiir', ...
    'FilterOrder', 6, ...
    'HalfPowerFrequency1', BP_FREQ(1), ...
    'HalfPowerFrequency2', BP_FREQ(2), ...
    'SampleRate', ORIGINAL_FS);

% ================= CATALOGAZIONE FILE =================
fprintf('--- Scansione e Raggruppamento File ---\n');
files = dir(fullfile(SOURCE_FOLDER, '*.mat'));

if isempty(files)
    error('Nessun file .mat trovato in %s', SOURCE_FOLDER);
end

% Struttura per mappare: DataMap(Task)(Subject) = {FileTrial1, FileTrial2, FileTrial3}
% Usiamo una struct nidificata piana per semplicità
file_registry = struct('task', {}, 'subject', {}, 'trial', {}, 'path', {}, 'filename', {});

for i = 1:length(files)
    fname = files(i).name;
    % Regex: {Tipo}_sub_{ID}_trial{Num}.mat
    pattern = '(.+?)_sub_(\d+)_trial(\d+)\.mat';
    tokens = regexpi(fname, pattern, 'tokens');
    
    if ~isempty(tokens)
        raw_type = lower(tokens{1}{1});
        sub_id = str2double(tokens{1}{2});
        trial_num = str2double(tokens{1}{3});
        
        % Normalizza nome task
        if isKey(TYPE_MAPPING, raw_type)
            task_key = TYPE_MAPPING(raw_type);
        else
            task_key = regexprep(raw_type, '(\<[a-z])', '${upper($1)}');
        end
        
        idx = length(file_registry) + 1;
        file_registry(idx).task = task_key;
        file_registry(idx).subject = sub_id;
        file_registry(idx).trial = trial_num;
        file_registry(idx).path = fullfile(files(i).folder, fname);
        file_registry(idx).filename = fname;
    end
end

% Trova combinazioni uniche Task-Soggetto
all_tasks = {file_registry.task};
all_subs = [file_registry.subject];
unique_keys = unique(strcat(all_tasks, '_S', string(all_subs)));

fprintf('Identificati %d gruppi (Soggetto-Task) unici.\n', length(unique_keys));

% ================= PROCESSING LOOP =================
processed_count = 0;

for k = 1:length(unique_keys)
    % Decodifica chiave per filtrare (es. serve solo per iterare, rifiltriamo la struct)
    % Metodo più robusto: iteriamo su Task unici e Soggetti unici
    % Ma qui usiamo un approccio diretto filtrando il registro
    
    % Prendiamo un "rappresentante" del gruppo k
    % (Nota: questo loop sulle chiavi stringa è solo per contare, facciamo un loop intelligente)
end

% Ottimizzazione Loop: Iteriamo per Task e poi per Soggetto
unique_tasks = unique({file_registry.task});

for t_idx = 1:length(unique_tasks)
    curr_task = unique_tasks{t_idx};
    
    % Filtra registro per questo task
    task_files = file_registry(strcmp({file_registry.task}, curr_task));
    unique_subjects = unique([task_files.subject]);
    
    % Crea cartella output task
    save_dir = fullfile(OUTPUT_ROOT, curr_task);
    if ~exist(save_dir, 'dir')
        mkdir(save_dir);
    end
    
    for s_idx = 1:length(unique_subjects)
        curr_sub = unique_subjects(s_idx);
        subject_str = sprintf('S%02d', curr_sub);
        
        fprintf('Processing %s - %s ... ', curr_task, subject_str);
        
        % Cerca i 3 trial
        segments = cell(1, 3);
        missing_trial = false;
        
        for tr = 1:3
            % Trova file nel registro
            mask = ([task_files.subject] == curr_sub) & ([task_files.trial] == tr);
            match = task_files(mask);
            
            if isempty(match)
                fprintf('[MISSING Trial %d] SKIP.\n', tr);
                missing_trial = true;
                break;
            end
            
            % --- Caricamento e Processing Singolo Trial ---
            try
                raw = load_and_orient(match(1).path);
                
                % 1. Selezione Canali
                if size(raw, 1) < max(SELECTED_CHANNELS)
                    error('Canali insufficienti (%d)', size(raw, 1));
                end
                sig = raw(SELECTED_CHANNELS, :);
                
                % 2. Filtri (Notch + BP) su TUTTO il segnale
                sig = filtfilt(d_bp, sig')';
                sig = filtfilt(d_notch_50, sig')';
                sig = filtfilt(d_notch_60, sig')';
                
                % 3. Resample (128 -> 125 Hz)
                [p, q] = rat(TARGET_FS / ORIGINAL_FS);
                sig_res = resample(sig', p, q)';
                
                % 4. Estrazione 20s Centrali
                n_curr = size(sig_res, 2);
                if n_curr < SAMPLES_PER_SEGMENT
                    error('Trial troppo corto (%d samples) per estrarne %d', n_curr, SAMPLES_PER_SEGMENT);
                end
                
                % Calcolo indici centrali
                start_idx = floor((n_curr - SAMPLES_PER_SEGMENT) / 2) + 1;
                end_idx = start_idx + SAMPLES_PER_SEGMENT - 1;
                
                segments{tr} = sig_res(:, start_idx:end_idx);
                
            catch ME
                fprintf('[ERR %s]: %s\n', match(1).filename, ME.message);
                missing_trial = true;
                break;
            end
        end
        
        if missing_trial
            continue;
        end
        
        % --- Unione dei 3 Segmenti ---
        % Concatenazione lungo la dimensione tempo (dim 2)
        full_data = [segments{1}, segments{2}, segments{3}];

        % Controllo finale shape (Dovrebbe essere Canali x 7500)
        expected_samples = SAMPLES_PER_SEGMENT * 3;
        if size(full_data, 2) ~= expected_samples
            fprintf('[WARN] Shape anomala: %dx%d\n', size(full_data));
        end

        % Standardizzazione
        for ch = 1:size(full_data, 1)
            ch_mean = mean(full_data(ch, :));
            ch_std = std(full_data(ch, :));
            full_data(ch, :) = (full_data(ch, : ) - ch_mean) / (ch_std + 1e-6);
        end

        % --- Salvataggio ---
        out_path = fullfile(save_dir, [subject_str, '.mat']);
        
        % Cast a double e salva
        data = double(full_data);
        save(out_path, 'data');
        
        fprintf('[OK] -> %s\n', fullfile(curr_task, [subject_str, '.mat']));
        processed_count = processed_count + 1;
        
    end
end

fprintf('\n--- Completato: %d soggetti elaborati correttamente ---\n', processed_count);


% ================= HELPER FUNCTIONS =================

function data = load_and_orient(filepath)
    S = load(filepath);
    % Estrae variabile numerica più grande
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
    
    if isempty(data)
        error('Nessun dato trovato');
    end
    
    % Assicura (Canali x Tempo)
    % Se (Tempo x Canali) -> Trasponi
    [d1, d2] = size(data);
    if d1 > d2
        data = data';
    end
end