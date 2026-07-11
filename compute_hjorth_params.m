%% =========================================================================
%% HJORTH PARAMETERS EXTRACTION PIPELINE PER MOUSE / SEGMENT / BAND
%% =========================================================================

clear; clc;

% -------------------------------------------------------------------------
% GLOBAL CONSTANTS & PARAMETERS
% -------------------------------------------------------------------------
Fs          = 1.014e3;    % Sampling frequency (~1014 Hz)
num_rows    = 6026;       % Samples per 6-second segment
MAX_SAMPLES = 1048574;    % Limit max samples to load per file if needed

% -------------------------------------------------------------------------
% FREQUENCY BANDS SETUP
% -------------------------------------------------------------------------
band_names  = {'Delta', 'Theta', 'Alpha', 'Beta', 'Gamma', 'FullSpectrum'};
band_ranges = {[0.5, 4], [4, 8], [8, 12], [13, 30], [30, 44], [0.1, 100]};
num_bands   = length(band_names);

% -------------------------------------------------------------------------
% DATA SOURCES (AD & WT ANIMALS)
% -------------------------------------------------------------------------
sources = struct();
sources.AD.E12.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E12_sick_4months_no_headers.txt';
sources.AD.E13.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E13_sick_4months_no_headers.txt';
sources.AD.E14.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E14_data_no_headers.txt';
sources.AD.E15.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E15_sick_no_headers_4months.txt';
sources.AD.E16.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E16_sick_no_headers_4months.txt';
sources.AD.E17.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E17_sick_no_headers_4months.txt';
sources.AD.E18.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E18_sick_no_headers_4months.txt';

sources.WT.S1.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S1_Cage1_Wild_Type_4Months.txt';
sources.WT.S2.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S2_Cage2_Wild_Type_4Months.txt';
sources.WT.S6.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S6_Cage6_Wild_Type_4Months.txt';
sources.WT.S7.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S7_Cage7_Wild_Type_4Months.txt';
sources.WT.S9.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S9_Cage9_Wild_Type_4Months.txt';
sources.WT.S10.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S10_Cage10_Wild_Type_4Months.txt';
sources.WT.S11.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S11_Cage11_Wild_Type_4Months.txt';

% -------------------------------------------------------------------------
% ROOT OUTPUT DIRECTORY
% -------------------------------------------------------------------------
baseOutputDir = 'C:\Users\yoavz\OneDrive\Desktop\Alzhimer Dieasese Research Central Folder\Everything Per Mouse\HjorthParameters\';

% =========================================================================
% PROCESSING PIPELINE LOOP
% =========================================================================
groups = fieldnames(sources);

for g = 1:length(groups)
    groupName = groups{g}; 
    animals   = fieldnames(sources.(groupName));
    
    % Dynamic directory per group (AD / WT)
    groupDir = fullfile(baseOutputDir, groupName);
    if ~exist(groupDir, 'dir'), mkdir(groupDir); end
    
    for a = 1:length(animals)
        animalID = animals{a};
        filePath = sources.(groupName).(animalID).file;
        
        fprintf('Processing Group: %s | Mouse: %s... \n', groupName, animalID);
        
        % Check file existence
        if ~exist(filePath, 'file')
            warning('File not found for %s: %s. Skipping.', animalID, filePath);
            continue;
        end
        
        % Load raw dataset
        try
            raw_data = readmatrix(filePath);
        catch
            warning('Failed to read matrix for %s. Skipping.', animalID);
            continue;
        end
        
        % Extract Column 2 (EEG signal) & drop missing entries
        if size(raw_data, 2) < 2
            warning('Invalid format in %s (missing column 2). Skipping.', animalID);
            continue;
        end
        
        signal = raw_data(1:min(MAX_SAMPLES, end), 2);
        signal = signal(~isnan(signal));
        
        % Calculate total 6-second segments available
        num_segs = floor(length(signal) / num_rows);
        if num_segs == 0
            warning('Signal length too short for analysis on mouse %s.', animalID);
            continue;
        end
        
        % Pre-allocate cell array for accumulating features cleanly
        % Rows: segments x bands. Columns: Segment#, Band, Activity, Mobility, Complexity
        mouse_features = cell(num_segs * num_bands, 5);
        row_idx = 1;
        
        % Process Segments
        for s = 1:num_segs
            idx_start = (s-1) * num_rows + 1;
            idx_end   = s * num_rows;
            raw_seg   = signal(idx_start:idx_end);
            
            % Process Bands
            for b = 1:num_bands
                b_name  = band_names{b};
                b_range = band_ranges{b};
                
                % Step 1: Filter segment to current band
                try
                    filtered_seg = bandpass(raw_seg, b_range, Fs);
                catch
                    % Fallback to unfiltered segment if filtering fails (e.g., edge frequencies)
                    filtered_seg = raw_seg; 
                end
                
                % Step 2: Compute Hjorth parameters using the custom function
                h_vals = computeHjorth(filtered_seg, Fs);
                
                % Step 3: Accumulate data with clear annotations
                mouse_features{row_idx, 1} = s;             % Segment ID
                mouse_features{row_idx, 2} = b_name;        % Band Name
                mouse_features{row_idx, 3} = h_vals(1);     % Activity
                mouse_features{row_idx, 4} = h_vals(2);     % Mobility
                mouse_features{row_idx, 5} = h_vals(3);     % Complexity
                
                row_idx = row_idx + 1;
            end
        end
        
        % Convert cell arrays into annotated Tables
        headers = {'Segment', 'Band', 'Hjorth_Activity', 'Hjorth_Mobility', 'Hjorth_Complexity'};
        outputTable = cell2table(mouse_features, 'VariableNames', headers);
        
        % Define structured output location: .../HjorthParameters/{AD|WT}/{MouseID}_Hjorth_Features.csv
        csvFileName = fullfile(groupDir, sprintf('%s_Hjorth_Features.csv', animalID));
        writetable(outputTable, csvFileName);
        
        fprintf('Saved structured results to: %s\n\n', csvFileName);
    end
end

fprintf('=========================================================================\n');
fprintf('  Hjorth parameters processing complete for all groups and subjects!    \n');
fprintf('=========================================================================\n');


%% =========================================================================
%% LOCAL HELPER FUNCTIONS
%% =========================================================================

function h = computeHjorth(x, Fs)
% Calculates the classic Hjorth Parameters: Activity, Mobility, and Complexity
    x = x(:);
    try
        dx  = diff(x) * Fs;        % First derivative approximation
        ddx = diff(dx) * Fs;       % Second derivative approximation

        act  = var(x);
        mob  = sqrt(var(dx) / (var(x) + eps));
        comp = sqrt(var(ddx) / (var(dx) + eps)) / (mob + eps);

        h = [act, mob, comp];
    catch
        h = nan(1,3);
    end
end