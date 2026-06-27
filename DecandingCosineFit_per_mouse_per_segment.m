% =========================================================================
% DECAYING COSINE FIT — PER SEGMENT PER MOUSE (BATCH MODE)
% =========================================================================
%
% DROP-IN REPLACEMENT for:
%   DecandingCosineFit_ComplexMethod_batch_mode.mlx
%   DecandingCosineFit_ComplexMethod_batch_mode2.mlx
%
% KEY CHANGES vs original scripts:
%   1. Fits each INDIVIDUAL 6026-sample segment from each mouse file,
%      NOT the cross-animal averaged signal.
%   2. NO figures or .fig files are saved — replaced entirely by CSV output.
%   3. Two CSV files per mouse per band are saved:
%        (a) fit_parameters.csv  — one row per segment with [A, k, T, C, D, RMSE]
%        (b) segment_vectors.csv — columns: [Time | OriginalSignal | FittedSignal]
%             where each set of 3 columns corresponds to one segment.
%
% MODEL: y(t) = A * exp(-k*t) .* cos(2*pi/T * t + C) + D
%   A = amplitude
%   k = exponential decay rate
%   T = period of cosine (seconds)
%   C = phase offset (radians)
%   D = vertical DC shift
%
% FITTING METHOD: lsqcurvefit with auto-initialized parameters
%   (same method as fit_exponential_cosine_auto in the original scripts)
%   T is estimated from FFT dominant frequency and held fixed during fitting.
%   A, k, C, D are optimized by Levenberg-Marquardt via lsqcurvefit.
%
% OUTPUT STRUCTURE (under base output dir):
%   .../DecayingCosineFit/
%       AD_E12/
%           AD_E12_Delta_fit_parameters.csv
%           AD_E12_Delta_segment_vectors.csv
%           AD_E12_Theta_fit_parameters.csv
%           AD_E12_Theta_segment_vectors.csv
%           ... (one pair per frequency band)
%       AD_E13/
%           ...
%       WT_S1/
%           ...
%
% SEGMENT VECTORS CSV column layout (repeating block of 3 per segment):
%   Seg001_Time | Seg001_Original | Seg001_Fitted |
%   Seg002_Time | Seg002_Original | Seg002_Fitted | ...
%
% FIT PARAMETERS CSV columns:
%   Segment | A | k | T | C | D | RMSE | FitStatus
%
% =========================================================================

clear; clc;

% =========================================================================
% CONFIGURATION — edit these values to change behaviour
% =========================================================================

% Sampling frequency of the recording system
Fs = 1.014e3;   % ~1014 Hz

% Segment length in samples (6 seconds @ 1014 Hz)
num_rows = 6026;

% Maximum samples to load from each file
MAX_SAMPLES = 1048574;

% Base output directory (all results go here in sub-folders)
outputRoot = 'C:\Users\yoavz\OneDrive\Desktop\Alzhimer Dieasese Research Central Folder\Everything Per Mouse\DecayingCosineFit';

% Frequency band definitions [low_Hz, high_Hz]
% Each band is processed independently for every segment
band_names  = {'Delta', 'Theta', 'Alpha', 'Beta', 'Gamma', 'Full'};
band_ranges = {[0.5, 4], [4, 8], [8, 12], [13, 30], [30, 44], [0.1, 100]};

% =========================================================================
% ANIMAL FILE SOURCES
% =========================================================================
sources = struct();

% AD (5xFAD Alzheimer's Disease model) animals
sources.AD.E12.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E12_sick_4months_no_headers.txt';
sources.AD.E13.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E13_sick_4months_no_headers.txt';
sources.AD.E14.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E14_data_no_headers.txt';
sources.AD.E15.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E15_sick_no_headers_4months.txt';
sources.AD.E16.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E16_sick_no_headers_4months.txt';
sources.AD.E17.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E17_sick_no_headers_4months.txt';
sources.AD.E18.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E18_sick_no_headers_4months.txt';

% WT (Wild Type) animals
sources.WT.S6.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S6_Cage6_Wild_Type_4Months.txt';
sources.WT.S1.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S1_Cage1_Wild_Type_4Months.txt';
sources.WT.S2.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S2_Cage2_Wild_Type_4Months.txt';
sources.WT.S7.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S7_Cage7_Wild_Type_4Months.txt';
sources.WT.S9.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S9_Cage9_Wild_Type_4Months.txt';
sources.WT.S10.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S10_Cage10_Wild_Type_4Months.txt';
sources.WT.S11.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S11_Cage11_Wild_Type_4Months.txt';

% =========================================================================
% CREATE OUTPUT ROOT
% =========================================================================
if ~exist(outputRoot, 'dir')
    mkdir(outputRoot);
end

% =========================================================================
% MAIN LOOP — Groups → Animals → Bands → Segments
% =========================================================================
groups = fieldnames(sources);

for g = 1:length(groups)
    groupName = groups{g};          % 'AD' or 'WT'
    animals   = fieldnames(sources.(groupName));

    for a = 1:length(animals)
        animalID = animals{a};      % e.g. 'E12' or 'S1'
        filePath = sources.(groupName).(animalID).file;

        fprintf('\n[%s - %s] Loading file...\n', groupName, animalID);

        % -----------------------------------------------------------------
        % 1. LOAD RAW EEG SIGNAL
        % -----------------------------------------------------------------
        try
            EEG_raw = readmatrix(filePath);
        catch
            warning('Could not read: %s — Skipping animal.', filePath);
            continue;
        end

        if size(EEG_raw, 2) < 2
            warning('File has fewer than 2 columns: %s — Skipping.', filePath);
            continue;
        end

        % Extract EEG channel (column 2), cap length, remove NaNs
        signal = EEG_raw(1:min(MAX_SAMPLES, end), 2);
        signal = signal(~isnan(signal));

        num_samples = length(signal);
        num_segs    = ceil(num_samples / num_rows);

        fprintf('   Signal: %d samples | %d segments of %d samples (~%.2f s each)\n', ...
            num_samples, num_segs, num_rows, num_rows / Fs);

        % -----------------------------------------------------------------
        % 2. SEGMENT THE SIGNAL
        %    Each segment is num_rows samples long.
        %    The last segment may be shorter — it is still processed.
        % -----------------------------------------------------------------
        segments = cell(1, num_segs);
        for s = 1:num_segs
            idx_start   = (s - 1) * num_rows + 1;
            idx_end     = min(s * num_rows, num_samples);
            segments{s} = signal(idx_start:idx_end);
        end

        % -----------------------------------------------------------------
        % 3. CREATE PER-ANIMAL OUTPUT FOLDER
        % -----------------------------------------------------------------
        animal_dir = fullfile(outputRoot, [groupName '_' animalID]);
        if ~exist(animal_dir, 'dir')
            mkdir(animal_dir);
        end

        % -----------------------------------------------------------------
        % 4. LOOP OVER FREQUENCY BANDS
        % -----------------------------------------------------------------
        for b = 1:length(band_names)
            bName      = band_names{b};
            freq_range = band_ranges{b};

            fprintf('   Band: %s [%.1f–%.1f Hz] — fitting %d segments...\n', ...
                bName, freq_range(1), freq_range(2), num_segs);

            % Pre-allocate parameter table rows (collected, saved at end)
            % Columns: Segment, A, k, T, C, D, RMSE, FitStatus
            param_rows = cell(num_segs, 8);

            % Pre-allocate vector matrix:
            % Each segment contributes 3 columns: Time | Original | Fitted
            % All padded to num_rows rows with NaN for the short last segment
            cols_per_seg  = 3;   % Time, Original, Fitted
            total_vec_cols = num_segs * cols_per_seg;
            vec_matrix    = NaN(num_rows, total_vec_cols);
            vec_headers   = cell(1, total_vec_cols);

            for s = 1:num_segs
                raw_seg = segments{s};
                seg_len = length(raw_seg);
                seg_label = sprintf('Seg%04d', s);

                % Build column header names for this segment's 3 columns
                col_base = (s - 1) * cols_per_seg;
                vec_headers{col_base + 1} = [seg_label '_Time'];
                vec_headers{col_base + 2} = [seg_label '_Original'];
                vec_headers{col_base + 3} = [seg_label '_Fitted'];

                % Skip segments that are too short to fit meaningfully
                if seg_len < 50
                    param_rows(s, :) = {s, NaN, NaN, NaN, NaN, NaN, NaN, 'TooShort'};
                    continue;
                end

                % -- Band-pass filter the segment --------------------------
                try
                    filtered_seg = bandpass(raw_seg, freq_range, Fs);
                catch ME
                    warning('Bandpass failed Seg %d %s: %s', s, bName, ME.message);
                    param_rows(s, :) = {s, NaN, NaN, NaN, NaN, NaN, NaN, 'FilterFailed'};
                    continue;
                end

                % -- Build time axis for this segment ----------------------
                % Time runs from 0 to (seg_len-1)/Fs seconds
                t = (0 : seg_len - 1)' / Fs;   % column vector, seconds

                % -- Fit decaying cosine -----------------------------------
                try
                    [A, k, T, C, D, fitted_y, rmse] = fit_exponential_cosine_auto(t, filtered_seg);
                    fit_status = 'OK';
                catch ME
                    warning('Fit failed Seg %d %s: %s', s, bName, ME.message);
                    A = NaN; k = NaN; T = NaN; C = NaN; D = NaN;
                    fitted_y = NaN(seg_len, 1);
                    rmse = NaN;
                    fit_status = 'FitFailed';
                end

                % -- Store fit parameters ----------------------------------
                param_rows(s, :) = {s, A, k, T, C, D, rmse, fit_status};

                % -- Store vectors into pre-allocated matrix ---------------
                % Fill from row 1 to seg_len; rows seg_len+1:num_rows stay NaN
                vec_matrix(1:seg_len, col_base + 1) = t;
                vec_matrix(1:seg_len, col_base + 2) = filtered_seg;
                vec_matrix(1:seg_len, col_base + 3) = fitted_y;

                fprintf('      Seg %04d/%04d | A=%.4f k=%.4f T=%.4f C=%.4f D=%.4f RMSE=%.4f [%s]\n', ...
                    s, num_segs, A, k, T, C, D, rmse, fit_status);

            end % segment loop

            % -- Save fit_parameters.csv for this animal × band -----------
            param_table = cell2table(param_rows, ...
                'VariableNames', {'Segment','A','k','T','C','D','RMSE','FitStatus'});

            params_csv = fullfile(animal_dir, ...
                sprintf('%s_%s_%s_fit_parameters.csv', groupName, animalID, bName));
            writetable(param_table, params_csv);
            fprintf('      Saved parameters: %s\n', params_csv);

            % -- Save segment_vectors.csv for this animal × band ----------
            vec_table = array2table(vec_matrix, 'VariableNames', vec_headers);

            vectors_csv = fullfile(animal_dir, ...
                sprintf('%s_%s_%s_segment_vectors.csv', groupName, animalID, bName));
            writetable(vec_table, vectors_csv);
            fprintf('      Saved vectors:    %s\n', vectors_csv);

        end % band loop

        fprintf('[%s - %s] All bands complete.\n', groupName, animalID);

    end % animal loop
end % group loop

fprintf('\n=== All processing complete. Results saved to:\n    %s\n', outputRoot);

