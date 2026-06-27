% =========================================================================
% EEG FEATURE EXTRACTION PIPELINE - AD vs WT CLASSIFICATION
% =========================================================================
% Pipeline overview:
%   1. Load each animal's EEG signal (column 2)
%   2. Segment into 6-second epochs (6026 samples @ ~1014 Hz)
%   3. For each epoch × each frequency band, run 4 routes:
%       Route 1a: Bispectrum (bisp3cum) → statistical features
%       Route 1b: Bispectrum (compute_bispectrum) → BispRP/BispEn/BispMF
%       Route 2:  SSA → RC statistics + complexity measures + eigenfeatures
%       Route 3:  DWT → coefficient statistics + complexity measures
%       Route 4:  PSD → power statistics + complexity measures
%   4. Save one row per observation to features.csv + labels.csv
%
% Required .m files in same folder:
%   bisp3cum.m, toep.m, lagwind.m, genhurst.m
%   computeHjorth.m          (created below as helper)
%   computeSSAFeatures.m     (created below as helper)
%
% Required MATLAB Toolboxes:
%   Signal Processing, Wavelet, Predictive Maintenance
% =========================================================================

clear; clc;

% -------------------------------------------------------------------------
% GLOBAL CONSTANTS
% -------------------------------------------------------------------------
Fs          = 1.014e3;    % Sampling frequency (~1014 Hz)
num_rows    = 6026;       % Samples per 6-second segment
MAX_SAMPLES = 1048574;    % Max samples to load per file
SSA_M       = 1014;       % SSA window = 1 second (see prior analysis)
SSA_NUM_RC  = 4;          % Top 4 reconstructed components
BISP_MAXLAG = 100;        % Bispectrum max lag (samples)
BISP_EPOCHS = 200;        % Epochs for compute_bispectrum method
DWT_LEVEL   = 4;          % DWT decomposition level
DWT_WAVE    = 'db4';      % Wavelet type (db4 is standard for EEG)

% -------------------------------------------------------------------------
% FREQUENCY BANDS
% -------------------------------------------------------------------------
band_names  = {'Delta','Theta','Alpha','Beta','Gamma','Full'};
band_ranges = {[0.5,4],[4,8],[8,12],[13,30],[30,44],[0.1,100]};
num_bands   = length(band_names);

% -------------------------------------------------------------------------
% ANIMAL SOURCES
% -------------------------------------------------------------------------
sources = struct();
sources.AD.E12.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E12_sick_4months_no_headers.txt';
sources.AD.E13.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E13_sick_4months_no_headers.txt';
sources.AD.E14.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E14_data_no_headers.txt';
sources.AD.E15.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E15_sick_no_headers_4months.txt';
sources.AD.E16.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E16_sick_no_headers_4months.txt';
sources.AD.E17.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E17_sick_no_headers_4months.txt';
sources.AD.E18.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\E18_sick_no_headers_4months.txt';
sources.WT.S6.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S6_Cage6_Wild_Type_4Months.txt';
sources.WT.S1.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S1_Cage1_Wild_Type_4Months.txt';
sources.WT.S2.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S2_Cage2_Wild_Type_4Months.txt';
sources.WT.S7.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S7_Cage7_Wild_Type_4Months.txt';
sources.WT.S9.file  = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S9_Cage9_Wild_Type_4Months.txt';
sources.WT.S10.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S10_Cage10_Wild_Type_4Months.txt';
sources.WT.S11.file = 'C:\Users\yoavz\OneDrive\Desktop\Not kornit related\WT\S11_Cage11_Wild_Type_4Months.txt';

% -------------------------------------------------------------------------
% OUTPUT PATHS
% -------------------------------------------------------------------------
outputDir = 'C:\Users\yoavz\OneDrive\Desktop\Alzhimer Dieasese Research Central Folder\Everything Per Mouse\FeatureExtraction\';
if ~exist(outputDir,'dir'), mkdir(outputDir); end
features_csv = fullfile(outputDir, 'features.csv');
labels_csv   = fullfile(outputDir, 'labels.csv');

% =========================================================================
% BUILD COLUMN HEADER LIST
% (run once so we know the exact feature vector layout)
% =========================================================================
stat_names = {'Mean','Min','Max','Std','Var','Skew','Kurt','Median','Mode'};
num_stats  = length(stat_names);  % 9

% Route 1a: bisp3cum → 9 stats per band = 9 × 6 = 54 features
r1a_headers = buildHeaders('R1a_bisp3cum', band_names, stat_names);

% Route 1b: compute_bispectrum → BispRP/BispEn/BispMF per EEG-band (5)
%           + 9 stats per freq band (6) = 15 + 54 = 69 features
bisp_feat_names = {};
bisp_eeg_bands  = {'delta','theta','alpha','beta','gamma'}; % 5 EEG bands
for m = {'BispRP','BispEn','BispMF'}
    for bn = bisp_eeg_bands
        bisp_feat_names{end+1} = sprintf('R1b_%s_%s', m{1}, bn{1});
    end
end
r1b_stat_headers = buildHeaders('R1b_bisp_mag', band_names, stat_names);
r1b_headers = [bisp_feat_names, r1b_stat_headers];

% Route 2: SSA
%   Per band: 9 stats on RC_sum + 5 complexity + 3 Hjorth
%            + SSA_NUM_RC eigenvalues + SSA_NUM_RC×SSA_M eigenvector entries
%   Eigenvector features: mean of each of top-4 eigenvectors (4 values)
%   Total per band: 9+5+3+4+4 = 25; ×6 bands = 150
r2_per_band = [stat_names, ...
    {'CorrDim','ApproxEnt','LLE','HurstExp',...
     'Hjorth_Act','Hjorth_Mob','Hjorth_Comp',...
     'EigVal1','EigVal2','EigVal3','EigVal4',...
     'EigVec1_mean','EigVec2_mean','EigVec3_mean','EigVec4_mean'}];
r2_headers = buildHeaders('R2_SSA', band_names, r2_per_band);

% Route 3: DWT
%   Per band: 4 DWT levels × 9 stats + 5 complexity + 3 Hjorth = 36+8 = 44
dwt_level_names = {};
for lv = 1:DWT_LEVEL
    for st = stat_names
        dwt_level_names{end+1} = sprintf('d%d_%s', lv, st{1});
    end
end
r3_per_band = [dwt_level_names, ...
    {'CorrDim','ApproxEnt','LLE','HurstExp',...
     'Hjorth_Act','Hjorth_Mob','Hjorth_Comp'}];
r3_headers = buildHeaders('R3_DWT', band_names, r3_per_band);

% Route 4: PSD
%   Per band: 9 stats on PSD + 5 complexity + 3 Hjorth = 17 per band × 6
r4_per_band = [stat_names, ...
    {'CorrDim','ApproxEnt','LLE','HurstExp',...
     'Hjorth_Act','Hjorth_Mob','Hjorth_Comp'}];
r4_headers = buildHeaders('R4_PSD', band_names, r4_per_band);

% Meta columns
meta_headers = {'Group','Animal','Segment'};

all_headers = [meta_headers, r1a_headers, r1b_headers, r2_headers, r3_headers, r4_headers];
num_features = length(all_headers) - 3; % subtract meta

fprintf('Feature vector length per observation: %d\n', num_features);

% =========================================================================
% MAIN LOOP
% =========================================================================
all_feature_rows = {};  % cell accumulator — write to CSV at end
all_label_rows   = {};

groups   = fieldnames(sources);
obs_count = 0;

for g = 1:length(groups)
    groupName = groups{g};     % 'AD' or 'WT'
    animals   = fieldnames(sources.(groupName));

    for a = 1:length(animals)
        animalID = animals{a};
        filePath = sources.(groupName).(animalID).file;

        fprintf('\n[%s - %s] Loading...\n', groupName, animalID);

        % ---- Load signal ------------------------------------------------
        try
            raw = readmatrix(filePath);
        catch
            warning('Cannot read %s — skipping.', filePath); continue;
        end
        if size(raw,2) < 2
            warning('Too few columns in %s — skipping.', filePath); continue;
        end

        signal = raw(1:min(MAX_SAMPLES,end), 2);
        signal = signal(~isnan(signal));
        num_segs = ceil(length(signal) / num_rows);

        fprintf('   %d segments to process\n', num_segs);

        % ---- Segment loop -----------------------------------------------
        for s = 1:num_segs
            idx_s  = (s-1)*num_rows + 1;
            idx_e  = min(s*num_rows, length(signal));
            raw_seg = signal(idx_s:idx_e);

            if length(raw_seg) < 200
                continue;   % too short for any meaningful computation
            end

            fprintf('  Seg %d/%d ... ', s, num_segs);
            t_seg = tic;

            feat_row = [];  % numeric feature accumulator for this observation

            % ==============================================================
            % FILTER INTO ALL BANDS FIRST (avoid re-filtering per route)
            % ==============================================================
            filtered = cell(num_bands, 1);
            for b = 1:num_bands
                try
                    filtered{b} = bandpass(raw_seg, band_ranges{b}, Fs);
                catch
                    filtered{b} = raw_seg;   % fallback: unfiltered
                end
            end

            % ==============================================================
            % ROUTE 1a — bisp3cum bispectrum features
            % ==============================================================
            r1a_feats = [];
            for b = 1:num_bands
                try
                    % Use max lag = min(100, floor(seg_len/4)) for stability
                    ml = min(BISP_MAXLAG, floor(length(filtered{b})/4));
                    % Suppress bisp3cum plots during batch processing
                    [bisp_mat, ~, ~, ~] = bisp3cum(filtered{b}, Fs, ml, 'hamming', 'unbiased');
                    mag_flat = abs(bisp_mat(:));
                    r1a_feats = [r1a_feats, computeStats(mag_flat)];
                catch
                    r1a_feats = [r1a_feats, nan(1, num_stats)];
                end
            end
            feat_row = [feat_row, r1a_feats];

            % ==============================================================
            % ROUTE 1b — compute_bispectrum: BispRP/BispEn/BispMF + stats
            % ==============================================================
            r1b_feats = [];
            % BispRP/BispEn/BispMF use the Full-band signal with epochs
            try
                [B_avg, f1, f2] = computeBispectrumFast(filtered{6}, Fs, min(BISP_EPOCHS, floor(length(filtered{6})/10)));
                [BispRP, BispEn, BispMF] = extractBispectrumFeatures(B_avg, f1, f2);
                for m_name = {'BispRP','BispEn','BispMF'}
                    feat_struct = eval(m_name{1});
                    for bn = bisp_eeg_bands
                        v = feat_struct.(bn{1});
                        if isempty(v) || ~isfinite(v), v = NaN; end
                        r1b_feats = [r1b_feats, v];
                    end
                end
            catch
                r1b_feats = [r1b_feats, nan(1, 15)];
            end
            % + 9 stats on |B_avg| per band
            for b = 1:num_bands
                try
                    [B_b, f1b, f2b] = computeBispectrumFast(filtered{b}, Fs, min(50, floor(length(filtered{b})/10)));
                    r1b_feats = [r1b_feats, computeStats(abs(B_b(:)))];
                catch
                    r1b_feats = [r1b_feats, nan(1, num_stats)];
                end
            end
            feat_row = [feat_row, r1b_feats];

            % ==============================================================
            % ROUTE 2 — SSA features
            % ==============================================================
            r2_feats = [];
            for b = 1:num_bands
                sig_b = filtered{b};
                N_b   = length(sig_b);
                M_eff = min(SSA_M, floor(N_b/2) - 1);  % cap M to segment length

                try
                    % Run fast SSA (returns top SSA_NUM_RC components)
                    [RC_sum, lambda, RHO] = runSSA_route2(sig_b, M_eff, SSA_NUM_RC);

                    % Stats on the summed top-4 RC reconstruction
                    r2_feats = [r2_feats, computeStats(RC_sum)];

                    % Complexity on RC_sum
                    r2_feats = [r2_feats, computeComplexity(RC_sum, Fs)];

                    % Hjorth parameters on RC_sum
                    r2_feats = [r2_feats, computeHjorth(RC_sum, Fs)];

                    % Eigenvalue features (top SSA_NUM_RC values)
                    ev = lambda(1:min(SSA_NUM_RC,end))';
                    ev = padOrTrim(ev, SSA_NUM_RC);
                    r2_feats = [r2_feats, ev];

                    % Eigenvector summary: mean of each top eigenvector column
                    for k = 1:SSA_NUM_RC
                        if k <= size(RHO,2)
                            r2_feats = [r2_feats, mean(RHO(:,k))];
                        else
                            r2_feats = [r2_feats, NaN];
                        end
                    end

                catch
                    n_r2_per_band = num_stats + 4 + 3 + SSA_NUM_RC + SSA_NUM_RC;
                    r2_feats = [r2_feats, nan(1, n_r2_per_band)];
                end
            end
            feat_row = [feat_row, r2_feats];

            % ==============================================================
            % ROUTE 3 — DWT features
            % ==============================================================
            r3_feats = [];
            for b = 1:num_bands
                sig_b = filtered{b};
                try
                    % Decompose to DWT_LEVEL levels
                    [C, L] = wavedec(sig_b, DWT_LEVEL, DWT_WAVE);
                    for lv = 1:DWT_LEVEL
                        d = detcoef(C, L, lv);
                        r3_feats = [r3_feats, computeStats(d)];
                    end
                    % Complexity & Hjorth on the filtered signal itself
                    r3_feats = [r3_feats, computeComplexity(sig_b, Fs)];
                    r3_feats = [r3_feats, computeHjorth(sig_b, Fs)];
                catch
                    n_r3_per_band = DWT_LEVEL*num_stats + 4 + 3;
                    r3_feats = [r3_feats, nan(1, n_r3_per_band)];
                end
            end
            feat_row = [feat_row, r3_feats];

            % ==============================================================
            % ROUTE 4 — PSD features
            % ==============================================================
            r4_feats = [];
            for b = 1:num_bands
                sig_b = filtered{b};
                try
                    % Welch PSD
                    [psd_vals, ~] = pwelch(sig_b, hamming(min(512,length(sig_b))), [], [], Fs);
                    r4_feats = [r4_feats, computeStats(psd_vals)];
                    % Complexity & Hjorth on filtered signal
                    r4_feats = [r4_feats, computeComplexity(sig_b, Fs)];
                    r4_feats = [r4_feats, computeHjorth(sig_b, Fs)];
                catch
                    n_r4_per_band = num_stats + 4 + 3;
                    r4_feats = [r4_feats, nan(1, n_r4_per_band)];
                end
            end
            feat_row = [feat_row, r4_feats];

            % ==============================================================
            % ACCUMULATE ROW
            % ==============================================================
            obs_count = obs_count + 1;
            all_feature_rows{end+1} = feat_row;
            all_label_rows{end+1}   = groupName;

            fprintf('done (%.1f s) | obs #%d\n', toc(t_seg), obs_count);
        end % segment loop
    end % animal loop
end % group loop

% =========================================================================
% SAVE CSV FILES
% =========================================================================
fprintf('\nSaving features to CSV...\n');

% Features CSV
num_obs = length(all_feature_rows);

% Determine actual feature vector length from first valid row
feat_len = length(all_feature_rows{1});

% Build numeric matrix (NaN for any mismatched rows)
feat_matrix = nan(num_obs, feat_len);
for i = 1:num_obs
    row = all_feature_rows{i};
    n   = min(length(row), feat_len);
    feat_matrix(i, 1:n) = row(1:n);
end

% Build feature column names (numeric routes only, no meta)
feat_col_names = [r1a_headers, r1b_headers, r2_headers, r3_headers, r4_headers];

% Pad/trim header list to match matrix width
if length(feat_col_names) > feat_len
    feat_col_names = feat_col_names(1:feat_len);
elseif length(feat_col_names) < feat_len
    for k = length(feat_col_names)+1 : feat_len
        feat_col_names{k} = sprintf('Feature_%d', k);
    end
end

feat_table = array2table(feat_matrix, 'VariableNames', feat_col_names);
writetable(feat_table, features_csv);
fprintf('Features saved: %s\n', features_csv);

% Labels CSV
label_table = cell2table(all_label_rows', 'VariableNames', {'Class'});
writetable(label_table, labels_csv);
fprintf('Labels saved:   %s\n', labels_csv);

fprintf('\n=== Pipeline complete. %d observations extracted. ===\n', obs_count);


% =========================================================================
% =========================================================================
% LOCAL HELPER FUNCTIONS
% =========================================================================
% =========================================================================


% -------------------------------------------------------------------------
% buildHeaders — generate prefixed column name cell array
% -------------------------------------------------------------------------
function headers = buildHeaders(prefix, band_names, feature_names)
    headers = {};
    for b = 1:length(band_names)
        for f = 1:length(feature_names)
            headers{end+1} = sprintf('%s_%s_%s', prefix, band_names{b}, feature_names{f});
        end
    end
end


% -------------------------------------------------------------------------
% computeStats — 9 basic statistics on a vector
% Returns: [Mean, Min, Max, Std, Var, Skew, Kurt, Median, Mode]
% -------------------------------------------------------------------------
function s = computeStats(x)
    x = x(isfinite(x));
    if isempty(x)
        s = nan(1,9);
        return;
    end
    s = [ mean(x), min(x), max(x), std(x), var(x), ...
          skewness(x), kurtosis(x), median(x), mode(x) ];
end


% -------------------------------------------------------------------------
% computeComplexity — 4 nonlinear measures on a signal vector
% Returns: [CorrDim, ApproxEnt, LLE, HurstExp]
% -------------------------------------------------------------------------
function c = computeComplexity(x, Fs)
    x = x(:);
    c = nan(1,4);
    try
        c(1) = correlationDimension(x);          % Predictive Maintenance Toolbox
    catch; end
    try
        c(2) = approximateEntropy(x);            % Predictive Maintenance Toolbox
    catch; end
    try
        c(3) = lyapunovExponent(x, Fs);          % Predictive Maintenance Toolbox
    catch; end
    try
        c(4) = genhurst(x, 1, 19);              % genhurst.m (custom)
    catch; end
end


% -------------------------------------------------------------------------
% computeHjorth — Hjorth activity, mobility, complexity
% -------------------------------------------------------------------------
function h = computeHjorth(x, Fs)
    x = x(:);
    try
        dx  = diff(x) * Fs;        % first derivative (approximate)
        ddx = diff(dx) * Fs;       % second derivative

        act  = var(x);
        mob  = sqrt(var(dx) / (var(x) + eps));
        comp = sqrt(var(ddx) / (var(dx) + eps)) / (mob + eps);

        h = [act, mob, comp];
    catch
        h = nan(1,3);
    end
end


% -------------------------------------------------------------------------
% padOrTrim — ensure a vector is exactly length n (pad with NaN or trim)
% -------------------------------------------------------------------------
function v = padOrTrim(v, n)
    v = v(:)';
    if length(v) < n
        v = [v, nan(1, n-length(v))];
    else
        v = v(1:n);
    end
end


% -------------------------------------------------------------------------
% runSSA_route2 — fast SSA returning RC_sum, eigenvalues, eigenvectors
%
% Uses hankel() for trajectory matrix and eigs() for partial eigendecomp.
% Returns the sum of the top num_rc reconstructed components.
% -------------------------------------------------------------------------
function [RC_sum, lambda, RHO] = runSSA_route2(X, M, num_rc)
    X   = X(:);
    N   = length(X);
    L   = N - M + 1;

    if L < 2 || M < 2
        RC_sum = X;
        lambda = nan(num_rc,1);
        RHO    = nan(M, num_rc);
        return;
    end

    % Trajectory matrix via Hankel (vectorized, no loop)
    Y = hankel(X(1:L), X(L:N));   % L × M

    % Covariance
    C = Y' * Y / L;               % M × M

    % Partial eigendecomposition — only top num_rc eigenvectors
    num_rc = min(num_rc, M);
    opts.disp = 0;
    try
        [RHO, LAMBDA_mat] = eigs(C, num_rc, 'lm', opts);
        lambda = diag(LAMBDA_mat);
    catch
        [RHO, LAMBDA_mat] = eig(C);
        lambda = diag(LAMBDA_mat);
        [lambda, idx] = sort(lambda,'descend');
        RHO = RHO(:,idx);
        RHO = RHO(:,1:num_rc);
        lambda = lambda(1:num_rc);
    end

    % Sort descending
    [lambda, sidx] = sort(lambda,'descend');
    RHO = RHO(:,sidx);

    % Principal components for top num_rc modes
    PC = Y * RHO;   % L × num_rc

    % Reconstruct top num_rc components and sum them
    RC_sum = zeros(N, 1);
    for k = 1:num_rc
        back      = PC(:,k) * RHO(:,k)';     % L × M back-projection
        RC_sum    = RC_sum + antidiagMean(back, N, M, L);
    end
end


% -------------------------------------------------------------------------
% antidiagMean — anti-diagonal averaging for SSA reconstruction
% -------------------------------------------------------------------------
function out = antidiagMean(A, N, M, L)
    A_flip = A(end:-1:1, :);
    out    = zeros(N, 1);
    for n = 1:N
        d        = n - L;
        out(n)   = mean(diag(A_flip, d));
    end
end


% -------------------------------------------------------------------------
% computeBispectrumFast — epoch-based bispectrum (from BispectrumPerMouse)
% Simplified/vectorized version for feature extraction speed.
% -------------------------------------------------------------------------
function [B_avg, f1, f2] = computeBispectrumFast(eeg_signal, fs, num_epochs)
    eeg_signal   = eeg_signal(:);
    total_samples = length(eeg_signal);
    num_epochs   = max(1, min(num_epochs, floor(total_samples/10)));
    epoch_length = floor(total_samples / num_epochs);

    if epoch_length < 4
        B_avg = zeros(2,2);
        f1 = [0, fs/2]; f2 = f1;
        return;
    end

    eeg_data  = reshape(eeg_signal(1:epoch_length*num_epochs), epoch_length, num_epochs);
    f1        = (0 : floor(epoch_length/2)) * (fs / epoch_length);
    f2        = f1;
    num_freqs = length(f1);
    B_total   = zeros(num_freqs, num_freqs);

    % Pre-compute FFT for all epochs at once
    X_all = fft(eeg_data, epoch_length, 1);   % epoch_length × num_epochs

    for ep = 1:num_epochs
        X   = X_all(:, ep);
        B   = zeros(num_freqs, num_freqs);
        % Vectorized computation using index arithmetic
        for i = 1:num_freqs
            idx1 = i;
            for j = 1:num_freqs
                idx2 = j;
                idx3 = i + j - 1;
                if idx3 <= epoch_length
                    B(i,j) = X(idx1) * X(idx2) * conj(X(idx3));
                end
            end
        end
        B_total = B_total + abs(B);
    end

    B_avg = B_total / num_epochs;
    total = max(B_avg(:));
    if total > 0, B_avg = B_avg / total; end
end


% -------------------------------------------------------------------------
% extractBispectrumFeatures — compute BispRP, BispEn, BispMF per EEG band
% (from BispectrumPerMouse compute_bispectrum pipeline)
% -------------------------------------------------------------------------
function [BispRP, BispEn, BispMF] = extractBispectrumFeatures(B_avg, f1, f2)
    eeg_bands = struct('delta',[0.5,4],'theta',[4,8],'alpha',[8,13],...
                       'beta',[13,30],'gamma',[30,44]);
    BispRP = struct(); BispEn = struct(); BispMF = struct();
    band_list = fieldnames(eeg_bands);

    for b = 1:length(band_list)
        bnd   = band_list{b};
        rng   = eeg_bands.(bnd);
        i1    = (f1 >= rng(1)) & (f1 <= rng(2));
        i2    = (f2 >= rng(1)) & (f2 <= rng(2));
        mask  = ~(i1' & i2);       % off-diagonal region
        B_reg = B_avg .* mask;

        % BispRP
        BispRP.(bnd) = sum(abs(B_reg(:)));

        % BispEn
        P = (abs(B_reg).^3) / (sum(abs(B_reg(:)).^3) + eps);
        P(P==0) = 1;
        BispEn.(bnd) = -sum(P(:) .* log(P(:))) / numel(P);

        % BispMF
        B_pow = sum(abs(B_reg), 1);
        tot   = sum(B_pow);
        if tot == 0
            BispMF.(bnd) = NaN;
        else
            cum_pow = cumsum(B_pow);
            [cu, ui] = unique(cum_pow,'stable');
            BispMF.(bnd) = abs(interp1(cu, f2(ui), 0.5*tot, 'linear','extrap'));
        end
    end
end