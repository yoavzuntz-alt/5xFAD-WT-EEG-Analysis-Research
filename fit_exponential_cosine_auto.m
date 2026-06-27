% =========================================================================
% LOCAL FUNCTION: fit_exponential_cosine_auto
% =========================================================================
% Fits the model:
%   y(t) = A * exp(-k*t) .* cos(2*pi/T * t + C) + D
%
% APPROACH (same algorithm as in the original .mlx files):
%   1. Estimate D from mean of signal.
%   2. Estimate A from peak-to-peak of detrended signal.
%   3. Estimate k by fitting an exponential to envelope peak heights.
%   4. Estimate T (period) from the dominant FFT frequency.
%   5. Estimate C (phase) from cross-correlation with a reference cosine.
%   6. Refine A, k, C, D simultaneously with lsqcurvefit (T held fixed).
%
% Inputs:
%   x — time vector (column), seconds
%   y — signal vector (column), amplitude
%
% Outputs:
%   A        — fitted amplitude
%   k        — fitted exponential decay rate (1/s)
%   T        — period (s), estimated from FFT, held fixed during fit
%   C        — fitted phase offset (radians)
%   D        — fitted DC offset
%   fitted_y — model evaluated at x with fitted parameters
%   rmse     — root mean square error of the fit
% =========================================================================
function [A, k, T, C, D, fitted_y, rmse] = fit_exponential_cosine_auto(x, y)
    x = x(:);
    y = y(:);

    % --- Step 1: Estimate vertical DC shift D ----------------------------
    D_est = mean(y);

    % --- Step 2: Detrend and estimate amplitude A ------------------------
    y_detrended = y - D_est;
    A_est = (max(y_detrended) - min(y_detrended)) / 2;
    if A_est == 0, A_est = 1e-6; end   % guard against flat signal

    % --- Step 3: Estimate decay rate k from envelope peaks ---------------
    % Find local maxima of |detrended signal|, fit log-linear decay
    [pks, locs] = findpeaks(abs(y_detrended), ...
        'MinPeakDistance', max(1, round(length(y) / 10)));

    if numel(locs) >= 2
        try
            fit_env = fit(x(locs), log(pks + eps), 'poly1');
            k_est = max(0, -fit_env.p1);   % enforce non-negative decay
        catch
            k_est = 0.05;   % fallback if envelope fit fails
        end
    else
        k_est = 0.05;       % fallback: weak decay
    end

    % --- Step 4: Estimate period T from dominant FFT frequency -----------
    y_for_fft = y_detrended - mean(y_detrended);
    N_fft     = length(y_for_fft);
    Y_fft     = abs(fft(y_for_fft));
    Y_fft     = Y_fft(1:floor(N_fft / 2));

    if length(Y_fft) > 1
        [~, idx] = max(Y_fft(2:end));   % skip DC bin
        freq_est = idx / (max(x) - min(x) + eps);
        T_est    = 1 / max(freq_est, 1e-6);   % guard division by zero
    else
        T_est = max(x) - min(x);   % fallback: period = signal duration
    end

    % --- Step 5: Estimate phase C via cross-correlation ------------------
    cosine_ref  = cos(2 * pi * x / T_est);
    [corr_vals, lags] = xcorr(y_detrended, cosine_ref);
    [~, max_idx]      = max(corr_vals);
    lag_at_max        = lags(max_idx);
    C_est = -2 * pi * lag_at_max / length(x);

    % --- Step 6: Refine A, k, C, D with lsqcurvefit (T fixed) ----------
    % T is held constant at T_est — fixing it stabilises convergence.
    % The model is parameterised as [A, k, C, D] (4 free parameters).
    model_fun = @(params, x) ...
        params(1) .* exp(-params(2) .* x) .* cos(2*pi/T_est .* x + params(3)) + params(4);

    initial_params = [A_est, k_est, C_est, D_est];

    options = optimset('Display', 'off', 'MaxIter', 1000, 'TolFun', 1e-8, 'TolX', 1e-8);

    try
        fitted_params = lsqcurvefit(model_fun, initial_params, x, y, [], [], options);
    catch
        % If lsqcurvefit fails, return initial estimates
        fitted_params = initial_params;
    end

    % --- Extract parameters ----------------------------------------------
    A = fitted_params(1);
    k = fitted_params(2);
    C = fitted_params(3);
    D = fitted_params(4);
    T = T_est;   % period held fixed from FFT estimate

    % --- Evaluate model and compute RMSE ---------------------------------
    fitted_y = model_fun(fitted_params, x);
    rmse     = sqrt(mean((y - fitted_y).^2));
end