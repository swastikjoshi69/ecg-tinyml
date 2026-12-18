
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks


def detect_rpeaks(signal, fs):
    """
    Educational Pan-Tompkins-style R-peak detector.

    Parameters:
        signal: One-dimensional ECG signal
        fs: Sampling frequency in Hz

    Returns:
        NumPy array containing detected R-peak sample positions.
    """

    # --------------------------------
    # Input validation
    # --------------------------------

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")

    if fs <= 30:
        raise ValueError("Sampling frequency must be greater than 30 Hz.")

    if len(signal) < 2 * fs:
        raise ValueError("ECG signal must be at least 2 seconds long.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("ECG signal contains invalid values.")

    # --------------------------------
    # Stage 1: Bandpass filtering
    # --------------------------------

    sos = butter(
        2,
        [5, 15],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filtered = sosfiltfilt(sos, signal)

    # --------------------------------
    # Stage 2: Derivative
    # --------------------------------

    derivative = np.diff(
        filtered,
        prepend=filtered[0]
    ) * fs

    # --------------------------------
    # Stage 3: Squaring
    # --------------------------------

    squared = derivative ** 2

    # --------------------------------
    # Stage 4: Moving window integration
    # --------------------------------

    window_size = int(0.150 * fs)

    window = np.ones(window_size) / window_size

    integrated = np.convolve(
        squared,
        window,
        mode="same"
    )

    # --------------------------------
    # Find candidate peaks
    # --------------------------------

    candidates, _ = find_peaks(
        integrated,
        distance=int(0.200 * fs)
    )

    if len(candidates) == 0:
        return np.array([], dtype=int)

    # --------------------------------
    # Initialise signal and noise peaks
    # --------------------------------

    first_section = candidates[
        candidates < int(2 * fs)
    ]

    if len(first_section) == 0:
        first_section = candidates[:min(5, len(candidates))]

    signal_peak = np.max(integrated[first_section])

    noise_peak = np.median(integrated[first_section])

    threshold = noise_peak + 0.25 * (
        signal_peak - noise_peak
    )

    # --------------------------------
    # Stage 5: Adaptive thresholding
    # --------------------------------

    accepted = []

    for peak in candidates:

        peak_value = integrated[peak]

        if peak_value > threshold:

            accepted.append(peak)

            signal_peak = (
                0.125 * peak_value
                + 0.875 * signal_peak
            )

        else:

            noise_peak = (
                0.125 * peak_value
                + 0.875 * noise_peak
            )

        threshold = noise_peak + 0.25 * (
            signal_peak - noise_peak
        )

    # --------------------------------
    # R-peak position refinement
    # --------------------------------

    rpeaks = []

    search_radius = int(0.050 * fs)

    for peak in accepted:

        start = max(
            0,
            peak - search_radius
        )

        end = min(
            len(filtered),
            peak + search_radius + 1
        )

        if start < end:

            r_position = start + np.argmax(
                np.abs(filtered[start:end])
            )

            # Important: save the detected position
            rpeaks.append(r_position)

    # --------------------------------
    # Remove detections closer than 200 ms
    # --------------------------------

    final_peaks = []

    minimum_gap = int(0.200 * fs)

    for peak in rpeaks:

        if (
            not final_peaks
            or peak - final_peaks[-1] >= minimum_gap
        ):

            final_peaks.append(peak)

    # --------------------------------
    # Return detected R-peak positions
    # --------------------------------

    return np.array(final_peaks, dtype=int)
