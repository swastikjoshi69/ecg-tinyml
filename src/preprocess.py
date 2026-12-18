
import numpy as np
from scipy.signal import butter, sosfiltfilt


def clean(signal, fs):
    """
    Clean ECG signal using a Butterworth bandpass filter.

    Parameters:
        signal: ECG signal (1D or 2D NumPy array)
        fs: Sampling frequency in Hz

    Returns:
        Filtered ECG signal
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim not in (1, 2):
        raise ValueError("Signal must be a 1D or 2D array.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values.")

    if fs <= 80:
        raise ValueError("Sampling frequency must be greater than 80 Hz.")

    # Design a 4th-order Butterworth bandpass filter
    sos = butter(
        4,
        [0.5, 40],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    # Apply zero-phase filtering
    filtered_signal = sosfiltfilt(sos, signal, axis=0)

    return filtered_signal
