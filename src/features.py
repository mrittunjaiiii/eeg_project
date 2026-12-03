import numpy as np
import pywt


def extract_features(window, wavelet="db4", level=4):
    """Extract DWT and Hjorth features from one EEG window."""

    signal = np.asarray(window, dtype=float).flatten()

    if signal.size < 16:
        raise ValueError("The EEG window is too short for feature extraction.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("The EEG window contains missing or invalid values.")

    # Remove the average voltage from this window.
    signal = signal - np.mean(signal)

    # A short window may not support the requested wavelet level.
    max_level = pywt.dwt_max_level(
        data_len=len(signal),
        filter_len=pywt.Wavelet(wavelet).dec_len,
    )
    actual_level = min(level, max_level)

    if actual_level < 1:
        raise ValueError("The EEG window is too short for this wavelet.")

    # Multilevel discrete wavelet transform.
    coefficients = pywt.wavedec(
        signal,
        wavelet=wavelet,
        level=actual_level,
    )

    features = {}

    # Add log standard deviation, energy, and energy entropy
    # for each wavelet band.
    for band_number, band in enumerate(coefficients):
        band = np.asarray(band, dtype=float)
        name = f"band_{band_number}"

        features[f"{name}_log_std"] = float(
            np.log(np.std(band) + 1e-12)
        )

        energy = band**2
        total_energy = np.sum(energy)

        if total_energy > 0:
            proportions = energy / total_energy
            entropy = -np.sum(
                proportions * np.log(proportions + 1e-12)
            )
        else:
            entropy = 0.0

        features[f"{name}_energy"] = float(total_energy)
        features[f"{name}_entropy"] = float(entropy)

    # Hjorth activity, mobility, and complexity.
    activity = np.var(signal)
    first_derivative = np.diff(signal)
    second_derivative = np.diff(first_derivative)

    derivative_variance = (
        np.var(first_derivative) if first_derivative.size else 0.0
    )
    second_derivative_variance = (
        np.var(second_derivative) if second_derivative.size else 0.0
    )

    mobility = np.sqrt(
        derivative_variance / (activity + 1e-12)
    )
    derivative_mobility = np.sqrt(
        second_derivative_variance / (derivative_variance + 1e-12)
    )
    complexity = derivative_mobility / (mobility + 1e-12)

    features["hjorth_activity"] = float(activity)
    features["hjorth_mobility"] = float(mobility)
    features["hjorth_complexity"] = float(complexity)

    return features







if __name__ == "__main__":
    # Demo signal only; replace it with real EEG data later.
    sample_window = np.random.randn(128)

    result = extract_features(sample_window)

    for feature_name, value in result.items():
        print(f"{feature_name}: {value:.6f}")