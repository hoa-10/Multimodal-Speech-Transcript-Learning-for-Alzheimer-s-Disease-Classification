from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SAMPLE_RATE = 16000


EVENTS = [
    {
        "name": "long_pause_dropout",
        "start": 2.0,
        "end": 2.8,
        "description": "Amplitude drops almost to silence, simulating abnormal long pause.",
    },
    {
        "name": "repetition_burst",
        "start": 5.0,
        "end": 5.8,
        "description": "Repeated syllable-like pulses, simulating stuck/repeated speech.",
    },
    {
        "name": "voice_tremor_noise",
        "start": 8.0,
        "end": 8.8,
        "description": "Frequency modulation plus noise, simulating unstable voice quality.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/event_fault_visuals")
    parser.add_argument("--duration", type=float, default=12.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t, signal = build_signal(duration=args.duration, sample_rate=SAMPLE_RATE)
    np.save(output_dir / "synthetic_three_event_signal.npy", signal)
    write_event_metadata(output_dir / "events.csv")

    plot_waveform(t, signal, output_dir / "waveform_with_events.png")
    plot_spectrogram_heatmap(signal, output_dir / "heatmap_spectrogram.png")
    plot_fft(signal, SAMPLE_RATE, output_dir / "fft_full_signal.png", "Full Signal FFT")
    plot_event_ffts(signal, output_dir)

    print(f"Saved event fault visuals to: {output_dir.resolve()}")


def build_signal(duration: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    t = np.arange(0, duration, 1 / sample_rate)

    envelope = 0.55 + 0.2 * np.sin(2 * np.pi * 1.7 * t)
    base = (
        0.45 * np.sin(2 * np.pi * 180 * t)
        + 0.24 * np.sin(2 * np.pi * 360 * t)
        + 0.12 * np.sin(2 * np.pi * 720 * t)
    )
    signal = envelope * base + 0.015 * rng.normal(size=t.shape)

    signal = inject_long_pause(signal, EVENTS[0]["start"], EVENTS[0]["end"], sample_rate)
    signal = inject_repetition_burst(signal, EVENTS[1]["start"], EVENTS[1]["end"], sample_rate)
    signal = inject_tremor_noise(signal, EVENTS[2]["start"], EVENTS[2]["end"], sample_rate, rng)
    signal = signal / max(np.abs(signal).max(), 1e-8)
    return t, signal.astype(np.float32)


def inject_long_pause(
    signal: np.ndarray,
    start: float,
    end: float,
    sample_rate: int,
) -> np.ndarray:
    out = signal.copy()
    start_idx, end_idx = seconds_to_slice(start, end, sample_rate)
    out[start_idx:end_idx] *= 0.04
    return out


def inject_repetition_burst(
    signal: np.ndarray,
    start: float,
    end: float,
    sample_rate: int,
) -> np.ndarray:
    out = signal.copy()
    start_idx, end_idx = seconds_to_slice(start, end, sample_rate)
    segment_t = np.arange(end_idx - start_idx) / sample_rate
    pulse = np.sin(2 * np.pi * 210 * segment_t) * (np.sin(2 * np.pi * 7 * segment_t) > 0)
    out[start_idx:end_idx] += 0.85 * pulse
    return out


def inject_tremor_noise(
    signal: np.ndarray,
    start: float,
    end: float,
    sample_rate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    out = signal.copy()
    start_idx, end_idx = seconds_to_slice(start, end, sample_rate)
    segment_t = np.arange(end_idx - start_idx) / sample_rate
    carrier = np.sin(2 * np.pi * (230 + 45 * np.sin(2 * np.pi * 11 * segment_t)) * segment_t)
    noise = 0.35 * rng.normal(size=segment_t.shape)
    out[start_idx:end_idx] += 0.7 * carrier + noise
    return out


def seconds_to_slice(start: float, end: float, sample_rate: int) -> tuple[int, int]:
    return int(start * sample_rate), int(end * sample_rate)


def write_event_metadata(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "name", "start", "end", "description"])
        writer.writeheader()
        for i, event in enumerate(EVENTS, start=1):
            writer.writerow({"event_id": i, **event})


def plot_waveform(t: np.ndarray, signal: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, signal, color="#1f2937", linewidth=0.8)
    mark_events(ax)
    ax.set_title("Synthetic Speech-Like Signal With 3 Fault Events")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(t.min(), t.max())
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_spectrogram_heatmap(signal: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.specgram(signal, NFFT=512, Fs=SAMPLE_RATE, noverlap=384, cmap="magma")
    mark_events(ax)
    ax.set_title("Heatmap / Spectrogram Of 3 Fault Events")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(0, 2500)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_fft(signal: np.ndarray, sample_rate: int, path: Path, title: str) -> None:
    windowed = signal * np.hanning(len(signal))
    spectrum = np.fft.rfft(windowed)
    freqs = np.fft.rfftfreq(len(windowed), d=1 / sample_rate)
    magnitude = 20 * np.log10(np.abs(spectrum) + 1e-8)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(freqs, magnitude, color="#2563eb", linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_xlim(0, 2500)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_event_ffts(signal: np.ndarray, output_dir: Path) -> None:
    fig, axes = plt.subplots(len(EVENTS), 1, figsize=(12, 9), sharex=True)
    for ax, event in zip(axes, EVENTS):
        start_idx, end_idx = seconds_to_slice(event["start"], event["end"], SAMPLE_RATE)
        segment = signal[start_idx:end_idx]
        windowed = segment * np.hanning(len(segment))
        spectrum = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(len(windowed), d=1 / SAMPLE_RATE)
        magnitude = 20 * np.log10(np.abs(spectrum) + 1e-8)
        ax.plot(freqs, magnitude, linewidth=1.0)
        ax.set_title(f"FFT: {event['name']}")
        ax.set_ylabel("dB")
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 2500)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(output_dir / "fft_each_event.png", dpi=180)
    plt.close(fig)


def mark_events(ax) -> None:
    colors = ["#ef4444", "#f59e0b", "#10b981"]
    for event, color in zip(EVENTS, colors):
        ax.axvspan(event["start"], event["end"], color=color, alpha=0.22)
        ax.text(
            event["start"],
            0.97,
            event["name"],
            transform=ax.get_xaxis_transform(),
            color=color,
            fontsize=9,
            va="top",
            rotation=90,
        )


if __name__ == "__main__":
    main()
