"""Speaker identification (diarization): tells individual voices apart.

Fully local and torch-free. Each transcribed segment's audio is turned into
a voice "fingerprint" (a speaker embedding) by a small ONNX model run with
onnxruntime — already bundled because faster-whisper uses it for its VAD —
and an online clusterer groups the fingerprints into Speaker 1, 2, 3...

Speakers are tracked per audio source: remote voices (system audio) and
local voices (microphone) are separate channels, so they are never merged
with each other. Numbering is per source ("Remote 1", "Remote 2", "Local 1").

Speakers are anonymous: Hearsay can tell that two segments come from the
same voice, not whose voice it is.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hearsay.constants import (
    SAMPLE_RATE,
    SPEAKER_MATCH_THRESHOLD,
    SPEAKER_MAX_PER_SOURCE,
    SPEAKER_MIN_EMBED_S,
    SPEAKER_MIN_NEW_S,
    SPEAKER_MODEL_FILE,
    SPEAKER_MODEL_SHA256,
    SPEAKER_MODEL_URL,
)
from hearsay.utils.paths import get_models_dir

log = logging.getLogger(__name__)


# ── Model file ────────────────────────────────────────────────────────────


def get_speaker_model_path() -> Path:
    """Where the speaker-embedding model is cached (next to Whisper models)."""
    return get_models_dir() / SPEAKER_MODEL_FILE


def is_speaker_model_downloaded() -> bool:
    path = get_speaker_model_path()
    return path.exists() and path.stat().st_size > 0


def download_speaker_model(progress_callback: callable | None = None) -> Path:
    """Download the speaker-embedding model if not cached; verify its SHA-256.

    Writes to a ``.part`` file and renames on success so an interrupted
    download never leaves a truncated model behind.
    """
    path = get_speaker_model_path()
    if is_speaker_model_downloaded():
        return path

    if progress_callback:
        progress_callback("Downloading speaker model (~26 MB)...")
    log.info("Downloading speaker model from %s", SPEAKER_MODEL_URL)

    tmp = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    try:
        req = urllib.request.Request(SPEAKER_MODEL_URL, headers={"User-Agent": "Hearsay"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            while True:
                block = resp.read(1 << 16)
                if not block:
                    break
                digest.update(block)
                f.write(block)
        if digest.hexdigest() != SPEAKER_MODEL_SHA256:
            raise RuntimeError("Speaker model checksum mismatch (corrupt download)")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()

    log.info("Speaker model saved to %s", path)
    return path


# ── Features: Kaldi-compatible log-mel filterbank (numpy) ─────────────────

_FRAME_LEN = 400    # 25 ms at 16 kHz
_FRAME_SHIFT = 160  # 10 ms
_N_FFT = 512
_N_MELS = 80
_PREEMPH = 0.97
_LOW_FREQ = 20.0


def _mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq) / 700.0)


def _kaldi_mel_banks() -> np.ndarray:
    """Triangular mel filters exactly as Kaldi builds them -> (n_mels, n_fft/2)."""
    n_bins = _N_FFT // 2
    bin_freqs = np.arange(n_bins) * (SAMPLE_RATE / _N_FFT)
    bin_mels = _mel(bin_freqs)
    mel_low, mel_high = _mel(_LOW_FREQ), _mel(SAMPLE_RATE / 2)
    delta = (mel_high - mel_low) / (_N_MELS + 1)
    banks = np.zeros((_N_MELS, n_bins), dtype=np.float64)
    for m in range(_N_MELS):
        left = mel_low + m * delta
        center = left + delta
        right = center + delta
        up = (bin_mels - left) / (center - left)
        down = (right - bin_mels) / (right - center)
        banks[m] = np.maximum(0.0, np.minimum(up, down))
        banks[m][(bin_mels <= left) | (bin_mels >= right)] = 0.0
    return banks


_MEL_BANKS = _kaldi_mel_banks()
_WINDOW = np.hamming(_FRAME_LEN)
_LOG_FLOOR = np.finfo(np.float32).eps


def kaldi_fbank(audio: np.ndarray) -> np.ndarray:
    """80-dim log-mel fbank matching Kaldi/torchaudio defaults used by WeSpeaker.

    ``audio`` is float32 in [-1, 1] at 16 kHz; it is scaled to the int16
    range first, as the model was trained on. Returns (frames, 80) float32,
    or an empty array if the audio is shorter than one frame.
    """
    x = np.asarray(audio, dtype=np.float64) * 32768.0
    if len(x) < _FRAME_LEN:
        return np.zeros((0, _N_MELS), dtype=np.float32)
    n_frames = 1 + (len(x) - _FRAME_LEN) // _FRAME_SHIFT
    idx = np.arange(_FRAME_LEN)[None, :] + _FRAME_SHIFT * np.arange(n_frames)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)           # remove DC
    frames[:, 1:] -= _PREEMPH * frames[:, :-1].copy()              # pre-emphasis
    frames[:, 0] -= _PREEMPH * frames[:, 0]
    frames *= _WINDOW
    power = np.abs(np.fft.rfft(frames, n=_N_FFT, axis=1)) ** 2
    mel = power[:, : _N_FFT // 2] @ _MEL_BANKS.T                   # Kaldi drops Nyquist
    return np.log(np.maximum(mel, _LOG_FLOOR)).astype(np.float32)


# ── Embeddings ────────────────────────────────────────────────────────────


class SpeakerEmbedder:
    """Computes L2-normalised speaker embeddings with an ONNX model."""

    def __init__(self, model_path: Path | None = None, threads: int = 2) -> None:
        self.model_path = Path(model_path) if model_path else get_speaker_model_path()
        self.threads = threads
        self._session = None
        self._input_name = ""

    def load(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        log.info("Speaker model loaded: %s", self.model_path.name)

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """Return a unit-length embedding, or None if the audio is too short."""
        if self._session is None:
            raise RuntimeError("Speaker model not loaded. Call load() first.")
        feats = kaldi_fbank(audio)
        if len(feats) < 10:
            return None
        feats = feats - feats.mean(axis=0, keepdims=True)  # cepstral mean norm
        emb = self._session.run(None, {self._input_name: feats[None, :, :]})[0][0]
        norm = float(np.linalg.norm(emb))
        if not np.isfinite(norm) or norm == 0.0:
            return None
        return (emb / norm).astype(np.float32)


# ── Online clustering ─────────────────────────────────────────────────────


@dataclass
class _Speaker:
    total: np.ndarray        # sum of member embeddings
    weight: float = 0.0      # seconds of speech accumulated

    @property
    def centroid(self) -> np.ndarray:
        return self.total / (np.linalg.norm(self.total) or 1.0)


@dataclass
class _SourceState:
    speakers: list[_Speaker] = field(default_factory=list)
    last: int | None = None  # 0-based index of the most recent speaker


class SpeakerTracker:
    """Assigns embeddings to speakers incrementally, per audio source.

    A segment joins the most similar known speaker if the cosine similarity
    clears ``threshold``; otherwise a sufficiently long segment starts a new
    speaker. Short segments carry too little voice to be trusted, so they
    never create speakers and fall back to the source's previous speaker.
    Centroids are duration-weighted so long, clean turns dominate.
    """

    def __init__(
        self,
        threshold: float = SPEAKER_MATCH_THRESHOLD,
        min_new_s: float = SPEAKER_MIN_NEW_S,
        max_speakers: int = SPEAKER_MAX_PER_SOURCE,
    ) -> None:
        self.threshold = threshold
        self.min_new_s = min_new_s
        self.max_speakers = max_speakers
        self._sources: dict[str, _SourceState] = {}

    def speaker_count(self, source: str) -> int:
        state = self._sources.get(source)
        return len(state.speakers) if state else 0

    def assign(self, source: str, embedding: np.ndarray | None, duration: float) -> int:
        """Return the 1-based speaker number for this segment."""
        state = self._sources.setdefault(source, _SourceState())

        if embedding is None:
            # Nothing usable to compare: continue the current speaker.
            if state.last is None:
                state.speakers.append(_Speaker(total=np.zeros(1, dtype=np.float32)))
                state.last = len(state.speakers) - 1
            return state.last + 1

        real = [i for i, s in enumerate(state.speakers) if s.weight > 0]
        best, best_sim = None, -1.0
        for i in real:
            sim = float(np.dot(state.speakers[i].centroid, embedding))
            if sim > best_sim:
                best, best_sim = i, sim

        reliable = duration >= self.min_new_s
        if best is not None and best_sim >= self.threshold:
            chosen = best
        elif best is None or (reliable and len(real) < self.max_speakers):
            chosen = self._new_speaker(state, embedding)
        elif not reliable and state.last is not None:
            chosen = state.last
        else:
            chosen = best

        spk = state.speakers[chosen]
        if spk.weight == 0:
            spk.total = embedding * duration
        else:
            spk.total = spk.total + embedding * duration
        spk.weight += duration
        state.last = chosen
        log.debug(
            "Speaker %s %d (sim=%.2f, %.1fs)", source, chosen + 1, best_sim, duration
        )
        return chosen + 1

    @staticmethod
    def _new_speaker(state: _SourceState, embedding: np.ndarray) -> int:
        # Re-use a placeholder created for an initial too-short segment so
        # numbering stays 1, 2, 3... with no gaps.
        for i, s in enumerate(state.speakers):
            if s.weight == 0:
                return i
        state.speakers.append(_Speaker(total=np.zeros_like(embedding)))
        return len(state.speakers) - 1


# ── Facade used by the pipeline ───────────────────────────────────────────


class SpeakerIdentifier:
    """Labels transcribed segments with a per-source speaker number."""

    def __init__(
        self,
        embedder: SpeakerEmbedder | None = None,
        tracker: SpeakerTracker | None = None,
    ) -> None:
        self.embedder = embedder or SpeakerEmbedder()
        self.tracker = tracker or SpeakerTracker()

    def load(self) -> None:
        self.embedder.load()

    def label_segments(self, source: str, audio: np.ndarray, segments: list[dict]) -> None:
        """Set ``seg["speaker"]`` (1-based int) on each segment, in place.

        Segment ``start``/``end`` are seconds relative to ``audio``.
        """
        for seg in segments:
            a = max(0, int(seg["start"] * SAMPLE_RATE))
            b = min(len(audio), int(seg["end"] * SAMPLE_RATE))
            duration = max(0.0, (b - a) / SAMPLE_RATE)
            emb = None
            if duration >= SPEAKER_MIN_EMBED_S:
                emb = self.embedder.embed(audio[a:b])
            seg["speaker"] = self.tracker.assign(source, emb, duration)
