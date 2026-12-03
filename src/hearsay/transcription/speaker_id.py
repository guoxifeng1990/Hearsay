"""Speaker identification (diarization): tells individual voices apart.

Fully local and torch-free; two small ONNX models run with onnxruntime
(already bundled because faster-whisper uses it for its VAD):

1. pyannote segmentation 3.0 finds where the voice changes *inside* a
   Whisper segment (a reply that starts mid-sentence), so the segment —
   and, via word timestamps, its text — is split at each speaker turn.
2. A WeSpeaker model turns each turn's audio into a voice "fingerprint"
   (a speaker embedding), and an online clusterer groups the fingerprints
   into Speaker 1, 2, 3...

Speakers are tracked per audio source: remote voices (system audio) and
local voices (microphone) are separate channels, so they are never merged
with each other. Numbering is per source ("Remote 1", "Remote 2", "Local 1").

Speakers are anonymous: Hearsay can tell that two segments come from the
same voice, not whose voice it is.
"""

from __future__ import annotations

import hashlib
import logging
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hearsay.constants import (
    SAMPLE_RATE,
    SEGMENTATION_MIN_TURN_S,
    SEGMENTATION_MODEL_FILE,
    SEGMENTATION_MODEL_SHA256,
    SEGMENTATION_MODEL_TAR_MEMBER,
    SEGMENTATION_MODEL_URL,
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


# ── Model files ───────────────────────────────────────────────────────────


def get_speaker_model_path() -> Path:
    """Where the speaker-embedding model is cached (next to Whisper models)."""
    return get_models_dir() / SPEAKER_MODEL_FILE


def get_segmentation_model_path() -> Path:
    """Where the speaker-segmentation model is cached."""
    return get_models_dir() / SEGMENTATION_MODEL_FILE


def _is_cached(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def is_speaker_model_downloaded() -> bool:
    """True when every model speaker identification needs is cached."""
    return _is_cached(get_speaker_model_path()) and _is_cached(get_segmentation_model_path())


def _download(url: str, sha256: str, dest: Path, tar_member: str | None = None) -> None:
    """Download *url*, verify its SHA-256, and save it (or one tar member) to *dest*.

    Writes to ``.part`` files and renames on success so an interrupted
    download never leaves a truncated model behind. A tar member is read
    by exact name (never ``extractall``), so archive paths can't escape.
    """
    tmp = dest.with_name(dest.name + ".download.part")
    out = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Hearsay"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            while True:
                block = resp.read(1 << 16)
                if not block:
                    break
                digest.update(block)
                f.write(block)
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {dest.name} (corrupt download)")
        if tar_member is None:
            tmp.replace(dest)
        else:
            with tarfile.open(tmp, "r:*") as tar:
                member = tar.extractfile(tar_member)
                if member is None:
                    raise RuntimeError(f"{tar_member} missing from archive")
                with open(out, "wb") as f:
                    f.write(member.read())
            out.replace(dest)
    finally:
        for leftover in (tmp, out):
            if leftover.exists():
                leftover.unlink()


def download_speaker_model(progress_callback: callable | None = None) -> Path:
    """Download the speaker models that aren't cached yet (first use only)."""
    models = [
        ("speaker model (~26 MB)", SPEAKER_MODEL_URL, SPEAKER_MODEL_SHA256,
         get_speaker_model_path(), None),
        ("speaker segmentation model (~7 MB)", SEGMENTATION_MODEL_URL,
         SEGMENTATION_MODEL_SHA256, get_segmentation_model_path(),
         SEGMENTATION_MODEL_TAR_MEMBER),
    ]
    for label, url, sha, dest, member in models:
        if _is_cached(dest):
            continue
        if progress_callback:
            progress_callback(f"Downloading {label}...")
        log.info("Downloading %s from %s", label, url)
        _download(url, sha, dest, tar_member=member)
        log.info("Saved %s", dest)
    return get_speaker_model_path()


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


# ── Segmentation: speaker turns inside a segment ──────────────────────────

_SEG_WINDOW = 160_000  # the model's native 10 s input
_SEG_FRAME = 270       # samples per output frame (~17 ms)
# Powerset classes: 0 = silence, 1-3 = one local speaker, 4-6 = two overlapping.
_SEG_SINGLE = {1: 0, 2: 1, 3: 2}
_SEG_PAIRS = {4: (0, 1), 5: (0, 2), 6: (1, 2)}


class SpeakerSegmenter:
    """Finds speaker turns inside a stretch of audio (pyannote segmentation 3.0).

    The model labels every ~17 ms frame with which of up to three local
    speakers is talking (including overlaps). Turn boundaries are wherever
    the dominant speaker changes; turns shorter than ``min_turn_s`` are
    merged into a neighbour so a cough or "mm" doesn't fragment the text.
    Local labels are only used to place boundaries — *who* each turn is
    stays the embedding clusterer's job.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        min_turn_s: float = SEGMENTATION_MIN_TURN_S,
        threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path) if model_path else get_segmentation_model_path()
        self.min_turn_s = min_turn_s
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
        log.info("Segmentation model loaded: %s", self.model_path.name)

    def turns(self, audio: np.ndarray) -> list[tuple[float, float]]:
        """Contiguous (start, end) turns, in seconds, covering all of *audio*."""
        if self._session is None:
            raise RuntimeError("Segmentation model not loaded. Call load() first.")
        total = len(audio) / SAMPLE_RATE
        if total < 2 * self.min_turn_s:
            return [(0.0, total)]

        labels: list[int] = []
        for offset in range(0, len(audio), _SEG_WINDOW):
            chunk = audio[offset:offset + _SEG_WINDOW]
            padded = np.zeros(_SEG_WINDOW, dtype=np.float32)
            padded[:len(chunk)] = chunk
            scores = self._session.run(None, {self._input_name: padded[None, None, :]})[0][0]
            n_frames = max(1, min(len(scores), int(np.ceil(len(chunk) / _SEG_FRAME))))
            # Local speaker ids are only meaningful within one 10 s window.
            base = 3 * (offset // _SEG_WINDOW)
            prev = -1
            for cls in scores[:n_frames].argmax(axis=1):
                cls = int(cls)
                if cls in _SEG_SINGLE:
                    prev = _SEG_SINGLE[cls]
                elif cls in _SEG_PAIRS:
                    pair = _SEG_PAIRS[cls]
                    prev = prev if prev in pair else pair[0]
                labels.append(base + prev if prev >= 0 else -1)

        step = _SEG_FRAME / SAMPLE_RATE
        runs: list[list[int]] = []  # [first_frame, end_frame, label]
        for i, label in enumerate(labels):
            if runs and runs[-1][2] == label:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1, label])

        min_frames = self.min_turn_s / step
        merged: list[list[int]] = []
        for run in runs:
            if merged and (
                run[1] - run[0] < min_frames or run[2] == -1 or merged[-1][2] == run[2]
            ):
                merged[-1][1] = run[1]
            else:
                merged.append(run)
        if len(merged) > 1 and (merged[0][1] - merged[0][0] < min_frames or merged[0][2] == -1):
            merged[1][0] = 0
            merged.pop(0)

        bounds = [min(total, r[0] * step) for r in merged] + [total]
        bounds[0] = 0.0
        return [(bounds[i], bounds[i + 1]) for i in range(len(merged)) if bounds[i + 1] > bounds[i]]


# ── Facade used by the pipeline ───────────────────────────────────────────


def _squash(text: str) -> str:
    return " ".join(text.split())


class SpeakerIdentifier:
    """Labels transcribed segments with a per-source speaker number.

    With a segmenter, a segment spanning a speaker change is split into one
    segment per turn — text included, when Whisper word timestamps are
    available and still match the segment text. Without them, the segment
    stays whole and is labeled from its longest turn (a purer voice sample
    than the mixed whole).
    """

    def __init__(
        self,
        embedder: SpeakerEmbedder | None = None,
        tracker: SpeakerTracker | None = None,
        segmenter: SpeakerSegmenter | None = None,
    ) -> None:
        self.embedder = embedder or SpeakerEmbedder()
        self.tracker = tracker or SpeakerTracker()
        self.segmenter = segmenter

    def load(self) -> None:
        self.embedder.load()
        if self.segmenter is not None:
            self.segmenter.load()

    def label_segments(self, source: str, audio: np.ndarray, segments: list[dict]) -> list[dict]:
        """Return new segments carrying ``speaker`` (1-based int), in order.

        Segment ``start``/``end`` (and word times) are seconds relative to
        ``audio``. Input segments are not modified; ``words`` is dropped
        from the output.
        """
        out: list[dict] = []
        for seg in segments:
            base = {k: v for k, v in seg.items() if k != "words"}
            turns = self._turns(audio, seg)
            if len(turns) > 1:
                pieces = self._split_text(seg, turns)
                if pieces:
                    for start, end, text, (ts, te) in pieces:
                        sub = {**base, "start": start, "end": end, "text": text}
                        sub["speaker"] = self._assign(source, audio, ts, te)
                        out.append(sub)
                    continue
                ts, te = max(turns, key=lambda t: t[1] - t[0])
                base["speaker"] = self._assign(source, audio, ts, te)
            else:
                base["speaker"] = self._assign(source, audio, seg["start"], seg["end"])
            out.append(base)
        return out

    def _turns(self, audio: np.ndarray, seg: dict) -> list[tuple[float, float]]:
        if self.segmenter is None:
            return [(seg["start"], seg["end"])]
        a = max(0, int(seg["start"] * SAMPLE_RATE))
        b = min(len(audio), int(seg["end"] * SAMPLE_RATE))
        if b <= a:
            return [(seg["start"], seg["end"])]
        offset = a / SAMPLE_RATE
        return [(offset + s, offset + e) for s, e in self.segmenter.turns(audio[a:b])]

    @staticmethod
    def _split_text(seg: dict, turns: list[tuple[float, float]]):
        """Group the segment's words by turn -> [(start, end, text, turn)], or None.

        Overlap dedup may have trimmed the start of the segment text, so the
        words used are the longest suffix that still spells the text; if
        none does, the text can't be split safely.
        """
        words = seg.get("words") or []
        target = _squash(seg.get("text", ""))
        if not words or not target:
            return None
        for k in range(len(words)):
            if _squash("".join(w["word"] for w in words[k:])) == target:
                words = words[k:]
                break
        else:
            return None

        groups: list[tuple[int, list[dict]]] = []
        for w in words:
            mid = (w["start"] + w["end"]) / 2
            idx = 0
            for i, (ts, _te) in enumerate(turns):
                if mid >= ts:
                    idx = i
            if groups and groups[-1][0] == idx:
                groups[-1][1].append(w)
            else:
                groups.append((idx, [w]))

        if len(groups) == 1:
            idx, ws = groups[0]
            return [(seg["start"], seg["end"], seg["text"], turns[idx])]
        return [
            (ws[0]["start"], ws[-1]["end"], "".join(w["word"] for w in ws).strip(), turns[idx])
            for idx, ws in groups
        ]

    def _assign(self, source: str, audio: np.ndarray, start: float, end: float) -> int:
        a = max(0, int(start * SAMPLE_RATE))
        b = min(len(audio), int(end * SAMPLE_RATE))
        duration = max(0.0, (b - a) / SAMPLE_RATE)
        emb = None
        if duration >= SPEAKER_MIN_EMBED_S:
            emb = self.embedder.embed(audio[a:b])
        return self.tracker.assign(source, emb, duration)
