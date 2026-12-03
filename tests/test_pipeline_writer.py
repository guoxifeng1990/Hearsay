"""Fast logic tests for the transcription pipeline and markdown writer.

Runs against a stub engine — no audio hardware, no Whisper model, finishes
in seconds:

    python tests/test_pipeline_writer.py

Covers: per-source overlap dedup, fuzzy echo guard, segment merge/sort,
source-label placement (switches, single-source, gap paragraphs),
post-process label preservation, empty-session output, and speaker
identification (tracker clustering, per-voice labels, single-voice collapse,
failure isolation, fbank shape).
"""
import queue
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from hearsay.audio.devices import AudioDevice, match_device_by_name
from hearsay.audio.recorder import (
    AudioChunk,
    AudioRecorder,
    _OPEN_ATTEMPTS,
    _SilenceMonitor,
    _SourceBuffer,
)
from hearsay.constants import AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM
from hearsay.output.markdown_writer import MarkdownWriter
from hearsay.transcription.engine import TranscriptionResult
from hearsay.transcription.pipeline import TranscriptionPipeline
from hearsay.transcription.speaker_id import (
    SpeakerIdentifier,
    SpeakerSegmenter,
    SpeakerTracker,
    kaldi_fbank,
)

OUT = Path(tempfile.mkdtemp(prefix="hearsay_test_"))

FAILURES = []


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}")
    if not cond:
        FAILURES.append(msg)


class FakeEngine:
    """Returns canned results keyed by id() of the audio array."""

    def __init__(self):
        self.responses = {}

    def register(self, arr, text, segments):
        self.responses[id(arr)] = (text, segments)
        return arr

    def transcribe(self, audio, chunk_index=0):
        text, segments = self.responses[id(audio)]
        return TranscriptionResult(
            text=text,
            segments=[dict(s) for s in segments],
            language="en",
            language_probability=0.99,
            chunk_index=chunk_index,
        )


_counter = 0


def new_arr():
    """Distinct dummy audio array (identity is what matters, not content)."""
    global _counter
    _counter += 1
    return np.random.default_rng(_counter).random(16000).astype(np.float32)


def run_windows(engine, windows, speaker_identifier=None):
    """Feed AudioChunks through a pipeline synchronously, return results."""
    aq, tq = queue.Queue(), queue.Queue()
    pipe = TranscriptionPipeline(audio_queue=aq, transcript_queue=tq, engine=engine,
                                 speaker_identifier=speaker_identifier)
    for w in windows:
        pipe._process_window(w)
    results = []
    while not tq.empty():
        results.append(tq.get_nowait())
    return results


print("== _SourceBuffer overlap/tail behavior ==")
buf = _SourceBuffer("system", overlap_samples=16000)
buf.append(np.ones(32000, dtype=np.float32))
cut1 = buf.cut()
check(len(cut1) == 32000, f"first cut returns all audio ({len(cut1)})")
buf.append(np.ones(16000, dtype=np.float32) * 0.5)
cut2 = buf.cut()
check(len(cut2) == 32000, f"second cut = 1s tail + 1s new ({len(cut2)})")
check(cut2[0] == 1.0 and cut2[-1] == 0.5, "tail precedes new audio")
cut3 = buf.cut()
check(len(cut3) == 0, "cut with no new audio returns empty (no tail re-emit)")

print("== Both-mode conversation ==")
eng = FakeEngine()
w0_sys = eng.register(new_arr(), "Hello this is the remote speaker talking now.",
                      [{"start": 0.5, "end": 3.0, "text": "Hello this is the remote speaker talking now."}])
w0_mic = eng.register(new_arr(), "Hi there this is the local person.",
                      [{"start": 3.5, "end": 6.0, "text": "Hi there this is the local person."}])
w1_sys = eng.register(new_arr(), "talking now. And here is more remote speech.",
                      [{"start": 0.2, "end": 1.0, "text": "talking now."},
                       {"start": 1.2, "end": 4.0, "text": "And here is more remote speech."}])
w1_mic = eng.register(new_arr(), "And here is more remote speech. Yes I agree completely with that.",
                      [{"start": 1.3, "end": 4.1, "text": "And here is more remote speech."},
                       {"start": 5.0, "end": 8.0, "text": "Yes I agree completely with that."}])
w2_mic = eng.register(new_arr(), "Now some more local talk after a pause.",
                      [{"start": 5.0, "end": 8.0, "text": "Now some more local talk after a pause."}])
w3_sys = eng.register(new_arr(), "Remote is back um talking again.",
                      [{"start": 1.0, "end": 3.0, "text": "Remote is back um talking again."}])
w4_sys = eng.register(new_arr(), "The quick brown fox jumps over the lazy dog today.",
                      [{"start": 0.5, "end": 4.0, "text": "The quick brown fox jumps over the lazy dog today."}])
w4_mic = eng.register(new_arr(), "The quick brown box jumps over the lazy dog today. Should I restart it now or wait?",
                      [{"start": 0.9, "end": 4.4, "text": "The quick brown box jumps over the lazy dog today."},
                       {"start": 6.0, "end": 8.0, "text": "Should I restart it now or wait?"}])

windows = [
    AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: w0_sys, AUDIO_SOURCE_MIC: w0_mic}),
    AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: w1_sys, AUDIO_SOURCE_MIC: w1_mic}),
    AudioChunk(2, 60.0, {AUDIO_SOURCE_MIC: w2_mic}),
    AudioChunk(3, 90.0, {AUDIO_SOURCE_SYSTEM: w3_sys}),
    AudioChunk(4, 120.0, {AUDIO_SOURCE_SYSTEM: w4_sys, AUDIO_SOURCE_MIC: w4_mic}),
]
results = run_windows(eng, windows)
check(len(results) == 5, f"5 results emitted ({len(results)})")

r1 = results[1]
sys_texts = [s["text"] for s in r1.segments if s["source"] == AUDIO_SOURCE_SYSTEM]
mic_texts = [s["text"] for s in r1.segments if s["source"] == AUDIO_SOURCE_MIC]
check(sys_texts == ["And here is more remote speech."],
      f"window1 system deduped overlap ({sys_texts})")
check(mic_texts == ["Yes I agree completely with that."],
      f"window1 mic echo dropped, genuine reply kept ({mic_texts})")
check(r1.window_start == 30.0, "window_start propagated")
starts = [s["start"] for s in r1.segments]
check(starts == sorted(starts), "segments time-sorted")

r4 = results[4]
mic4 = [s["text"] for s in r4.segments if s["source"] == AUDIO_SOURCE_MIC]
check(mic4 == ["Should I restart it now or wait?"],
      f"fuzzy echo (box/fox) dropped, dissimilar reply kept ({mic4})")

print("== Writer: labels, gaps, post-process ==")
writer = MarkdownWriter(OUT, title="Test Both")
for r in results:
    writer.append(r)
writer.finalize(total_duration=125)
writer.post_process()
content = writer.file_path.read_text(encoding="utf-8")
print("---- transcript ----")
print(content)
print("--------------------")
check(content.count("**Remote:**") == 3, f"3 Remote labels ({content.count('**Remote:**')})")
check(content.count("**Local:**") == 3, f"3 Local labels ({content.count('**Local:**')})")
check("**Remote:** Hello" in content, "first label at top")
check(re.findall(r"\*\*(Remote|Local):\*\*", content) == ["Remote", "Local"] * 3,
      "labels alternate on every source switch")
check("]:**" not in content, "no [m:ss] timestamps in labels")
check("\n\nNow some more local talk" in content,
      "same-source long gap gets paragraph break without new label")
check(" um " not in content, "post-process still strips fillers")
check("Recording duration: 2m 5s" in content, "footer duration present")
check("No speech was captured" not in content, "no empty-session note for real session")

print("== Writer: single source -> one label ==")
eng2 = FakeEngine()
s0 = eng2.register(new_arr(), "Only remote speech here.",
                   [{"start": 0.0, "end": 2.0, "text": "Only remote speech here."}])
s1 = eng2.register(new_arr(), "Continuing without switching.",
                   [{"start": 0.5, "end": 2.5, "text": "Continuing without switching."}])
results2 = run_windows(eng2, [
    AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: s0}),
    AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: s1}),
])
writer2 = MarkdownWriter(OUT, title="Test Single")
for r in results2:
    writer2.append(r)
writer2.finalize(total_duration=61)
writer2.post_process()
content2 = writer2.file_path.read_text(encoding="utf-8")
check(content2.count("**Remote:**") == 1, f"exactly one label ({content2.count('**Remote:**')})")
check(content2.count("**Local:**") == 0, "no Local label")

print("== Writer: empty session ==")
writer3 = MarkdownWriter(OUT, title="Test Empty")
writer3.finalize(total_duration=3566)
writer3.post_process()
content3 = writer3.file_path.read_text(encoding="utf-8")
check("No speech was captured during this session." in content3, "empty-session note present")
check(not writer3.body_written, "body_written False for empty session")


print("== Speaker tracker (online clustering) ==")
_dim = 16
_basis = np.eye(_dim, dtype=np.float32)


def _voice(i, noise=0.25, seed=0):
    """Unit embedding near basis vector i (a synthetic 'voice')."""
    v = _basis[i] + np.random.default_rng(seed).normal(0, noise, _dim).astype(np.float32) / np.sqrt(_dim)
    return v / np.linalg.norm(v)


tr = SpeakerTracker(threshold=0.4, min_new_s=1.5, max_speakers=3)
seq = [tr.assign("system", _voice(v, seed=k), 3.0) for k, v in enumerate([0, 1, 0, 2, 1, 0])]
check(seq == [1, 2, 1, 3, 2, 1], f"three voices numbered in order of appearance ({seq})")
check(tr.assign("system", _voice(1, seed=50), 0.8) == 2, "short segment matching a voice joins it")
check(tr.assign("system", _voice(5, seed=51), 0.8) == 2, "short unknown segment never creates a speaker")
check(tr.assign("system", None, 0.3) == 2, "unembeddable segment continues the current speaker")
check(tr.assign("system", _voice(6, seed=52), 4.0) in (1, 2, 3), "speaker cap respected")
check(tr.speaker_count("system") == 3, f"cap: 3 speakers max ({tr.speaker_count('system')})")
check(tr.assign("microphone", _voice(0, seed=60), 3.0) == 1, "numbering is per source")

tr2 = SpeakerTracker()
check(tr2.assign("system", None, 0.3) == 1, "very first segment unembeddable -> speaker 1")
check(tr2.assign("system", _voice(3, seed=70), 3.0) == 1, "first real voice reuses placeholder (no gap)")
check(tr2.assign("system", _voice(4, seed=71), 3.0) == 2, "next voice is speaker 2")

print("== Speaker labels end to end (stub embedder) ==")


class _StubEmbedder:
    """Maps audio identity -> a voice; embeds by reading a marker sample."""

    def embed(self, audio):
        return _voice(int(round(float(audio[0]))), noise=0.05, seed=int(audio[1] * 1000))


def voiced_arr(spans):
    """16 kHz array whose samples encode a voice id per (start, end, voice) span."""
    arr = np.zeros(16000 * 30, dtype=np.float32)
    for k, (a, b, v) in enumerate(spans):
        arr[int(a * 16000):int(b * 16000)] = v
        arr[int(a * 16000) + 1] = (k + 1) / 1000  # varies the noise seed
    return arr


eng3 = FakeEngine()
ws0 = eng3.register(voiced_arr([(0, 4, 0), (5, 9, 1), (10, 13, 0)]),
                    "Welcome everyone to the call. Thanks for having me today. Let us begin with updates.",
                    [{"start": 0.0, "end": 4.0, "text": "Welcome everyone to the call."},
                     {"start": 5.0, "end": 9.0, "text": "Thanks for having me today."},
                     {"start": 10.0, "end": 13.0, "text": "Let us begin with updates."}])
wm0 = eng3.register(voiced_arr([(14, 17, 2)]), "I have a question about that.",
                    [{"start": 14.0, "end": 17.0, "text": "I have a question about that."}])
ws1 = eng3.register(voiced_arr([(1, 5, 1)]), "Sure go ahead and ask it now.",
                    [{"start": 1.0, "end": 5.0, "text": "Sure go ahead and ask it now."}])
ident = SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker())
results4 = run_windows(eng3, [
    AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: ws0, AUDIO_SOURCE_MIC: wm0}),
    AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: ws1}),
], speaker_identifier=ident)
spk = [(s["source"], s["speaker"]) for r in results4 for s in r.segments]
check(spk == [("system", 1), ("system", 2), ("system", 1), ("microphone", 1), ("system", 2)],
      f"segments carry per-source speaker numbers ({spk})")

writer4 = MarkdownWriter(OUT, title="Test Speakers")
for r in results4:
    writer4.append(r)
writer4.finalize(total_duration=40)
writer4.post_process()
content4 = writer4.file_path.read_text(encoding="utf-8")
print("---- transcript ----")
print(content4)
print("--------------------")
labels4 = re.findall(r"\*\*([A-Za-z]+(?: \d+)?):\*\*", content4)
check(labels4 == ["Remote 1", "Remote 2", "Remote 1", "Local", "Remote 2"],
      f"label on every voice change; single-voice Local collapsed ({labels4})")
check("**Remote 1:** Welcome" in content4, "numbered label at top")

eng4 = FakeEngine()
wsolo = eng4.register(voiced_arr([(0, 4, 3), (6, 9, 3)]), "One voice only. Still the same voice.",
                      [{"start": 0.0, "end": 4.0, "text": "One voice only."},
                       {"start": 6.0, "end": 9.0, "text": "Still the same voice."}])
res5 = run_windows(eng4, [AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: wsolo})],
                   speaker_identifier=SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker()))
writer5 = MarkdownWriter(OUT, title="Test One Voice")
for r in res5:
    writer5.append(r)
writer5.finalize(total_duration=10)
writer5.post_process()
content5 = writer5.file_path.read_text(encoding="utf-8")
check(content5.count("**Remote:**") == 1 and "Remote 1" not in content5,
      "single-voice session reads exactly like before (one 'Remote' label)")


class _BrokenIdentifier:
    def label_segments(self, source, audio, segments):
        segments[0]["speaker"] = 1
        raise RuntimeError("model exploded")


eng5 = FakeEngine()
wb = eng5.register(new_arr(), "Text must survive.", [{"start": 0.0, "end": 2.0, "text": "Text must survive."}])
res6 = run_windows(eng5, [AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: wb})], speaker_identifier=_BrokenIdentifier())
check(len(res6) == 1 and res6[0].segments[0]["text"] == "Text must survive.",
      "speaker-ID failure never loses transcript text")
check("speaker" not in res6[0].segments[0], "partial speaker tags cleared after failure")

feats = kaldi_fbank(np.zeros(16000, dtype=np.float32))
check(feats.shape == (98, 80), f"fbank: 1s -> 98 frames x 80 mels ({feats.shape})")
check(kaldi_fbank(np.zeros(100, dtype=np.float32)).shape == (0, 80), "fbank: sub-frame audio -> empty")

print("== Speaker turns (segmentation + text split) ==")


class _FakeSegSession:
    """Stands in for the pyannote ONNX session: returns fixed powerset classes."""

    def __init__(self, classes):
        self.classes = classes

    def run(self, _outputs, _inputs):
        scores = np.full((1, 589, 7), -10.0, dtype=np.float32)
        for i, c in enumerate(self.classes[:589]):
            scores[0, i, c] = 0.0
        return [scores]


def _segmenter(classes):
    sg = SpeakerSegmenter(model_path="unused.onnx")
    sg._session, sg._input_name = _FakeSegSession(classes), "x"
    return sg


fps = 16000 / 270  # frames per second
cls = [0] * int(0.3 * fps) + [1] * int(2.0 * fps) + [2] * int(0.2 * fps) + [1] * int(0.5 * fps) \
    + [4] * int(0.3 * fps) + [2] * int(2.5 * fps)
turns = _segmenter(cls).turns(np.zeros(int(5.8 * 16000), dtype=np.float32))
check(len(turns) == 2, f"blip < 0.5s merged, overlap keeps current speaker -> 2 turns ({turns})")
check(abs(turns[0][0]) < 1e-9 and abs(turns[-1][1] - 5.8) < 0.01, "turns cover the whole audio")
b_frame = len(cls) - int(2.5 * fps)
check(abs(turns[1][0] - b_frame * 270 / 16000) < 1e-6, f"turn boundary where speaker B takes over ({turns[1][0]:.2f}s)")
check(_segmenter([1] * 589).turns(np.zeros(16000 * 4, dtype=np.float32)) == [(0.0, 4.0)],
      "single voice -> one turn")


class _FixedTurns:
    def __init__(self, turns):
        self._t = turns

    def turns(self, audio):
        return self._t


def _w(spec):
    """[(word, start, end)] -> faster-whisper style word dicts."""
    return [{"word": w, "start": a, "end": b} for w, a, b in spec]


words_ab = _w([(" Did", 0.0, 0.4), (" you", 0.4, 0.7), (" see", 0.7, 1.0), (" it?", 1.0, 1.5),
               (" Yes,", 2.1, 2.5), (" I", 2.5, 2.7), (" did.", 2.7, 3.2)])
seg_ab = {"start": 0.0, "end": 4.0, "text": "Did you see it? Yes, I did.", "words": words_ab, "source": "system"}
audio_ab = voiced_arr([(0, 2.0, 0), (2.0, 4.0, 1)])
idf = SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker(),
                        segmenter=_FixedTurns([(0.0, 2.0), (2.0, 4.0)]))
out = idf.label_segments("system", audio_ab, [seg_ab])
check([(o["text"], o["speaker"]) for o in out] == [("Did you see it?", 1), ("Yes, I did.", 2)],
      f"segment split at the turn, text and speaker per turn ({[(o['text'], o['speaker']) for o in out]})")
check(abs(out[1]["start"] - 2.1) < 1e-9 and "words" not in out[0], "sub-segment timing from words; words dropped")
check("words" in seg_ab and seg_ab["text"] == "Did you see it? Yes, I did.", "input segment not modified")

trimmed = {**seg_ab, "text": "it? Yes, I did."}  # overlap dedup removed "Did you see"
idf2 = SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker(),
                         segmenter=_FixedTurns([(0.0, 2.0), (2.0, 4.0)]))
out2 = idf2.label_segments("system", audio_ab, [trimmed])
check([o["text"] for o in out2] == ["it?", "Yes, I did."], f"dedup-trimmed text split correctly ({[o['text'] for o in out2]})")

garbled = {**seg_ab, "text": "Something else entirely."}
idf3 = SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker(),
                         segmenter=_FixedTurns([(0.0, 1.0), (1.0, 3.2)]))
out3 = idf3.label_segments("system", audio_ab, [garbled])
check(len(out3) == 1 and out3[0]["text"] == "Something else entirely." and out3[0]["speaker"] == 1,
      "words not matching text -> segment kept whole, labeled from its longest turn")

cjk = {"start": 0.0, "end": 4.0, "text": "你好吗？我很好。", "source": "system",
       "words": _w([("你", 0.0, 0.4), ("好", 0.4, 0.8), ("吗？", 0.8, 1.4),
                    ("我", 2.0, 2.4), ("很", 2.4, 2.7), ("好。", 2.7, 3.1)])}
idf4 = SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker(),
                         segmenter=_FixedTurns([(0.0, 2.0), (2.0, 4.0)]))
check([o["text"] for o in idf4.label_segments("system", audio_ab, [cjk])] == ["你好吗？", "我很好。"],
      "languages without spaces split correctly")

eng6 = FakeEngine()
wsplit = eng6.register(audio_ab, seg_ab["text"], [dict(seg_ab)])
res7 = run_windows(eng6, [AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: wsplit})],
                   speaker_identifier=SpeakerIdentifier(embedder=_StubEmbedder(), tracker=SpeakerTracker(),
                                                        segmenter=_FixedTurns([(0.0, 2.0), (2.0, 4.0)])))
check([s["speaker"] for s in res7[0].segments] == [1, 2] and all("words" not in s for s in res7[0].segments),
      "pipeline emits split, speaker-tagged segments without word lists")
eng7 = FakeEngine()
wplain = eng7.register(audio_ab, seg_ab["text"], [dict(seg_ab)])
res9 = run_windows(eng7, [AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: wplain})])
check("words" not in res9[0].segments[0] and "speaker" not in res9[0].segments[0],
      "speaker ID off: no words or speaker keys leak into results")

print("== Silent-capture watchdog (_SilenceMonitor) ==")
mon = _SilenceMonitor(alert_s=60, repeat_s=120)
mon.start(1000.0)
check(mon.should_alert(1030.0) is False, "no alert before 60s of silence")
check(mon.should_alert(1060.0) is True, "alert fires at 60s of silence")
check(mon.should_alert(1090.0) is False, "no re-alert before the repeat interval")
check(mon.should_alert(1180.0) is True, "re-alert after the 120s repeat interval")
mon.note_audio(1200.0)
check(mon.should_alert(1230.0) is False, "audio re-arms the monitor (quiet <60s)")
check(mon.should_alert(1260.0) is True, "alert fires 60s after audio stops again")

mon2 = _SilenceMonitor(alert_s=60, repeat_s=120)
mon2.start(0.0)
alerted = False
for t in range(0, 600, 10):  # non-silent audio every 10s
    mon2.note_audio(float(t))
    if mon2.should_alert(float(t)):
        alerted = True
check(not alerted, "healthy capture (audio every 10s) never alerts")

print("== Mic stream recovery (stale-device self-heal) ==")


class _FakeMicStream:
    def __init__(self, fail_counter):
        self._fail = fail_counter  # shared [n]; each start() consumes one failure
        self.started = self.stopped = self.closed = False

    def start(self):
        if self._fail[0] > 0:
            self._fail[0] -= 1
            raise RuntimeError("Error starting stream: Unanticipated host error [PaErrorCode -9999]")
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class _FakeSD:
    def __init__(self, fail_starts):
        self._fail = [fail_starts]
        self.reinit_count = 0
        self.streams = []

    def InputStream(self, **kwargs):
        s = _FakeMicStream(self._fail)
        self.streams.append(s)
        return s

    def _terminate(self):
        pass

    def _initialize(self):
        self.reinit_count += 1


def _make_recorder():
    # mic_device_index set => _resolve_mic_sounddevice returns instantly (no hardware)
    r = AudioRecorder(audio_queue=queue.Queue(), source=AUDIO_SOURCE_MIC,
                      mic_device_index=7, mic_rate=48000)
    r.wait = lambda timeout=None: False  # don't actually sleep between retries
    return r


_noop_cb = lambda rate: (lambda *a: None)

rec = _make_recorder()
sd2 = _FakeSD(fail_starts=2)  # first two starts fail with -9999, third succeeds
stream = rec._open_started_mic_stream(sd2, _noop_cb, 1)
check(stream is not None and stream.started, "mic stream recovers after 2 failed starts")
check(sd2.reinit_count == 2, f"audio backend re-initialized between retries ({sd2.reinit_count})")
check(len(sd2.streams) == 3, f"open+start retried 3 times ({len(sd2.streams)})")
check(sd2.streams[0].closed and sd2.streams[1].closed, "failed streams closed, not leaked")

rec2 = _make_recorder()
sd3 = _FakeSD(fail_starts=999)  # never recovers
raised = False
try:
    rec2._open_started_mic_stream(sd3, _noop_cb, 1)
except RuntimeError:
    raised = True
check(raised, "gives up with RuntimeError after all attempts exhausted")
check(len(sd3.streams) == _OPEN_ATTEMPTS, f"tried exactly _OPEN_ATTEMPTS ({len(sd3.streams)})")

print("== Device name matching (match_device_by_name) ==")
def _dev(name):
    return AudioDevice(index=0, name=name, channels=1, sample_rate=48000, is_loopback=False)
_devs = [_dev("Microphone (HD Pro Webcam C920)"), _dev("Headset (Poly)"), _dev("Stereo Mix")]
check(match_device_by_name("", _devs) is None, "empty name -> None (fall back to default)")
check(match_device_by_name("Nonexistent Mic", _devs) is None, "no match -> None")
check(match_device_by_name("Headset (Poly)", _devs).name == "Headset (Poly)", "exact match")
check(match_device_by_name("Stereo", _devs).name == "Stereo Mix", "prefix match (stored name shorter)")
check(
    match_device_by_name("Microphone (HD Pro Webcam C920) 2- ", _devs) is not None,
    "tolerant match survives library-to-library name drift",
)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
