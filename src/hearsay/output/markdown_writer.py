"""Write and append markdown transcripts."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

from hearsay.constants import PARAGRAPH_GAP_S, SOURCE_LABELS
from hearsay.output.formatter import (
    clean_transcript_text,
    make_title,
    segment_label,
)
from hearsay.transcription.engine import TranscriptionResult

log = logging.getLogger(__name__)

# Markers used to split header / body / footer for post-processing
_FOOTER_MARKER = "\n---\n"

# Speaker label inserted whenever the speaker changes, e.g. "**Remote:** ",
# or "**Remote 2:** " with speaker identification on. post_process() must
# leave these intact.
_LABEL_RE = re.compile(
    r"(\*\*(?:"
    + "|".join(re.escape(label) for label in SOURCE_LABELS.values())
    + r")(?: \d+)?:\*\* )"
)


class MarkdownWriter:
    """Writes transcript results to a .md file, appending as chunks arrive."""

    def __init__(self, output_dir: str | Path, title: str | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.title = title or make_title()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = self.output_dir / f"transcript_{timestamp}.md"
        self._header_written = False
        self._body_written = False

        # Track absolute timing across chunks for gap-based paragraph breaks
        self._last_segment_end: float | None = None
        self._last_label: str | None = None
        self._language: str = "en"
        # source -> speaker numbers seen (speaker identification only)
        self._speakers_seen: dict[str, set[int]] = {}

    @property
    def body_written(self) -> bool:
        """Whether any transcript text was written (False = empty session)."""
        return self._body_written

    def _write_header(self) -> None:
        """Write the markdown header on first call."""
        with open(self.file_path, "w", encoding="utf-8") as f:
            f.write(f"# {self.title}\n\n")
        self._header_written = True
        log.info("Transcript file created: %s", self.file_path)

    def append(self, result: TranscriptionResult) -> None:
        """Append a transcription result using segment-level gap detection.

        A bold label is inserted whenever the speaker changes — the audio
        source, or with speaker identification the individual voice within
        a source (a single-voice recording therefore gets exactly one label
        at the top). Within a speaker, a long silence starts a new paragraph.
        """
        if not self._header_written:
            self._write_header()

        self._language = result.language or self._language

        if not result.segments:
            self._append_fallback(result)
            return

        pieces: list[str] = []

        for seg in result.segments:
            seg_text = seg["text"].strip()
            if not seg_text:
                continue
            seg_start = result.window_start + seg["start"]
            label = segment_label(seg)
            if seg.get("source") and seg.get("speaker"):
                self._speakers_seen.setdefault(seg["source"], set()).add(seg["speaker"])

            if label and label != self._last_label:
                first = not self._body_written and not pieces
                pieces.append(
                    ("" if first else "\n\n")
                    + f"**{label}:** "
                )
                self._last_label = label
            elif self._last_segment_end is not None:
                gap = seg_start - self._last_segment_end
                pieces.append("\n\n" if gap >= PARAGRAPH_GAP_S else " ")

            pieces.append(seg_text)
            self._last_segment_end = result.window_start + seg["end"]

        if pieces:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write("".join(pieces))
            self._body_written = True

        log.debug("Appended chunk %d to %s", result.chunk_index, self.file_path)

    def _append_fallback(self, result: TranscriptionResult) -> None:
        """Fallback for results with empty segments (e.g. after dedup)."""
        text = result.text.strip()
        if not text:
            return
        with open(self.file_path, "a", encoding="utf-8") as f:
            if self._last_segment_end is not None:
                f.write(" ")
            f.write(text)
        self._body_written = True

    def finalize(self, total_duration: float | None = None) -> Path:
        """Write a footer and return the file path."""
        if not self._header_written:
            self._write_header()

        with open(self.file_path, "a", encoding="utf-8") as f:
            if not self._body_written:
                f.write(
                    "*No speech was captured during this session. "
                    "The selected microphone or audio source may have been "
                    "muted, unplugged, blocked, or delivering no signal.*"
                )
            f.write("\n\n---\n\n")
            f.write(f"*Generated by Hearsay on {datetime.now():%Y-%m-%d at %H:%M}*\n")
            if total_duration:
                from hearsay.output.formatter import format_duration
                f.write(f"*Recording duration: {format_duration(total_duration)}*\n")

        log.info("Transcript finalized: %s", self.file_path)
        return self.file_path

    def post_process(self) -> None:
        """Read the finalized transcript, clean up the body, and rewrite."""
        if not self.file_path.exists():
            return

        content = self.file_path.read_text(encoding="utf-8")

        # Split into header, body, footer using the --- marker
        footer_idx = content.rfind(_FOOTER_MARKER)
        if footer_idx == -1:
            log.warning("No footer marker found, skipping post-processing")
            return

        # Header ends at first double newline after the title line
        header_end = content.index("\n\n") + 2
        header = content[:header_end]
        body = content[header_end:footer_idx]
        footer = content[footer_idx:]

        cleaned = self._clean_body(self._collapse_single_speakers(body))

        self.file_path.write_text(
            header + cleaned + "\n" + footer,
            encoding="utf-8",
        )
        log.info("Post-processed transcript: %s", self.file_path)

    def _collapse_single_speakers(self, body: str) -> str:
        """Drop the number from a source that turned out to have one voice.

        Speaker numbers are assigned live, before it is known how many
        voices a source will have; "Remote 1" alone in a transcript is just
        noise, so it becomes "Remote" again.
        """
        for source, speakers in self._speakers_seen.items():
            if len(speakers) == 1:
                label = SOURCE_LABELS.get(source, source.title())
                (n,) = speakers
                body = body.replace(f"**{label} {n}:** ", f"**{label}:** ")
        return body

    def _clean_body(self, body: str) -> str:
        """Clean transcript text while leaving source labels intact.

        The cleanup regexes (filler removal, duplicate collapsing,
        whitespace normalisation) must not run across a label boundary,
        so the body is split on labels and each text block is cleaned
        independently.
        """
        parts = _LABEL_RE.split(body)
        out: list[str] = []
        for part in parts:
            if _LABEL_RE.fullmatch(part):
                out.append(("\n\n" if out else "") + part)
            else:
                cleaned = clean_transcript_text(part, language=self._language)
                if cleaned:
                    out.append(cleaned)
        return "".join(out)
