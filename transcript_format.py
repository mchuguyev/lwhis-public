import re

_SENTENCE_RE = re.compile(r".+?(?:[.!?…]+(?:\s+|$)|$)", re.DOTALL)
_SENTENCE_END_RE = re.compile(r"[.!?…]+$")


def split_transcript_sentences(text):
    clean = " ".join((text or "").split())
    if not clean:
        return []
    sentences = []
    for match in _SENTENCE_RE.finditer(clean):
        sentence = match.group(0).strip()
        if sentence:
            sentences.append(sentence)
    return sentences or [clean]


def _is_complete_sentence(text):
    return bool(_SENTENCE_END_RE.search((text or "").strip()))


def _join_text(left, right):
    return " ".join(f"{left or ''} {right or ''}".split())


def _append_line(lines, speaker, text):
    clean = " ".join((text or "").split())
    if not clean:
        return
    prefix = f"{speaker}: " if speaker else ""
    lines.append(prefix + clean)


def format_live_segment_lines(segments):
    lines = []
    pending_text = ""
    pending_speaker = ""

    for segment in segments:
        speaker = segment.get("speaker") or ""
        text = " ".join((segment.get("text", "") or "").split())
        if not text:
            continue

        if pending_text and speaker != pending_speaker:
            _append_line(lines, pending_speaker, pending_text)
            pending_text = ""

        combined = _join_text(pending_text, text)
        pending_text = ""
        pending_speaker = speaker

        for sentence in split_transcript_sentences(combined):
            if _is_complete_sentence(sentence):
                _append_line(lines, speaker, sentence)
            else:
                pending_text = _join_text(pending_text, sentence)

    if pending_text:
        _append_line(lines, pending_speaker, pending_text)

    return lines
