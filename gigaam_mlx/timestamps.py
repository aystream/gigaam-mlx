"""Word-level timestamp utilities aligned with GigaAM upstream frame grids."""

from typing import List, Sequence

from .audio import SAMPLE_RATE


def compute_frame_shift(
    audio_length_samples: int, seq_len: int, sr: int = SAMPLE_RATE
) -> float:
    """Compute frame shift in seconds per encoder output frame."""
    if seq_len <= 0 or audio_length_samples <= 0:
        return 0.0
    return audio_length_samples / sr / seq_len


def token_to_piece(tokenizer, token_id: int) -> str:
    """Return raw token piece string for SentencePiece or CharTokenizer."""
    if hasattr(tokenizer, "id_to_str"):
        return tokenizer.id_to_str(token_id)
    if hasattr(tokenizer, "id_to_piece"):
        return tokenizer.id_to_piece(token_id)
    if hasattr(tokenizer, "IdToPiece"):
        return tokenizer.IdToPiece(token_id)
    raise AttributeError(
        f"Tokenizer {type(tokenizer).__name__} lacks id_to_str / id_to_piece / IdToPiece"
    )


def frames_to_words(
    tokenizer,
    token_ids: Sequence[int],
    token_frames: Sequence[int],
    frame_shift: float,
) -> List[dict]:
    """Group token-level frame indices into word-level timestamp dictionaries."""
    words: List[dict] = []
    current_chars: List[str] = []
    current_frames: List[int] = []

    def commit() -> None:
        if not current_chars:
            return
        text = "".join(current_chars).strip()
        if not text:
            current_chars.clear()
            current_frames.clear()
            return
        start = current_frames[0] * frame_shift
        end = (current_frames[-1] + 1) * frame_shift
        words.append({"text": text, "start": start, "end": end})
        current_chars.clear()
        current_frames.clear()

    for token_id, frame in zip(token_ids, token_frames):
        piece = token_to_piece(tokenizer, token_id)
        if piece.startswith("\u2581"):
            commit()
            piece = piece[1:]
        elif piece == " ":
            commit()
            continue
        current_chars.append(piece)
        current_frames.append(frame)

    commit()
    return words
