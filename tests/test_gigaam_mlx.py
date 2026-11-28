"""Unit and parity tests for gigaam-mlx (batched inference, word timestamps, MLX VAD)."""

from collections.abc import Mapping
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import warnings
import wave
from unittest import mock

import mlx.core as mx
import numpy as np

from gigaam_mlx import (
    CharTokenizer,
    GigaAMMultilingualV2MLX,
    GigaAMVADMLX,
    GigaAMv4MLX,
    LanguageEmbedding,
    LanguageFiLM,
    MULTILINGUAL_V2_LANGUAGES,
    VAD_REPO,
    compute_frame_shift,
    compute_mel,
    frames_to_words,
    load_audio,
    load_model,
    load_vad_model,
    segment_audio_vad,
    speech_timestamps,
    transcribe_file,
)
from gigaam_mlx.audio import SAMPLE_RATE
from gigaam_mlx.model import rnnt_greedy_decode_batch, rnnt_greedy_decode_step_with_frames
from gigaam_mlx.transcribe import _expected_outputs, main as cli_main, write_json

LOCAL_MODEL_DIR = os.environ.get(
    "GIGAAM_MLX_MODEL_DIR", "/Users/alex/Documents/Projects/Test/gigaam-mlx"
)
TEST_AUDIO_PATH = os.environ.get(
    "GIGAAM_MLX_TEST_AUDIO", "/Users/alex/Documents/Projects/Test/audio_second_half.wav"
)
UPSTREAM_REPO_DIR = os.environ.get(
    "GIGAAM_UPSTREAM_DIR", "/Users/alex/Documents/Projects/Test/GigaAM"
)


def _write_wav(path: str, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    pcm = np.clip(audio, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(int16.tobytes())


def _has_local_variant(variant: str) -> bool:
    if not os.path.isdir(LOCAL_MODEL_DIR):
        return False
    mapping = {
        "v4_e2e_ctc": ("weights_v4_e2e_ctc.safetensors",),
        "v4_e2e_rnnt": ("weights_v4_e2e_rnnt.safetensors", "tokenizer_v4_e2e_rnnt.model"),
        "v3_e2e_ctc": ("weights_ctc.safetensors", "tokenizer_ctc.model"),
        "v3_e2e_rnnt": ("weights_rnnt.safetensors", "tokenizer_rnnt.model"),
        "multilingual_v2_rnnt": (
            "weights_multilingual_v2_rnnt.safetensors",
            "tokenizer_multilingual_v2_rnnt.model",
        ),
        "vad": ("weights_vad.safetensors",),
    }
    return all(os.path.isfile(os.path.join(LOCAL_MODEL_DIR, f)) for f in mapping[variant])


class TestBatchedParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.isfile(TEST_AUDIO_PATH):
            raise unittest.SkipTest(f"Test audio not found: {TEST_AUDIO_PATH}")
        cls.audio = load_audio(TEST_AUDIO_PATH)
        slices = [
            (2.0, 18080),
            (10.0, 59360),
            (25.0, 116320),
            (40.0, 195040),
        ]
        cls.mels = [
            compute_mel(cls.audio[int(s * SAMPLE_RATE) : int(s * SAMPLE_RATE) + n])
            for s, n in slices
        ]
        cls.mel_lens = [m.shape[0] for m in cls.mels]
        max_t = max(cls.mel_lens)
        cls.batch_np = np.zeros((len(cls.mels), max_t, 64), dtype=np.float32)
        for i, m in enumerate(cls.mels):
            cls.batch_np[i, : m.shape[0], :] = m

    def _assert_batched_matches_single(
        self,
        model_type: str,
        encoder_atol: float = 1e-3,
        mean_atol: float = 1e-5,
        language=None,
    ) -> None:
        if not _has_local_variant(model_type):
            self.skipTest(f"Local weights for {model_type} not present in {LOCAL_MODEL_DIR}")
        model, _ = load_model(model_type=model_type, repo_id=LOCAL_MODEL_DIR)
        enc_kwargs = {"language": language} if language is not None else {}

        single_enc = []
        single_dec = []
        for m in self.mels:
            enc, seq_len = model.encode(mx.array(m[np.newaxis]), **enc_kwargs)
            mx.eval(enc)
            self.assertIsInstance(seq_len, int)
            single_enc.append(np.asarray(enc[0]))
            single_dec.append(model.decode_with_timestamps(enc, seq_len))

        enc_b, out_lens = model.encode(
            mx.array(self.batch_np),
            lengths=mx.array(self.mel_lens, dtype=mx.int32),
            **enc_kwargs,
        )
        mx.eval(enc_b, out_lens)
        seq_lens = [int(v) for v in out_lens.tolist()]
        batch_dec = model.decode_batch(enc_b, seq_lens)

        enc_b_np = np.asarray(enc_b)
        for i, (enc_1, dec_1, enc_l, dec_b) in enumerate(
            zip(single_enc, single_dec, seq_lens, batch_dec)
        ):
            self.assertEqual(enc_l, enc_1.shape[1], f"{model_type} item {i} seq_len mismatch")
            abs_diff = np.abs(enc_b_np[i, :, :enc_l] - enc_1)
            max_diff = float(np.max(abs_diff))
            mean_diff = float(np.mean(abs_diff))
            self.assertLess(max_diff, encoder_atol, f"{model_type} item {i} max_diff={max_diff}")
            self.assertLess(mean_diff, mean_atol, f"{model_type} item {i} mean_diff={mean_diff}")
            self.assertEqual(dec_b, dec_1, f"{model_type} item {i} decoded mismatch")

        # batch_size=1 through decode_batch
        enc1, len1 = model.encode(mx.array(self.mels[1][np.newaxis]), **enc_kwargs)
        mx.eval(enc1)
        self.assertEqual(model.decode_batch(enc1, [int(len1)]), [single_dec[1]])

        # Zero-length item in a batch must stay NaN-free and preserve non-empty item
        pair_np = np.zeros((2, self.mel_lens[0], 64), dtype=np.float32)
        pair_np[0] = self.mels[0]
        enc_z, lens_z = model.encode(
            mx.array(pair_np), lengths=mx.array([self.mel_lens[0], 0], dtype=mx.int32), **enc_kwargs
        )
        mx.eval(enc_z, lens_z)
        self.assertFalse(bool(mx.any(mx.isnan(enc_z)).item()))
        self.assertEqual(lens_z.tolist(), [single_enc[0].shape[1], 0])
        self.assertEqual(model.decode_batch(enc_z, lens_z.tolist()), [single_dec[0], ([], [])])

    def test_zapformer_v4_ctc_batched_parity(self) -> None:
        self._assert_batched_matches_single("v4_e2e_ctc")

    def test_zapformer_v4_rnnt_batched_parity(self) -> None:
        self._assert_batched_matches_single("v4_e2e_rnnt")

    def test_conformer_v3_ctc_batched_parity(self) -> None:
        self._assert_batched_matches_single("v3_e2e_ctc")

    def test_conformer_v3_rnnt_batched_parity(self) -> None:
        self._assert_batched_matches_single("v3_e2e_rnnt")

    def test_zapformer_multilingual_v2_batched_parity(self) -> None:
        self._assert_batched_matches_single("multilingual_v2_rnnt", language="auto")
        self._assert_batched_matches_single("multilingual_v2_rnnt", language="ru")

    def test_rnnt_batch_window_and_max_symbols_invariance(self) -> None:
        if not _has_local_variant("v4_e2e_rnnt"):
            self.skipTest("Local v4_e2e_rnnt weights not available")
        model, _ = load_model("v4_e2e_rnnt", repo_id=LOCAL_MODEL_DIR)
        enc_b, out_lens = model.encode(
            mx.array(self.batch_np[:2, : self.mel_lens[1], :]),
            lengths=mx.array(self.mel_lens[:2], dtype=mx.int32),
        )
        mx.eval(enc_b, out_lens)
        seq_lens = [int(v) for v in out_lens.tolist()]

        dec_w1 = rnnt_greedy_decode_batch(model.decoder, model.joint, enc_b, seq_lens, window=1)
        dec_w16 = rnnt_greedy_decode_batch(model.decoder, model.joint, enc_b, seq_lens, window=16)
        self.assertEqual(dec_w1, dec_w16)

        single_max2 = []
        for idx, sl in enumerate(seq_lens):
            toks, frms, *_ = rnnt_greedy_decode_step_with_frames(
                model.decoder, model.joint, enc_b[idx : idx + 1], sl, max_symbols=2
            )
            single_max2.append((toks, frms))
        batch_max2 = rnnt_greedy_decode_batch(
            model.decoder, model.joint, enc_b, seq_lens, max_symbols=2, window=8
        )
        self.assertEqual(batch_max2, single_max2)


class TestWordTimestamps(unittest.TestCase):
    def test_frames_to_words_matches_upstream(self) -> None:
        tok_path = os.path.join(LOCAL_MODEL_DIR, "tokenizer_v4_e2e_rnnt.model")
        if not os.path.isfile(tok_path):
            self.skipTest(f"Tokenizer not found: {tok_path}")

        added = False
        if os.path.isdir(UPSTREAM_REPO_DIR) and UPSTREAM_REPO_DIR not in sys.path:
            sys.path.insert(0, UPSTREAM_REPO_DIR)
            added = True
        try:
            try:
                from gigaam.timestamps_utils import frames_to_words as pt_frames_to_words
            except ImportError:
                self.skipTest("Upstream GigaAM package not importable")

            char_tok = CharTokenizer()
            sample_str = "Привет,  мир 2026!"
            char_to_id = {c: i for i, c in enumerate(char_tok.vocab)}
            tok_ids = [char_to_id[c] for c in sample_str]
            tok_frames = [2 + i * 2 for i in range(len(tok_ids))]
            shift = 0.04

            mlx_words = frames_to_words(char_tok, tok_ids, tok_frames, shift)
            up_words = pt_frames_to_words(char_tok, tok_ids, tok_frames, shift)
            self.assertEqual(
                [(w["text"], w["start"], w["end"]) for w in mlx_words],
                [(w.text, w.start, w.end) for w in up_words],
            )
            self.assertEqual([w["text"] for w in mlx_words], ["Привет,", "мир", "2026!"])

            from sentencepiece import SentencePieceProcessor

            sp = SentencePieceProcessor()
            sp.load(tok_path)
            sp_tok_ids = [sp.unk_id()] + list(sp.encode("Привет, мир MLX!"))
            sp_frames = [i * 3 for i in range(len(sp_tok_ids))]
            mlx_sp = frames_to_words(sp, sp_tok_ids, sp_frames, shift)

            class _SpShim:
                def id_to_str(self, idx: int) -> str:
                    return sp.IdToPiece(idx)

            up_sp = pt_frames_to_words(_SpShim(), sp_tok_ids, sp_frames, shift)
            self.assertEqual(
                [(w["text"], w["start"], w["end"]) for w in mlx_sp],
                [(w.text, w.start, w.end) for w in up_sp],
            )

            self.assertEqual(compute_frame_shift(16000, 0), 0.0)
            self.assertAlmostEqual(compute_frame_shift(16000, 25), 0.04)
        finally:
            if added and UPSTREAM_REPO_DIR in sys.path:
                sys.path.remove(UPSTREAM_REPO_DIR)

    def test_offline_and_streaming_word_timestamps(self) -> None:
        if not os.path.isfile(TEST_AUDIO_PATH):
            self.skipTest(f"Test audio not found: {TEST_AUDIO_PATH}")
        if not (_has_local_variant("v4_e2e_ctc") and _has_local_variant("v4_e2e_rnnt")):
            self.skipTest("Local v4 weights not available")
        audio = load_audio(TEST_AUDIO_PATH)[10 * SAMPLE_RATE : 35 * SAMPLE_RATE]

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "clip.wav")
            _write_wav(wav_path, audio)

            for variant in ("v4_e2e_ctc", "v4_e2e_rnnt"):
                model, tok = load_model(variant, repo_id=LOCAL_MODEL_DIR)
                segs_1 = transcribe_file(
                    wav_path,
                    model=model,
                    tokenizer=tok,
                    batch_size=1,
                    word_timestamps=True,
                    max_chunk_sec=8.0,
                    verbose=False,
                )
                segs_4 = transcribe_file(
                    wav_path,
                    model=model,
                    tokenizer=tok,
                    batch_size=4,
                    word_timestamps=True,
                    max_chunk_sec=8.0,
                    verbose=False,
                )
                self.assertEqual(segs_1, segs_4, f"{variant} batch_size=1 vs 4 mismatch")
                self.assertGreater(len(segs_4), 0)

                for seg in segs_4:
                    words = seg.get("words") or []
                    self.assertGreater(len(words), 0)
                    prev_start = seg["start"]
                    for w in words:
                        self.assertTrue(w["text"])
                        self.assertLessEqual(seg["start"], w["start"])
                        self.assertLessEqual(w["start"], w["end"])
                        self.assertLessEqual(w["end"], seg["end"])
                        self.assertLessEqual(prev_start, w["start"])
                        prev_start = w["start"]

                clip_18s = audio[: 18 * SAMPLE_RATE]
                s_plain = model.create_stream(tok, future_context_ms=320, word_timestamps=False)
                s_words = model.create_stream(tok, future_context_ms=320, word_timestamps=True)
                held_before_flush = True
                for pos in range(0, len(clip_18s), 3200):
                    chunk = clip_18s[pos : pos + 3200]
                    s_plain.transcribe_partial(chunk)
                    s_words.transcribe_partial(chunk)
                    if s_words.text and not s_plain.text.startswith(s_words.text):
                        held_before_flush = False
                s_plain.flush()
                s_words.flush()
                self.assertTrue(held_before_flush)
                self.assertEqual(s_words.text, s_plain.text)
                self.assertGreater(len(s_words.words), 2)
                max_dur = len(clip_18s) / SAMPLE_RATE
                for w in s_words.words:
                    self.assertLessEqual(0.0, w["start"])
                    self.assertLessEqual(w["start"], w["end"])
                    self.assertLessEqual(w["end"], max_dur)

                s_words.reset()
                self.assertEqual(s_words.text, "")
                self.assertEqual(s_words.words, [])
                self.assertEqual(s_words.last_words, [])


class TestVadParity(unittest.TestCase):
    def test_vad_validation_and_load_guards(self) -> None:
        vad_stub = GigaAMVADMLX()
        with self.assertRaises(ValueError):
            segment_audio_vad(
                np.zeros(SAMPLE_RATE, dtype=np.float32),
                vad_stub,
                pad=0.2,
                merge_gap=0.7,
                strict_limit_duration=0.7,
            )

        with tempfile.TemporaryDirectory() as tmp:
            missing_file = os.path.join(tmp, "missing_vad.safetensors")
            with self.assertRaises(FileNotFoundError):
                load_vad_model(missing_file)

            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "gigaam_mlx", "version": "v4"}, f)
            mx.save_safetensors(os.path.join(tmp, "weights.safetensors"), {"dummy": mx.zeros((1,))})
            with self.assertRaises(ValueError):
                load_vad_model(tmp)

            # Auto-download fallback to VAD_REPO when local cache has no VAD weights
            if _has_local_variant("vad"):
                empty_cache = os.path.join(tmp, "empty_home_cache")
                os.makedirs(empty_cache, exist_ok=True)
                with (
                    mock.patch("os.path.expanduser", return_value=empty_cache),
                    mock.patch("huggingface_hub.snapshot_download", return_value=LOCAL_MODEL_DIR) as dl_mock,
                ):
                    vad_loaded = load_vad_model(None)
                dl_mock.assert_called_once_with(VAD_REPO)
                self.assertIsInstance(vad_loaded, GigaAMVADMLX)

    def test_vad_probs_and_timestamps_match_pytorch(self) -> None:
        if not os.path.isfile(TEST_AUDIO_PATH):
            self.skipTest(f"Test audio not found: {TEST_AUDIO_PATH}")
        if not _has_local_variant("vad"):
            self.skipTest(f"Local VAD weights not present in {LOCAL_MODEL_DIR}")
        try:
            import gigaam
            import torch
        except ImportError:
            self.skipTest("PyTorch gigaam package not installed")

        speech = load_audio(TEST_AUDIO_PATH)[: int(31.5 * SAMPLE_RATE)]
        clip = np.concatenate(
            [
                np.zeros(int(1.5 * SAMPLE_RATE), dtype=np.float32),
                speech,
                np.zeros(int(2.0 * SAMPLE_RATE), dtype=np.float32),
            ]
        )

        vad_mlx = load_vad_model(LOCAL_MODEL_DIR)
        probs_mlx = vad_mlx.speech_probs(clip, batch_size=2)

        vad_pt = gigaam.load_model("vad", device="cpu")
        with torch.inference_mode():
            probs_pt = vad_pt.speech_probs(torch.from_numpy(clip), batch_size=2).numpy()

        self.assertEqual(probs_mlx.shape, probs_pt.shape)
        max_diff = float(np.max(np.abs(probs_mlx - probs_pt)))
        self.assertLess(max_diff, 1e-4, f"VAD prob max_diff={max_diff}")

        dur = len(clip) / SAMPLE_RATE
        ts_mlx = speech_timestamps(probs_mlx, vad_mlx.step_sec, dur)
        from gigaam.vad_utils import speech_timestamps as pt_speech_timestamps

        ts_pt = pt_speech_timestamps(probs_pt, vad_pt.step_sec, dur)
        self.assertEqual(ts_mlx, ts_pt)

        chunks = segment_audio_vad(clip, vad_mlx, vad_batch_size=2, strict_limit_duration=15.0)
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertGreaterEqual(c["start_sec"], 0.0)
            self.assertLess(c["start_sec"], c["end_sec"])
            self.assertLessEqual(c["end_sec"], dur + 1e-9)
            self.assertLessEqual(c["end_sec"] - c["start_sec"], 15.0 + 1e-6)

        self.assertEqual(segment_audio_vad(np.zeros(32000, dtype=np.float32), vad_mlx), [])
        self.assertEqual(segment_audio_vad(np.zeros(100, dtype=np.float32), vad_mlx), [])


class TestCliAndOutputs(unittest.TestCase):
    def test_fail_fast_before_asr_model_load(self) -> None:
        with mock.patch("gigaam_mlx.load_model", side_effect=AssertionError("Should fail fast")):
            with self.assertRaises(ValueError):
                transcribe_file("nonexistent.wav", batch_size=0)
            with self.assertRaises(FileNotFoundError):
                transcribe_file("nonexistent.wav", vad=True, vad_model="/tmp/does_not_exist_vad.safetensors")

    def test_expected_outputs_and_cli_all_formats(self) -> None:
        self.assertEqual(
            _expected_outputs("/out", "call", "both", word_timestamps=False),
            ["/out/call.srt", "/out/call.txt"],
        )
        self.assertEqual(
            _expected_outputs("/out", "call", "both", word_timestamps=True),
            ["/out/call.srt", "/out/call.txt", "/out/call.json"],
        )
        self.assertEqual(
            _expected_outputs("/out", "call", "all", word_timestamps=False),
            ["/out/call.srt", "/out/call.txt", "/out/call.json"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "sample.json")
            write_json([{"start": 0.0, "end": 1.0, "text": "Привет"}], json_path)
            with open(json_path, encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["text"], "Привет")
            self.assertEqual(len(loaded["segments"]), 1)

            if not (
                os.path.isfile(TEST_AUDIO_PATH)
                and _has_local_variant("v4_e2e_ctc")
                and _has_local_variant("vad")
            ):
                return

            clip = load_audio(TEST_AUDIO_PATH)[10 * SAMPLE_RATE : 22 * SAMPLE_RATE]
            wav_path = os.path.join(tmp, "cli_clip.wav")
            out_dir = os.path.join(tmp, "out")
            _write_wav(wav_path, clip)

            argv = [
                "gigaam-mlx",
                wav_path,
                "--model-type",
                "ctc",
                "--model",
                LOCAL_MODEL_DIR,
                "--vad",
                "--word-timestamps",
                "--format",
                "all",
                "--batch-size",
                "4",
                "--output-dir",
                out_dir,
                "--quiet",
            ]
            stdout_buf = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout_buf):
                cli_main()
            self.assertEqual(stdout_buf.getvalue().strip(), "")

            srt_file = os.path.join(out_dir, "cli_clip.srt")
            txt_file = os.path.join(out_dir, "cli_clip.txt")
            json_file = os.path.join(out_dir, "cli_clip.json")
            self.assertTrue(os.path.isfile(srt_file))
            self.assertTrue(os.path.isfile(txt_file))
            self.assertTrue(os.path.isfile(json_file))

            with open(json_file, encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["text"])
            self.assertGreater(len(data["segments"]), 0)
            self.assertIn("words", data["segments"][0])

            with (
                mock.patch.object(sys, "argv", argv + ["--skip-existing"]),
                mock.patch("gigaam_mlx.load_model", side_effect=AssertionError("Should skip")),
            ):
                cli_main()


class TestMultilingualV2(unittest.TestCase):
    def test_language_embedding_validation_and_mixtures(self) -> None:
        self.assertEqual(len(MULTILINGUAL_V2_LANGUAGES), 21)
        emb = LanguageEmbedding()
        self.assertEqual(emb.slots["auto"], 0)
        self.assertEqual(emb._vector("kz").tolist(), emb._vector("kk").tolist())

        v_hyphen = np.asarray(emb.encode_tags("ru-en", batch_size=1)[0])
        self.assertAlmostEqual(float(v_hyphen[emb.slots["ru"]]), 0.5, places=6)
        self.assertAlmostEqual(float(v_hyphen[emb.slots["en"]]), 0.5, places=6)

        v_json = np.asarray(emb.encode_tags('["ru", "en"]', batch_size=1)[0])
        np.testing.assert_allclose(v_json, v_hyphen, atol=1e-6)

        v_map = np.asarray(emb.encode_tags({"ru": 3.0, "en": 1.0}, batch_size=1)[0])
        self.assertAlmostEqual(float(v_map[emb.slots["ru"]]), 0.75, places=6)
        self.assertAlmostEqual(float(v_map[emb.slots["en"]]), 0.25, places=6)

        v_json_obj = np.asarray(emb.encode_tags('{"ru": 0.7, "en": 0.3}', batch_size=1)[0])
        self.assertAlmostEqual(float(v_json_obj[emb.slots["ru"]]), 0.7, places=6)
        self.assertAlmostEqual(float(v_json_obj[emb.slots["en"]]), 0.3, places=6)

        batch_vecs = np.asarray(emb.encode_tags(["ru", "en"], batch_size=2))
        self.assertEqual(batch_vecs.shape, (2, 32))
        self.assertEqual(float(batch_vecs[0, emb.slots["ru"]]), 1.0)
        self.assertEqual(float(batch_vecs[1, emb.slots["en"]]), 1.0)

        nested_vecs = np.asarray(emb.encode_tags([["ru", "en"], "kk"], batch_size=2))
        np.testing.assert_allclose(nested_vecs[0], v_hyphen, atol=1e-6)
        self.assertEqual(float(nested_vecs[1, emb.slots["kk"]]), 1.0)

        for bad in (
            "xx",
            "",
            {},
            "{}",
            "[]",
            {"ru": -1.0},
            {"ru": 0.0},
            {"ru": float("nan")},
            {"ru": float("inf")},
            {"ru": float("inf"), "en": 1.0},
            {"ru": 10**400},
            '{"ru": ' + ("9" * 400) + "}",
            {"ru": True},
            {"ru": np.bool_(True)},
            {1: 1.0},
            '["ru", 1]',
        ):
            with self.assertRaises(ValueError):
                emb._vector(bad)  # type: ignore[arg-type]

        with warnings.catch_warnings(record=True) as caught_warn:
            warnings.simplefilter("always", RuntimeWarning)
            v_large = emb._vector({"ru": 1e38, "en": 1e38})
        self.assertEqual([w for w in caught_warn if issubclass(w.category, RuntimeWarning)], [])
        self.assertAlmostEqual(float(v_large[emb.slots["ru"]]), 0.5, places=6)
        self.assertAlmostEqual(float(v_large[emb.slots["en"]]), 0.5, places=6)

        film = LanguageFiLM([16], embedding_dim=8, every_n=1)
        out_f16 = film(mx.zeros((1, 4, 16), dtype=mx.float16), 0, mx.zeros((1, 8), dtype=mx.float32))
        self.assertEqual(out_f16.dtype, mx.float16)

        with self.assertRaises(ValueError):
            emb.encode_tags(["ru", "en"], batch_size=3)
        with self.assertRaises(ValueError):
            LanguageEmbedding(default_tag=["ru", "en"])
        with self.assertRaises(ValueError):
            LanguageEmbedding(default_tag="")
        with self.assertRaises(ValueError):
            LanguageEmbedding(default_tag="bogus")

    def test_fail_fast_before_weight_load(self) -> None:
        with (
            mock.patch("huggingface_hub.snapshot_download", side_effect=AssertionError("Should fail fast")),
            mock.patch("mlx.core.load", side_effect=AssertionError("Should fail fast")),
        ):
            with self.assertRaises(ValueError):
                load_model("multilingual", language="bogus")
            with self.assertRaises(ValueError):
                load_model("ctc", repo_id="some/repo", language="bogus")
            with self.assertRaises(ValueError):
                load_model("multilingual", language=["ru", "en"])
            with self.assertRaises(ValueError):
                load_model("ctc", dtype="int8")

        with (
            mock.patch(
                "gigaam_mlx.transcribe._resolve_vad_instance",
                side_effect=AssertionError("Should fail fast"),
            ),
            mock.patch("gigaam_mlx.load_model", side_effect=AssertionError("Should fail fast")),
        ):
            with self.assertRaises(ValueError):
                transcribe_file("nonexistent.wav", model_type="multilingual", language="bogus")
            with self.assertRaises(ValueError):
                transcribe_file(
                    "nonexistent.wav",
                    model_type="ctc",
                    repo_id=LOCAL_MODEL_DIR,
                    language="bogus",
                    vad=True,
                )
            with self.assertRaises(ValueError):
                transcribe_file("nonexistent.wav", model_type="multilingual", language=["ru"])

        for extra_argv in (
            ["--model-type", "multilingual", "--language", "bogus", "--vad"],
            ["--model", LOCAL_MODEL_DIR, "--language", "bogus", "--vad"],
            ["--model-type", "multilingual", "--language", '{"ru": ' + ("9" * 400) + "}"],
        ):
            with (
                mock.patch(
                    "gigaam_mlx.transcribe._resolve_vad_instance",
                    side_effect=AssertionError("Should fail fast"),
                ),
                mock.patch("gigaam_mlx.load_model", side_effect=AssertionError("Should fail fast")),
                mock.patch.object(sys, "argv", ["gigaam-mlx", "nonexistent.wav", *extra_argv]),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as cm:
                    cli_main()
                self.assertNotEqual(cm.exception.code, 0)

    def test_multilingual_conditioning_streaming_and_fp16(self) -> None:
        if not os.path.isfile(TEST_AUDIO_PATH):
            self.skipTest(f"Test audio not found: {TEST_AUDIO_PATH}")
        if not _has_local_variant("multilingual_v2_rnnt"):
            self.skipTest("Local multilingual_v2_rnnt weights not available")

        audio = load_audio(TEST_AUDIO_PATH)[10 * SAMPLE_RATE : 29 * SAMPLE_RATE]
        mel = compute_mel(audio)
        mel_mx = mx.array(mel[np.newaxis])

        model, tok = load_model("multilingual", repo_id=LOCAL_MODEL_DIR, language="ru")
        self.assertIsInstance(model, GigaAMMultilingualV2MLX)

        enc_ru, len_ru = model.encode(mel_mx, language="ru")
        enc_en, len_en = model.encode(mel_mx, language="en")
        mx.eval(enc_ru, enc_en)
        self.assertEqual(int(len_ru), int(len_en))
        cond_diff = float(np.mean(np.abs(np.asarray(enc_ru) - np.asarray(enc_en))))
        self.assertGreater(cond_diff, 1e-3)

        # Per-batch mixed languages must match separate single-item encodes
        mels = [compute_mel(audio[: 4 * SAMPLE_RATE]), compute_mel(audio[4 * SAMPLE_RATE : 11 * SAMPLE_RATE])]
        mlens = [m.shape[0] for m in mels]
        bnp = np.zeros((2, max(mlens), 64), dtype=np.float32)
        bnp[0, : mlens[0]] = mels[0]
        bnp[1, : mlens[1]] = mels[1]
        single_decs = []
        for m, lang in zip(mels, ["ru", "en"]):
            e1, l1 = model.encode(mx.array(m[np.newaxis]), language=lang)
            mx.eval(e1)
            single_decs.append(model.decode_with_timestamps(e1, int(l1)))
        eb, lb = model.encode(
            mx.array(bnp), lengths=mx.array(mlens, dtype=mx.int32), language=["ru", "en"]
        )
        mx.eval(eb, lb)
        self.assertEqual(model.decode_batch(eb, [int(v) for v in lb.tolist()]), single_decs)

        # Streaming with word timestamps and set_language
        s_plain = model.create_stream(tok, future_context_ms=320, word_timestamps=False, language="ru")
        s_words = model.create_stream(tok, future_context_ms=320, word_timestamps=True, language="ru")
        for pos in range(0, len(audio), 3200):
            chunk = audio[pos : pos + 3200]
            s_plain.transcribe_partial(chunk)
            s_words.transcribe_partial(chunk)
        s_plain.flush()
        s_words.flush()
        self.assertEqual(s_words.text, s_plain.text)
        self.assertGreater(len(s_words.words), 2)
        prev = 0.0
        max_dur = len(audio) / SAMPLE_RATE
        for w in s_words.words:
            self.assertLessEqual(prev, w["start"])
            self.assertLessEqual(w["start"], w["end"])
            self.assertLessEqual(w["end"], max_dur)
            prev = w["start"]

        # Atomic set_language: invalid language or mid-reset failure must not corrupt state
        pre_state = s_words.encoder_state
        pre_emb = s_words._lang_embedding
        pre_text = s_words.text
        pre_words = s_words.words
        with self.assertRaises(ValueError):
            s_words.set_language("bogus")
        self.assertEqual(s_words.language, "ru")
        self.assertIs(s_words.encoder_state, pre_state)
        self.assertIs(s_words._lang_embedding, pre_emb)
        self.assertEqual(s_words.text, pre_text)
        self.assertEqual(s_words.words, pre_words)

        with mock.patch.object(
            model.encoder, "create_stream_state", side_effect=RuntimeError("state failure")
        ):
            with self.assertRaises(RuntimeError):
                s_words.set_language("en")
        self.assertEqual(s_words.language, "ru")
        self.assertIs(s_words.encoder_state, pre_state)
        self.assertIs(s_words._lang_embedding, pre_emb)

        class _SingleReadMapping(Mapping):
            def __init__(self):
                self._reads = 0

            def __iter__(self):
                self._reads += 1
                if self._reads > 1:
                    raise RuntimeError("mapping read more than once")
                yield "kk"

            def __len__(self):
                return 1

            def __getitem__(self, key):
                if key == "kk":
                    return 1.0
                raise KeyError(key)

        s_words.set_language(_SingleReadMapping())
        self.assertEqual(s_words._words, [])

        s_words.set_language("en")
        self.assertEqual(s_words.text, "")
        self.assertEqual(s_words.words, [])
        self.assertEqual(s_words.last_words, [])
        for pos in range(0, len(audio), 3200):
            s_words.transcribe_partial(audio[pos : pos + 3200])
        s_words.flush()
        self.assertTrue(s_words.text)

        # Warning when passing language to non-multilingual stream
        if _has_local_variant("v4_e2e_ctc"):
            v4_ctc, v4_tok = load_model("v4_e2e_ctc", repo_id=LOCAL_MODEL_DIR)
            with self.assertWarns(UserWarning):
                v4_stream = v4_ctc.create_stream(v4_tok, language="ru")
            with self.assertWarns(UserWarning):
                v4_stream.set_language("en")

        # FP16 runtime sanity + FP32 language embedding / late fusion preservation
        m16, t16 = load_model("multilingual", repo_id=LOCAL_MODEL_DIR, dtype="float16", language="ru")
        self.assertEqual(m16.encoder.out_norm.scale.dtype, mx.float16)
        assert m16.language_embedding is not None and m16.language_fusion is not None
        self.assertEqual(m16.language_embedding.weight.dtype, mx.float32)
        self.assertEqual(m16.language_fusion.fc1.weight.dtype, mx.float32)
        self.assertEqual(m16.language_fusion.fc2.weight.dtype, mx.float32)
        e16, l16 = m16.encode(mel_mx)
        mx.eval(e16)
        self.assertEqual(e16.dtype, mx.float16)
        self.assertFalse(bool(mx.any(mx.isnan(e16)).item()))
        self.assertTrue(t16.decode(m16.decode(e16, int(l16))))

    def test_multilingual_matches_pytorch(self) -> None:
        if not os.path.isfile(TEST_AUDIO_PATH):
            self.skipTest(f"Test audio not found: {TEST_AUDIO_PATH}")
        if not _has_local_variant("multilingual_v2_rnnt"):
            self.skipTest("Local multilingual_v2_rnnt weights not available")

        added = False
        if os.path.isdir(UPSTREAM_REPO_DIR) and UPSTREAM_REPO_DIR not in sys.path:
            sys.path.insert(0, UPSTREAM_REPO_DIR)
            added = True
        try:
            try:
                import omegaconf
                import torch
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file as pt_load_safetensors
                from gigaam.model import GigaAMDualASR
                from gigaam.streaming import GigaAMStreaming

                cfg_path = hf_hub_download(
                    "ai-sage/GigaAM-Multilingual-v2",
                    "config.json",
                    revision="rnnt",
                    local_files_only=True,
                )
                sf_path = hf_hub_download(
                    "ai-sage/GigaAM-Multilingual-v2",
                    "model.safetensors",
                    revision="rnnt",
                    local_files_only=True,
                )
                tok_path = hf_hub_download(
                    "ai-sage/GigaAM-Multilingual-v2",
                    "e2e_tokenizer.model",
                    revision="rnnt",
                    local_files_only=True,
                )
            except Exception as exc:
                self.skipTest(f"Cached PyTorch Multilingual-v2 reference unavailable: {exc}")

            with open(cfg_path, encoding="utf-8") as f:
                raw_cfg = json.load(f)["cfg"]
            raw_cfg["decodings"]["e2e"]["model_path"] = tok_path
            raw_cfg["decodings"]["raw"]["model_path"] = tok_path
            with mock.patch("warnings.warn"):
                pt_model = GigaAMDualASR(omegaconf.OmegaConf.create(raw_cfg))
            sd = {k.removeprefix("model."): v for k, v in pt_load_safetensors(sf_path).items()}
            pt_model.load_state_dict(sd, strict=False)
            pt_model = pt_model.float().eval()

            mlx_model, tok = load_model("multilingual_v2_rnnt", repo_id=LOCAL_MODEL_DIR, dtype="float32")
            clip = load_audio(TEST_AUDIO_PATH)[10 * SAMPLE_RATE : 15 * SAMPLE_RATE].copy()
            mel = compute_mel(clip)
            pt_wav = torch.from_numpy(clip).unsqueeze(0)
            pt_wav_len = torch.tensor([len(clip)], dtype=torch.long)

            with torch.inference_mode():
                for lang in ("auto", "ru"):
                    pt_enc, pt_enc_len = pt_model.forward(pt_wav, pt_wav_len, language=lang)
                    pt_text, pt_words = pt_model._decode(pt_enc, pt_enc_len, pt_wav_len, word_timestamps=True)["e2e"][0]
                    pt_words_list = [(w.text, round(w.start, 3), round(w.end, 3)) for w in (pt_words or [])]

                    mlx_enc, mlx_len = mlx_model.encode(mx.array(mel[np.newaxis]), language=lang)
                    mx.eval(mlx_enc)
                    abs_diff = np.abs(np.asarray(mlx_enc) - pt_enc.numpy())
                    self.assertLess(float(np.mean(abs_diff)), 1e-4)
                    self.assertLess(float(np.max(abs_diff)), 1e-3)

                    toks, frms = mlx_model.decode_with_timestamps(mlx_enc, int(mlx_len))
                    self.assertEqual(tok.decode(toks), pt_text)
                    shift = compute_frame_shift(len(clip), int(mlx_len))
                    mlx_words = [
                        (w["text"], round(w["start"], 3), round(w["end"], 3))
                        for w in frames_to_words(tok, toks, frms, shift)
                    ]
                    self.assertEqual(mlx_words, pt_words_list)

                pt_stream = GigaAMStreaming(pt_model, future_context_ms=320, language="ru")
                mlx_stream = mlx_model.create_stream(tok, future_context_ms=320, language="ru")
                pt_deltas, mlx_deltas = [], []
                for pos in range(0, len(clip), 3200):
                    chunk = clip[pos : pos + 3200]
                    pt_deltas.append(pt_stream.transcribe_partial(torch.from_numpy(chunk), final=False)["e2e"].text)
                    mlx_deltas.append(mlx_stream.transcribe_partial(chunk, final=False))
                pt_deltas.append(pt_stream.flush()["e2e"].text)
                mlx_deltas.append(mlx_stream.flush())
                self.assertEqual(mlx_deltas, pt_deltas)
                self.assertEqual(mlx_stream.text, "".join(pt_deltas))
        finally:
            if added and UPSTREAM_REPO_DIR in sys.path:
                sys.path.remove(UPSTREAM_REPO_DIR)

    def test_multilingual_cli_end_to_end(self) -> None:
        if not (
            os.path.isfile(TEST_AUDIO_PATH)
            and _has_local_variant("multilingual_v2_rnnt")
            and _has_local_variant("vad")
        ):
            self.skipTest("Required audio, multilingual_v2_rnnt, or VAD weights not available")

        clip = load_audio(TEST_AUDIO_PATH)[10 * SAMPLE_RATE : 22 * SAMPLE_RATE]
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "ml_clip.wav")
            out_dir = os.path.join(tmp, "out")
            _write_wav(wav_path, clip)
            argv = [
                "gigaam-mlx",
                wav_path,
                "--model-type",
                "multilingual",
                "--model",
                LOCAL_MODEL_DIR,
                "--language",
                "ru",
                "--vad",
                "--word-timestamps",
                "--format",
                "all",
                "--batch-size",
                "4",
                "--output-dir",
                out_dir,
                "--quiet",
            ]
            stdout_buf = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout_buf):
                cli_main()
            self.assertEqual(stdout_buf.getvalue().strip(), "")
            for ext in ("srt", "txt", "json"):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f"ml_clip.{ext}")))
            with open(os.path.join(out_dir, "ml_clip.json"), encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["text"])
            self.assertGreater(len(data["segments"]), 0)
            self.assertIn("words", data["segments"][0])

    def test_mixed_directory_and_tokenizer_binding(self) -> None:
        if not (_has_local_variant("multilingual_v2_rnnt") and _has_local_variant("v4_e2e_rnnt")):
            self.skipTest("Requires local multilingual_v2_rnnt and v4_e2e_rnnt weights")

        ml_w = os.path.join(LOCAL_MODEL_DIR, "weights_multilingual_v2_rnnt.safetensors")
        ml_t = os.path.join(LOCAL_MODEL_DIR, "tokenizer_multilingual_v2_rnnt.model")
        v4_w = os.path.join(LOCAL_MODEL_DIR, "weights_v4_e2e_rnnt.safetensors")
        v4_t = os.path.join(LOCAL_MODEL_DIR, "tokenizer_v4_e2e_rnnt.model")

        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(ml_w, os.path.join(tmp, "weights.safetensors"))
            os.symlink(ml_t, os.path.join(tmp, "tokenizer.model"))
            os.symlink(v4_w, os.path.join(tmp, "weights_v4_e2e_rnnt.safetensors"))
            os.symlink(v4_t, os.path.join(tmp, "tokenizer_v4_e2e_rnnt.model"))
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_type": "gigaam_mlx",
                        "version": "multilingual_v2",
                        "tokenizer": "tokenizer.model",
                    },
                    f,
                )

            # Generic multilingual config.json must not override named v4 weights
            m_v4, t_v4 = load_model("rnnt", repo_id=tmp)
            self.assertIsInstance(m_v4, GigaAMv4MLX)
            self.assertNotIsInstance(m_v4, GigaAMMultilingualV2MLX)
            self.assertEqual(t_v4.get_piece_size(), 1024)

            # Removing named v4 weights falls back to generic multilingual + binds 4026-piece tokenizer
            os.unlink(os.path.join(tmp, "weights_v4_e2e_rnnt.safetensors"))
            with self.assertWarns(UserWarning):
                m_ml, t_ml = load_model("rnnt", repo_id=tmp)
            self.assertIsInstance(m_ml, GigaAMMultilingualV2MLX)
            self.assertEqual(t_ml.get_piece_size(), 4026)

            # Custom tokenizer filename in config.json must be respected
            custom_tok = os.path.join(tmp, "custom.model")
            os.rename(os.path.join(tmp, "tokenizer.model"), custom_tok)
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_type": "gigaam_mlx",
                        "version": "multilingual_v2",
                        "tokenizer": "custom.model",
                    },
                    f,
                )
            m_custom, t_custom = load_model("multilingual", repo_id=tmp)
            self.assertIsInstance(m_custom, GigaAMMultilingualV2MLX)
            self.assertEqual(t_custom.get_piece_size(), 4026)

            # Mismatched tokenizer vocabulary size must raise ValueError cleanly
            os.unlink(custom_tok)
            os.symlink(v4_t, os.path.join(tmp, "tokenizer.model"))
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "gigaam_mlx", "version": "multilingual_v2"}, f)
            with self.assertRaises(ValueError):
                load_model("multilingual", repo_id=tmp)


if __name__ == "__main__":
    unittest.main()
