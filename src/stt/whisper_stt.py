# src/stt/whisper_stt.py

import torch
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


class ArabicWhisperSTT:
    MODEL_ID = "openai/whisper-large-v3"

    def __init__(self, hf_token: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.MODEL_ID,
            torch_dtype=dtype,
            token=hf_token,
            low_cpu_mem_usage=True,
        ).to(self.device)

        processor = AutoProcessor.from_pretrained(self.MODEL_ID, token=hf_token)

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=30,
            batch_size=4,
            torch_dtype=dtype,
            device=self.device,
        )
        # Store sample rate expected by the model (always 16 kHz for Whisper)
        self._sample_rate = 16_000

    def transcribe_bytes(self, audio_bytes: bytes, sample_rate: int = 16_000) -> str:
        """
        Accepts raw PCM bytes (int16) from st.audio_input().read()
        Passes a numpy float32 array directly — NO temp file, NO ffmpeg needed.
        """
        # int16 PCM → float32 normalised to [-1, 1]
        arr = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        arr /= 32_768.0

        # Resample if the mic recorded at a different rate
        if sample_rate != self._sample_rate:
            arr = self._resample(arr, sample_rate, self._sample_rate)

        # Pass dict with array + sampling_rate — pipeline accepts this directly
        result = self._pipe(
            {"array": arr, "sampling_rate": self._sample_rate},
            generate_kwargs={"language": "arabic", "task": "transcribe"},
        )
        return result["text"].strip()

    @staticmethod
    def _resample(arr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Simple linear resample — avoids librosa dependency."""
        ratio = target_sr / orig_sr
        new_len = int(len(arr) * ratio)
        return np.interp(
            np.linspace(0, len(arr) - 1, new_len),
            np.arange(len(arr)),
            arr
        )


_stt: ArabicWhisperSTT | None = None

def get_stt(hf_token: str) -> ArabicWhisperSTT:
    global _stt
    if _stt is None:
        _stt = ArabicWhisperSTT(hf_token)
    return _stt