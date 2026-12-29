"""Audio: sources (WAV, mic), energy VAD, pluggable STT, voice pipeline."""

from .sarvam_tts import speaker_for_language
from .sentence_stream import SentenceStreamBuffer
from .sources import mic_chunks, read_wav, wav_chunks, write_wav
from .speech_coordinator import SpeechCoordinator, SpeechPriority, split_for_natural_speech
from .stt import FakeSTT, make_stt
from .tts_normalize import normalize_for_tts
from .vad import EnergyVAD, rms_dbfs
from .voice import VoiceEvent, VoicePipeline

__all__ = [
    "EnergyVAD",
    "FakeSTT",
    "SentenceStreamBuffer",
    "SpeechCoordinator",
    "SpeechPriority",
    "VoiceEvent",
    "VoicePipeline",
    "make_stt",
    "mic_chunks",
    "normalize_for_tts",
    "read_wav",
    "rms_dbfs",
    "speaker_for_language",
    "split_for_natural_speech",
    "wav_chunks",
    "write_wav",
]
