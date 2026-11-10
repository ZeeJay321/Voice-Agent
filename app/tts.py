"""Text-to-speech provider selection.

``TTS_PROVIDER`` picks the service: ``elevenlabs`` (default, cloud) or ``kokoro`` (local model).
"""

from pipecat.services.tts_service import TTSService

TTS_PROVIDERS = ("elevenlabs", "kokoro")

# Must exist in Kokoro's voices-v1.0.bin; the Docker build constructs the service with it,
# which fails the build if the voice is missing.
KOKORO_VOICE = "af_heart"


def validate_tts_provider(value: str) -> str:
    """Normalize a TTS provider name, raising ``ValueError`` if it is not supported."""
    provider = value.strip().lower()
    if provider not in TTS_PROVIDERS:
        raise ValueError(
            f"Unknown TTS_PROVIDER {value!r}. Expected one of: {', '.join(TTS_PROVIDERS)}"
        )
    return provider


def create_tts_service(
    provider: str,
    *,
    elevenlabs_api_key: str | None = None,
    elevenlabs_voice_id: str | None = None,
) -> TTSService:
    """Build the TTS service for ``provider``.

    Kokoro is imported only when selected, so the ElevenLabs path never loads the ONNX model code.
    Kokoro loads its model synchronously in the constructor, from Pipecat's default cache
    (``~/.cache/pipecat/kokoro-onnx``), which the Docker image pre-populates at build time.
    """
    provider = validate_tts_provider(provider)

    if provider == "elevenlabs":
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

        if not elevenlabs_api_key or not elevenlabs_voice_id:
            raise ValueError(
                "TTS_PROVIDER=elevenlabs requires ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID"
            )
        return ElevenLabsTTSService(
            api_key=elevenlabs_api_key,
            settings=ElevenLabsTTSService.Settings(voice=elevenlabs_voice_id),
        )

    from pipecat.services.kokoro.tts import KokoroTTSService

    return KokoroTTSService(settings=KokoroTTSService.Settings(voice=KOKORO_VOICE))
