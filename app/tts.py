"""Text-to-speech provider selection.

``TTS_PROVIDER`` picks the service: ``elevenlabs`` (default, cloud) or ``kokoro`` (local model).
"""

from typing import TYPE_CHECKING

from pipecat.services.tts_service import TTSService

if TYPE_CHECKING:
    import aiohttp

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
    http_session: "aiohttp.ClientSession | None" = None,
) -> TTSService:
    """Build the TTS service for ``provider``.

    Kokoro is imported only when selected, so the ElevenLabs path never loads the ONNX model code.
    Kokoro loads its model synchronously in the constructor, from Pipecat's default cache
    (``~/.cache/pipecat/kokoro-onnx``), which the Docker image pre-populates at build time.
    """
    provider = validate_tts_provider(provider)

    if provider == "elevenlabs":
        # The HTTP service (one streamed request per sentence), not the WebSocket one: on the
        # WebSocket, ElevenLabs sometimes sent a context's final message before its audio, and
        # Pipecat 1.15 then dropped that reply's audio (silent turns after a tool call).
        from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService

        if not elevenlabs_api_key or not elevenlabs_voice_id:
            raise ValueError(
                "TTS_PROVIDER=elevenlabs requires ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID"
            )
        if http_session is None:
            raise ValueError("TTS_PROVIDER=elevenlabs requires an aiohttp session")
        return ElevenLabsHttpTTSService(
            api_key=elevenlabs_api_key,
            aiohttp_session=http_session,
            settings=ElevenLabsHttpTTSService.Settings(voice=elevenlabs_voice_id),
        )

    from pipecat.services.kokoro.tts import KokoroTTSService

    return KokoroTTSService(settings=KokoroTTSService.Settings(voice=KOKORO_VOICE))
