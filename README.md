# Real-Time Speech Translator

A Windows desktop-audio listener that streams speech to Deepgram for transcription and sends completed transcript segments to Gemini for English translation. Transcripts and translations appear in the console.

## Requirements

- Windows
- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- A Deepgram API key and a Gemini API key

The app captures system audio through a Windows loopback input.

## Setup

1. Set these environment variables in Windows or in a .env file:

   - `DEEPGRAM_API_KEY`
   - `GEMINI_API_KEY`
   The application reads them from the process environment. Restart your terminal if you added them in Windows Environment Variables.

2. In PowerShell, from the project directory, install the dependencies:

   ```powershell
   uv sync
   ```

3. Start the translator:

   ```powershell
   uv run main.py
   ```

   You can also run `open.bat` from the project directory.

Alternatively you can use the .exe from releases

Press **Ctrl+C** in the terminal to stop.

## Settings

Edit the constants near the top of `src/real_time/__init__.py`:

| Setting | Default | Effect |
| --- | --- | --- |
|`SOURCE_LANGUAGE` | `en` | Sets speech recognition language. When set to `en` no message is sent to Gemini as no translation is needed. Any language that Deepgram nova-3 supports is supported.
| `ENABLE_SEVEN_SECOND_FINALIZE` | `False` | When `True`, asks Deepgram to finalize the current transcript every 7 seconds during continuous speech. When `False`, transcripts are finalized based on detected pauses. |
| `MAX_TRANSCRIPT_INTERVAL_SECONDS` | `7.0` | Interval used by the 7-second finalize option. |
| `ENABLE_SPEAKER_DIARIZATION` | `True` | Adds speaker labels such as `[Speaker 0]` to transcript segments when supported by Deepgram. This uses additional Deepgram credits. |
| `ENDPOINTING_MS` | `400` | Silence duration Deepgram uses to detect a pause and finalize an utterance. |

The app captures audio, downmixes it to mono if it is multichannel, and sends it to Deepgram. Its bounded audio queue is about 2.7 seconds; if sending falls behind, it drops older queued audio to keep the transcript current.

Gemini receives the current transcript with up to two preceding transcripts for context. Deepgram interim results are not sent to Gemini; only finalized segments are translated.
