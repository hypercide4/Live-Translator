"""Live speech transcription and English translation."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from collections import deque

import numpy as np
import pyaudiowpatch as pyaudio
from deepgram import DeepgramClient
from deepgram.core.events import EventType
from dotenv import load_dotenv
from google import genai
from google.genai import types

CHUNK = 1024
MAX_QUEUED_AUDIO_CHUNKS = 128
ENDPOINTING_MS = 400

MAX_TRANSCRIPT_INTERVAL_SECONDS = 7.0
KEEPALIVE_INTERVAL_SECONDS = 8.0
DEEPGRAM_MODEL = "nova-3"

GEMINI_MODEL = "gemini-3.5-flash-lite"

if getattr(sys, "frozen", False):
    application_path = os.path.dirname(sys.executable)
else:
    application_path = os.path.dirname(os.path.abspath(__file__))

env_path = os.path.join(application_path, ".env")
load_dotenv(dotenv_path=env_path)

SYSTEM_PROMPT = (
    "You are a fast real-time speech subtitle translator into natural English. "
    "The input contains PREVIOUS CONTEXT and CURRENT TRANSCRIPT sections. "
    "Previous context is only for resolving references and sentence fragments: "
    "never translate it, quote it, or repeat it in your answer. Translate only the "
    "current transcript, even if it is incomplete. "
    "Translate Japanese or Chinese into natural English. Fix minor ASR typos if "
    "obvious from context, preserve proper names and titles, keep tone natural, "
    "and return ONLY the translation with no notes, labels, or explanations. "
)


def translate_text(
    client: genai.Client,
    context: tuple[tuple[str | None, str], ...],
) -> str:
    previous, current = context[:-1], context[-1]
    previous_text = "\n".join(
        f"[{lang}] {transcript}" if lang else transcript
        for lang, transcript in previous
    )
    current_lang, current_transcript = current
    current_text = (
        f"[{current_lang}] {current_transcript}" if current_lang else current_transcript
    )
    prompt_input = (
        f"PREVIOUS CONTEXT (do not translate):\n{previous_text or '(none)'}\n\n"
        f"CURRENT TRANSCRIPT (translate only this):\n{current_text}"
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt_input,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
            ),
        ),
    )
    return (response.text or "").strip()


def _translation_worker(
    client: genai.Client,
    jobs: queue.Queue[tuple[int, tuple[tuple[str | None, str], ...]]],
    stop_event: threading.Event,
) -> None:
    while not stop_event.is_set() or not jobs.empty():
        try:
            message_id, context = jobs.get(timeout=0.2)
        except queue.Empty:
            continue

        try:
            translation = translate_text(client, context)
            print(f"{message_id}: {translation}")
        except Exception as exc:
            print(f"[Gemini error #{message_id}: {exc}]")
        finally:
            jobs.task_done()


def parse_bool(val, default=False):
    if isinstance(val, bool):
        return val
    val = str(val).strip().upper()
    if val in ("Y", "YES", "TRUE", "1"):
        return True
    if val in ("N", "NO", "FALSE", "0", "F"):
        return False
    return default


def get_loopback_device(audio: pyaudio.PyAudio) -> dict:
    env_index = os.environ.get("LOOPBACK_INDEX")
    if env_index is not None:
        return audio.get_device_info_by_index(int(env_index))
    return audio.get_default_wasapi_loopback()


def main() -> None:
    global MULTIPLE_SPEAKERS, SYSTEM_PROMPT
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    if not os.environ.get("DEEPGRAM_API_KEY"):
        raise RuntimeError("DEEPGRAM_API_KEY environment variable is not set.")
    SOURCE_LANGUAGE = input(
        "choose language(zh for chinese, ja for japanese, en for english, ko for korean): "
    )
    if SOURCE_LANGUAGE not in ("ja", "zh", "en", "ko"):
        SOURCE_LANGUAGE = "en"
    ENABLE_SEVEN_SECOND_FINALIZE = input("enable SSF(Y/N): ")
    MULTIPLE_SPEAKERS = input("enable multiple speakers(Y/N): ")
    ENABLE_SEVEN_SECOND_FINALIZE = parse_bool(
        ENABLE_SEVEN_SECOND_FINALIZE, default=True
    )
    MULTIPLE_SPEAKERS = parse_bool(MULTIPLE_SPEAKERS, default=False)
    if MULTIPLE_SPEAKERS:
        SYSTEM_PROMPT += (
            "When the transcript includes labels like [Speaker 0], preserve those labels "
            "and keep each speaker's words with the correct label in your translation. "
            "Correct obvious recognition errors when the literal transcript is "
            "unnatural in context; do not carry nonsensical word choices into English, "
            "but do not add details that are not supported by the transcript. "
            "If a phrase is semantically odd and may be a misrecognized name, use "
            "context to identify it; do not translate a likely name literally. If the "
            "name remains uncertain, preserve it rather than inventing a different meaning."
        )

    client = genai.Client()
    deepgram_client = DeepgramClient(api_key=os.environ["DEEPGRAM_API_KEY"])

    jobs: queue.Queue[tuple[int, tuple[tuple[str | None, str], ...]]] = queue.Queue()
    stop_event = threading.Event()
    worker_thread = threading.Thread(
        target=_translation_worker, args=(client, jobs, stop_event), daemon=True
    )
    worker_thread.start()

    recent_transcripts: deque[tuple[str | None, str]] = deque(maxlen=3)
    transcript_lock = threading.Lock()
    message_id = 0
    final_parts: list[tuple[int | None, str]] = []
    audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=MAX_QUEUED_AUDIO_CHUNKS)
    capture_stop = threading.Event()
    socket_open = threading.Event()
    socket_closed = threading.Event()
    socket_errors: queue.Queue[Exception] = queue.Queue(maxsize=1)
    audio_drop_warning = threading.Event()
    audio = pyaudio.PyAudio()
    stream = None
    reader_thread = None
    sender_thread = None
    listener_thread = None

    try:
        loopback_device = get_loopback_device(audio)
        loopback_index = int(loopback_device["index"])
        capture_rate = int(loopback_device["defaultSampleRate"])
        channels = int(loopback_device["maxInputChannels"])
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=capture_rate,
            input=True,
            input_device_index=loopback_index,
            frames_per_buffer=CHUNK,
        )

        def reader_loop() -> None:
            while not capture_stop.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    pcm = np.frombuffer(data, dtype=np.int16)
                    if channels > 1:
                        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
                    chunk = pcm.tobytes()
                    try:
                        audio_queue.put_nowait(chunk)
                    except queue.Full:
                        if not audio_drop_warning.is_set():
                            print(
                                "[Audio queue full; dropping older audio to stay current]"
                            )
                            audio_drop_warning.set()
                        try:
                            audio_queue.get_nowait()
                            audio_queue.task_done()
                        except queue.Empty:
                            pass
                        try:
                            audio_queue.put_nowait(chunk)
                        except queue.Full:
                            pass
                except Exception as exc:
                    if not capture_stop.is_set():
                        print(f"[Audio read error] {exc}")
                        capture_stop.set()
                    break

        reader_thread = threading.Thread(target=reader_loop, daemon=True)
        reader_thread.start()

        def on_message(message: object) -> None:
            nonlocal message_id
            channel = getattr(message, "channel", None)
            alternatives = getattr(channel, "alternatives", None)
            if not alternatives:
                return

            alternative = alternatives[0]
            transcript = (getattr(alternative, "transcript", "") or "").strip()
            is_final = bool(getattr(message, "is_final", False))
            speech_final = bool(getattr(message, "speech_final", False))
            segment_added = False
            if transcript and (is_final or speech_final):
                words = getattr(alternative, "words", None) or []
                if words:
                    word_groups: list[tuple[int | None, list[str]]] = []
                    for word in words:
                        speaker = getattr(word, "speaker", None)
                        token = (
                            getattr(word, "punctuated_word", None)
                            or getattr(word, "word", "")
                        ).strip()
                        if not token:
                            continue
                        if word_groups and word_groups[-1][0] == speaker:
                            word_groups[-1][1].append(token)
                        else:
                            word_groups.append((speaker, [token]))

                    token_separator = (
                        "" if SOURCE_LANGUAGE.startswith(("ja", "zh")) else " "
                    )
                    final_parts.extend(
                        (speaker, token_separator.join(tokens))
                        for speaker, tokens in word_groups
                    )
                    segment_added = bool(word_groups)
                else:
                    final_parts.append((None, transcript))
                    segment_added = True

            forced_final = bool(getattr(message, "from_finalize", False))
            if not (speech_final or forced_final):
                return

            if transcript and not segment_added:
                final_parts.append((None, transcript))

            separator = "" if SOURCE_LANGUAGE.startswith(("ja", "zh")) else " "
            display_groups: list[tuple[int | None, list[str]]] = []
            for speaker, text in final_parts:
                if display_groups and display_groups[-1][0] == speaker:
                    display_groups[-1][1].append(text)
                else:
                    display_groups.append((speaker, [text]))
            complete_transcript = " ".join(
                f"[Speaker {speaker}] {separator.join(parts).strip()}"
                if speaker is not None
                else separator.join(parts).strip()
                for speaker, parts in display_groups
            ).strip()
            final_parts.clear()
            if not complete_transcript:
                return

            with transcript_lock:
                message_id += 1
                recent_transcripts.append((SOURCE_LANGUAGE, complete_transcript))
                context = tuple(recent_transcripts)
                current_id = message_id
            jobs.put((current_id, context))

        def on_error(error: object) -> None:
            exc = error if isinstance(error, Exception) else RuntimeError(str(error))
            try:
                socket_errors.put_nowait(exc)
            except queue.Full:
                pass
            socket_closed.set()

        def on_open(_: object) -> None:
            socket_open.set()

        def on_close(_: object) -> None:
            socket_closed.set()

        print(
            f"Connecting live stream on [{loopback_index}] -> Deepgram "
            f"({DEEPGRAM_MODEL}, {SOURCE_LANGUAGE}) -> {GEMINI_MODEL}..."
        )

        deepgram_options = {
            "model": DEEPGRAM_MODEL,
            "language": SOURCE_LANGUAGE,
            "encoding": "linear16",
            "sample_rate": capture_rate,
            "channels": 1,
            "smart_format": True,
            "interim_results": True,
            "endpointing": ENDPOINTING_MS,
        }
        if MULTIPLE_SPEAKERS:
            deepgram_options["diarize_model"] = "latest"

        with deepgram_client.listen.v1.connect(**deepgram_options) as connection:
            connection.on(EventType.OPEN, on_open)
            connection.on(EventType.MESSAGE, on_message)
            connection.on(EventType.ERROR, on_error)
            connection.on(EventType.CLOSE, on_close)

            def listen_loop() -> None:
                try:
                    connection.start_listening()
                except Exception as exc:
                    on_error(exc)

            listener_thread = threading.Thread(target=listen_loop, daemon=True)
            listener_thread.start()
            if not socket_open.wait(timeout=10):
                if not socket_errors.empty():
                    raise socket_errors.get()
                raise RuntimeError(
                    "Timed out waiting for the Deepgram WebSocket to open."
                )
            if socket_closed.is_set():
                raise RuntimeError("Deepgram WebSocket closed before it was ready.")

            def sender_loop() -> None:
                next_finalize_at = time.monotonic() + MAX_TRANSCRIPT_INTERVAL_SECONDS
                last_client_frame_at = time.monotonic()
                sent_audio_since_finalize = False
                while not capture_stop.is_set() or not audio_queue.empty():
                    try:
                        wait_seconds = 0.1
                        if ENABLE_SEVEN_SECOND_FINALIZE:
                            wait_seconds = min(
                                wait_seconds,
                                max(0.01, next_finalize_at - time.monotonic()),
                            )
                        chunk = audio_queue.get(timeout=wait_seconds)
                    except queue.Empty:
                        now = time.monotonic()
                        if (
                            not capture_stop.is_set()
                            and now - last_client_frame_at >= KEEPALIVE_INTERVAL_SECONDS
                        ):
                            try:
                                # Use Deepgram's text control frame; an empty audio frame can close the socket.
                                connection.send_keep_alive()
                            except Exception as exc:
                                on_error(exc)
                                capture_stop.set()
                                return
                            last_client_frame_at = time.monotonic()
                        if (
                            ENABLE_SEVEN_SECOND_FINALIZE
                            and sent_audio_since_finalize
                            and now >= next_finalize_at
                        ):
                            try:
                                connection.send_finalize()
                            except Exception as exc:
                                on_error(exc)
                                capture_stop.set()
                                return
                            sent_audio_since_finalize = False
                            next_finalize_at = (
                                time.monotonic() + MAX_TRANSCRIPT_INTERVAL_SECONDS
                            )
                            last_client_frame_at = time.monotonic()
                        continue
                    try:
                        connection.send_media(chunk)
                        last_client_frame_at = time.monotonic()
                        sent_audio_since_finalize = True
                    except Exception as exc:
                        on_error(exc)
                        capture_stop.set()
                        return
                    finally:
                        audio_queue.task_done()
                    if (
                        ENABLE_SEVEN_SECOND_FINALIZE
                        and time.monotonic() >= next_finalize_at
                    ):
                        try:
                            connection.send_finalize()
                        except Exception as exc:
                            on_error(exc)
                            capture_stop.set()
                            return
                        sent_audio_since_finalize = False
                        next_finalize_at = (
                            time.monotonic() + MAX_TRANSCRIPT_INTERVAL_SECONDS
                        )
                        last_client_frame_at = time.monotonic()
                try:
                    connection.send_finalize()
                    connection.send_close_stream()
                except Exception:
                    pass

            sender_thread = threading.Thread(target=sender_loop, daemon=True)
            sender_thread.start()
            print("Deepgram stream connected; listening...")

            while not socket_closed.wait(timeout=0.2):
                if not socket_errors.empty():
                    raise socket_errors.get()
                if capture_stop.is_set():
                    break
            if not socket_errors.empty():
                raise socket_errors.get()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        capture_stop.set()
        if reader_thread is not None:
            reader_thread.join(timeout=2.0)
        if sender_thread is not None:
            sender_thread.join(timeout=3.0)
        if listener_thread is not None:
            listener_thread.join(timeout=2.0)
        if stream is not None:
            stream.stop_stream()
            stream.close()
        audio.terminate()
        stop_event.set()
        worker_thread.join(timeout=5.0)


__all__ = ["main"]
