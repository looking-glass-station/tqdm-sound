"""Mixes every sound into one audio stream, so sounds can overlap."""

import threading
import time
from typing import Any, Callable, List, Optional

import numpy as np

try:
    import sounddevice as sd
except OSError:
    # The PortAudio library is missing: progress bars still work, silently.
    sd = None

CHANNELS = 2
BLOCK_FRAMES = 512  # sounds start on a block boundary: about 12 ms at 44.1 kHz
MAX_VOICES = 16
IDLE_SECONDS = 1.0
RETRY_SECONDS = 1.0


def prepare(data: np.ndarray, samplerate: int, target_rate: int) -> np.ndarray:
    """
    Convert mono or multichannel audio to float32 stereo at target_rate.

    Resampling is linear interpolation. Channels after the second are dropped.
    """
    if data.ndim == 1:
        data = data[:, None]
    data = np.repeat(data, CHANNELS, axis=1) if data.shape[1] == 1 else data[:, :CHANNELS]
    if samplerate != target_rate and len(data):
        times = np.arange(round(len(data) * target_rate / samplerate)) * samplerate / target_rate
        source = np.arange(len(data))
        data = np.column_stack([np.interp(times, source, channel) for channel in data.T])
    return np.ascontiguousarray(data, dtype=np.float32)


class _Voice:
    """One sound being played."""

    __slots__ = ("key", "data", "volume", "position")

    def __init__(self, key: str, data: np.ndarray, volume: float) -> None:
        self.key = key
        self.data = data
        self.volume = volume
        self.position = 0


class AudioState:
    """
    Settings shared with the audio and input threads.

    Those threads hold this instead of the TqdmSound that owns it, so they do not
    keep an unused TqdmSound alive.
    """

    def __init__(self, background_volume: float) -> None:
        self.muted = False
        self.background_volume = background_volume
        self.last_activity_time = time.time()


class Mixer:
    """
    Plays overlapping sounds and a looping background through one output stream.

    The stream opens when first needed and stops after a second with nothing to
    play, because an open stream can keep a computer awake.

    Lock order: _stream_lock, then _lock. The audio callback only takes _lock, so
    _lock must never be held while a stream is being stopped or closed. The locks
    are reentrant because garbage collecting an abandoned bar plays its end tone,
    which can happen in a thread that already holds one.
    """

    def __init__(
        self,
        samplerate: int,
        background: np.ndarray,
        state: AudioState,
        on_error: Callable[[Exception], None],
    ) -> None:
        self._samplerate = samplerate
        self._background = background
        self._state = state
        self._on_error = on_error

        self._lock = threading.RLock()
        self._voices: List[_Voice] = []
        self._background_on = False
        self._background_position = 0
        self._idle_frames = 0
        self._running = False

        self._stream_lock = threading.RLock()
        self._stream: Optional[Any] = None
        self._retry_at = 0.0

    def play(self, key: str, data: np.ndarray, volume: float) -> None:
        """
        Start a sound on top of whatever is already playing.

        A sound is skipped if one with the same key has not started yet, so very
        fast loops do not stack hundreds of clicks on the same instant.
        """
        with self._lock:
            if len(self._voices) < MAX_VOICES and not any(
                voice.key == key and voice.position == 0 for voice in self._voices
            ):
                self._voices.append(_Voice(key, data, volume))
        self._ensure_stream()

    def set_background(self, on: bool) -> None:
        """Start or stop the background loop."""
        with self._lock:
            if on and not self._background_on:
                self._background_position = 0
            self._background_on = on
        if on:
            self._ensure_stream()

    def close(self) -> None:
        """Stop the background, let sounds already playing finish, then close the stream."""
        self.set_background(False)
        with self._lock:
            longest = max((len(v.data) - v.position for v in self._voices), default=0)
        deadline = time.monotonic() + longest / self._samplerate + 0.5
        while self._voices and self._is_active() and time.monotonic() < deadline:
            time.sleep(0.01)
        with self._stream_lock:
            self._close_stream()

    def _is_active(self) -> bool:
        """Whether the stream is still asking for audio. False if its device was lost."""
        stream = self._stream
        try:
            return self._running and stream is not None and bool(stream.active)
        except Exception:
            return False

    def _ensure_stream(self) -> None:
        """Open the stream if it is not running, waiting between failed attempts."""
        if self._is_active():
            return
        error: Optional[Exception] = None
        with self._stream_lock:
            if self._is_active():
                return
            if time.monotonic() < self._retry_at:
                self._drop_voices()
                return
            self._close_stream()
            try:
                if sd is None:
                    raise OSError("PortAudio library not found")
                self._stream = sd.OutputStream(
                    samplerate=self._samplerate,
                    blocksize=BLOCK_FRAMES,
                    channels=CHANNELS,
                    dtype="float32",
                    callback=self._callback,
                )
                self._idle_frames = 0
                self._running = True
                self._stream.start()
            except Exception as exc:
                error = exc
                self._close_stream()
                self._drop_voices()
                self._retry_at = time.monotonic() + RETRY_SECONDS
        if error is not None:
            self._on_error(error)

    def _close_stream(self) -> None:
        """Close the stream. The caller must hold _stream_lock."""
        stream, self._stream = self._stream, None
        self._running = False
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass  # the device has gone, so there is nothing left to release

    def _drop_voices(self) -> None:
        with self._lock:
            self._voices.clear()

    def _callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        """Fill one block of audio. Runs on the audio thread."""
        outdata.fill(0)
        with self._lock:
            if self._state.muted:
                self._voices.clear()
            else:
                self._mix(outdata, frames)
            if self._voices or self._background_on:
                self._idle_frames = 0
                return
            self._idle_frames += frames
            if self._idle_frames < IDLE_SECONDS * self._samplerate:
                return
            self._running = False
        raise sd.CallbackStop

    def _mix(self, outdata: np.ndarray, frames: int) -> None:
        """Add the background and every voice to outdata. The caller must hold _lock."""
        if self._background_on and len(self._background):
            volume = self._state.background_volume
            if volume > 0:
                index = (self._background_position + np.arange(frames)) % len(self._background)
                outdata += self._background[index] * volume
                self._background_position = (self._background_position + frames) % len(
                    self._background
                )
        for voice in self._voices:
            chunk = voice.data[voice.position : voice.position + frames]
            outdata[: len(chunk)] += chunk * voice.volume
            voice.position += frames
        self._voices = [voice for voice in self._voices if voice.position < len(voice.data)]
        np.clip(outdata, -1.0, 1.0, out=outdata)
