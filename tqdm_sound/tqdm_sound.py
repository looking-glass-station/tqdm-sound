import atexit
import json
import random
import sys
import threading
import time
import warnings
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
from importlib import resources
from tqdm import tqdm

from tqdm_sound._mixer import AudioState, Mixer, prepare


def _call_weakly(method: Callable) -> Callable:
    """Wrap a bound method without keeping its object alive."""
    ref = weakref.WeakMethod(method)

    def call(*args: Any) -> None:
        target = ref()
        if target is not None:
            target(*args)

    return call


def _watch_mute(ref: "weakref.ref[TqdmSound]", stop: threading.Event) -> None:
    """
    Background thread: update the mute state every 100ms.

    Only holds the TqdmSound while checking it, so it can be garbage collected.
    """
    while not stop.is_set():
        manager = ref()
        if manager is None:
            return
        manager._muted = manager._compute_muted_state()
        del manager
        stop.wait(0.1)


def _percent_to_volume(name: str, percent: float) -> float:
    """Convert a volume percentage to 0-1, rejecting values out of range."""
    if not 0 <= percent <= 100:
        raise ValueError(f"{name} must be between 0 and 100")
    return percent / 100


class TqdmSound:
    """
    Manages sound playback for progress bars.

    All sounds are mixed into one audio stream, so they can overlap.

    Call close() when finished, or use it as a context manager. Otherwise it is
    cleaned up once nothing refers to it.

    Attributes:
        theme: Sound theme directory name.
        volume: Normalized foreground volume [0-1].
        background_volume: Normalized background volume [0-1].
        activity_mute_seconds: Seconds after activity to mute.
        dynamic_settings_file: Optional Path to a JSON file controlling mute.
    """

    def __init__(
        self,
        theme: str = "ryoji_ikeda",
        volume: int = 100,
        background_volume: int = 50,
        activity_mute_seconds: Optional[int] = 0,
        dynamic_settings_file: Optional[str] = None,
    ) -> None:
        """
        Initialize the TqdmSound manager.

        Args:
            theme: Name of the theme folder under sounds/.
            volume: Foreground volume percentage (0-100).
            background_volume: Background volume percentage (0-100).
            activity_mute_seconds: Mute duration after user input (sec).
            dynamic_settings_file: Path to JSON file with {"is_muted": true/false}.

        Raises:
            ValueError: If volume parameters out of range.
            FileNotFoundError: If sound files or theme missing.
        """
        self.volume = _percent_to_volume("Volume", volume)
        self._state = AudioState(_percent_to_volume("Background volume", background_volume))
        # Used by bars that do not override the volume themselves.
        self._default_volume = self.volume
        self._default_background_volume = self.background_volume
        self._audio_warning_shown = False
        self._settings_failures = 0
        self.theme = theme
        self.activity_mute_seconds = activity_mute_seconds

        if dynamic_settings_file:
            settings_path = Path(dynamic_settings_file)
            if not settings_path.exists():
                raise FileNotFoundError(f"Dynamic settings file does not exist: {settings_path}")
            self.dynamic_settings_file: Optional[Path] = settings_path
        else:
            self.dynamic_settings_file = None


        self.sounds: Dict[str, Tuple[np.ndarray, int]] = {}
        self.click_sounds: list[Tuple[np.ndarray, int]] = []
        self.bg_data: Optional[np.ndarray] = None
        self.bg_samplerate: Optional[int] = None

        self._load_sounds()
        # Weak, so a manual bar that is dropped without close() can still end.
        self._bars: List["weakref.ref[SoundProgressBar]"] = []
        self._bars_lock = threading.RLock()
        self._loop_requested = False
        self._mixer = Mixer(
            samplerate=self.bg_samplerate,
            background=self.bg_data,
            state=self._state,
            on_error=_call_weakly(self._warn_audio_error),
        )

        self.mouse_listener: Any
        self.keyboard_listener: Any
        self._setup_activity_monitors()

        self._stop_event = threading.Event()
        self._mute_thread: Optional[threading.Thread] = None
        self._start_mute_watcher()

    def __enter__(self) -> "TqdmSound":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __del__(self, _is_finalizing: Callable[[], bool] = sys.is_finalizing) -> None:
        # While Python exits, its other threads are frozen, so waiting for one to
        # stop would hang. They end with the process anyway.
        if not _is_finalizing():
            self.close()

    @property
    def background_volume(self) -> float:
        """Normalized background volume [0-1]."""
        return self._state.background_volume

    @background_volume.setter
    def background_volume(self, value: float) -> None:
        self._state.background_volume = value

    @property
    def last_activity_time(self) -> float:
        """Time of the latest mouse or keyboard activity."""
        return self._state.last_activity_time

    @last_activity_time.setter
    def last_activity_time(self, value: float) -> None:
        self._state.last_activity_time = value

    @property
    def _muted(self) -> bool:
        return self._state.muted

    @_muted.setter
    def _muted(self, value: bool) -> None:
        self._state.muted = value

    def _load_sounds(self) -> None:
        """
        Load click effects, fixed tones, and background into memory as NumPy arrays.

        Raises:
            FileNotFoundError: If expected files/directories are missing.
        """
        base = Path(resources.files("tqdm_sound")).joinpath("sounds", self.theme)
        if not base.exists():
            raise FileNotFoundError(f"Theme directory {base} not found")

        for click_file in base.glob("click_*.wav"):
            data, sr = sf.read(str(click_file), dtype="float32")
            self.click_sounds.append((data, sr))

        file_mapping = {
            "start": "start_tone.wav",
            "semi_major": "semi_major.wav",
            "mid": "mid_tone.wav",
            "end": "end_tone.wav",
            "program_end": "program_end_tone.wav",
            "background": "background_tone.wav",
        }
        for name, filename in file_mapping.items():
            path = base / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing sound file: {path}")

            data, sr = sf.read(str(path), dtype="float32")
            if name == "background":
                self.bg_data = data
                self.bg_samplerate = sr
            else:
                self.sounds[name] = (data, sr)

        # The mixer needs every sound in one format.
        rate = self.bg_samplerate
        self.bg_data = prepare(self.bg_data, rate, rate)
        self.sounds = {
            name: (prepare(data, sr, rate), rate) for name, (data, sr) in self.sounds.items()
        }
        self.click_sounds = [(prepare(data, sr, rate), rate) for data, sr in self.click_sounds]

    def _setup_activity_monitors(self) -> None:
        """
        Launch listeners to reset activity timestamp on mouse/keyboard events.

        Listeners are only needed, and pynput only imported, when activity muting
        is on. pynput cannot be imported on Linux without a display.
        """
        self.mouse_listener = None
        self.keyboard_listener = None
        if not self.activity_mute_seconds:
            return

        try:
            from pynput import keyboard, mouse
        except ImportError as exc:
            warnings.warn(
                f"tqdm_sound: activity muting is unavailable: {exc}", RuntimeWarning, stacklevel=3
            )
            return

        state = self._state

        def update_activity(*args: Any) -> None:
            state.last_activity_time = time.time()

        self.mouse_listener = mouse.Listener(
            on_move=update_activity, on_click=update_activity, on_scroll=update_activity
        )
        self.keyboard_listener = keyboard.Listener(on_press=update_activity)
        self.mouse_listener.start()
        self.keyboard_listener.start()

        # allow immediate sound if starting muted
        self.last_activity_time = time.time() - self.activity_mute_seconds

    def _compute_muted_state(self) -> bool:
        """
        Determine mute state, preferring dynamic_settings_file over activity timeout.

        Returns:
            True if muted, False otherwise.
        """
        # 1) dynamic settings override
        if self.dynamic_settings_file and self.dynamic_settings_file.exists():
            try:
                cfg = json.loads(self.dynamic_settings_file.read_text())
                if not isinstance(cfg, dict):
                    raise ValueError("expected a JSON object")
            except (OSError, ValueError) as exc:
                # The file may be half-written, so keep the current state and try
                # again on the next poll. Warn once if it stays unreadable (~1s).
                self._settings_failures += 1
                if self._settings_failures == 10:
                    warnings.warn(
                        f"tqdm_sound: cannot read {self.dynamic_settings_file}: {exc}",
                        RuntimeWarning,
                    )
                return self._muted
            self._settings_failures = 0
            return bool(cfg.get("is_muted", False))

        # 2) activity-based mute
        if self.activity_mute_seconds and (time.time() - self.last_activity_time) < self.activity_mute_seconds:
            return True

        # 3) default unmuted
        return False

    def _start_mute_watcher(self) -> None:
        """
        Start the thread watching for mute changes.
        """
        self._mute_thread = threading.Thread(
            target=_watch_mute, args=(weakref.ref(self), self._stop_event), daemon=True
        )
        self._mute_thread.start()

    def _stop_mute_watcher(self) -> None:
        """
        Stop and join the mute watcher thread.
        """
        self._stop_event.set()
        # The watcher itself can drop the last reference to this object.
        if self._mute_thread and self._mute_thread is not threading.current_thread():
            self._mute_thread.join(timeout=0.5)

    def set_volume(
        self,
        volume: float,
        mute: bool = False,
        background_volume: Optional[float] = None,
    ) -> None:
        """
        Update normalized volumes, with optional mute.

        Also becomes the default for later progress bars that set no volume.

        Args:
            volume: Foreground volume (0-1).
            mute: If True, silence all.
            background_volume: Background volume override (0-1).
        """
        self.volume = 0.0 if mute else volume
        if background_volume is not None:
            self.background_volume = 0.0 if mute else background_volume
        self._default_volume = self.volume
        self._default_background_volume = self.background_volume

    def _apply_bar_volume(self, volume: float, background_volume: float) -> None:
        """
        Use a progress bar's volumes (0-1) without changing the defaults.
        """
        self.volume = volume
        self.background_volume = background_volume

    def _warn_audio_error(self, exc: Exception) -> None:
        """
        Report the first audio failure only; sound must never stop the caller's loop.
        """
        if not self._audio_warning_shown:
            self._audio_warning_shown = True
            warnings.warn(f"tqdm_sound: cannot play audio: {exc}", RuntimeWarning, stacklevel=2)

    def _play(self, key: str, data: np.ndarray, override_volume: Optional[float] = None) -> None:
        """
        Mix in a sound, respecting mute and volume.
        """
        if self._muted:
            return
        vol = self.volume if override_volume is None else override_volume
        if vol > 0:
            self._mixer.play(key, data, vol)

    def _enter_bar(self, bar: "SoundProgressBar") -> None:
        """
        Register a running bar. The background plays while any bar is running.
        """
        with self._bars_lock:
            self._bars.append(weakref.ref(bar))
            self._mixer.set_background(True)

    def _exit_bar(self, bar: "SoundProgressBar") -> None:
        """
        Unregister a bar, handing the volumes back to the bar around it, if any.
        """
        with self._bars_lock:
            # Compare by identity: tqdm bars compare equal by screen position.
            self._bars = [ref for ref in self._bars if ref() is not None and ref() is not bar]
            outer = self._bars[-1]() if self._bars else None
            if outer is not None:
                outer._update_volume()
            elif not self._loop_requested:
                self._mixer.set_background(False)

    def play_sound(self, sound_name: str) -> None:
        """
        Play a named tone, or loop the background until close().

        Args:
            sound_name: 'start', 'semi_major', 'mid', 'end', 'program_end', or 'background'.
        """
        if sound_name == "background":
            with self._bars_lock:
                self._loop_requested = True
                self._mixer.set_background(True)
            return
        if self._muted:
            return
        pair = self.sounds.get(sound_name)
        if not pair:
            return
        self._play(sound_name, pair[0])

    def play_random_click(self) -> None:
        """
        Play one randomly chosen click effect.
        """
        if self._muted or not self.click_sounds:
            return
        data, _ = random.choice(self.click_sounds)
        self._play("click", data)

    def play_final_end_tone(self, volume: Optional[int] = None) -> None:
        """
        Play the program_end tone optionally at a different volume.

        Args:
            volume: Override foreground volume percent.
        """
        if self._muted:
            return
        pair = self.sounds.get("program_end")
        if not pair:
            return
        vol = volume / 100 if volume is not None else self.volume
        self._play("program_end", pair[0], override_volume=vol)

    def progress_bar(
        self,
        iterable: Optional[Iterable] = None,
        desc: Optional[str] = None,
        volume: Optional[int] = None,
        background_volume: Optional[int] = None,
        end_wait: float = 0.04,
        ten_percent_ticks: bool = False,
        play_end_sound: bool = True,
        all_ticks_semi_major_tone: bool = False,
        **tqdm_kwargs: Any,
    ) -> "SoundProgressBar":
        """
        Wrap an iterable in a sound-enabled tqdm and return the bar.

        Without an iterable, call update() on the bar as work is done, then close()
        it or use it in a "with" block.

        Args:
            iterable: Any iterable to track, or None to update the bar manually.
            desc: Progress description.
            volume: Foreground volume percent override. Defaults to the manager's volume.
            background_volume: Background volume percent override. Defaults to the manager's.
            end_wait: Delay after completion (sec).
            ten_percent_ticks: Enable ticks every 10%.
            play_end_sound: Play a final tone when the loop completes.
            all_ticks_semi_major_tone: Play 'semi_major' on every tick instead of random clicks.
            **tqdm_kwargs: Additional tqdm args.

        Returns:
            SoundProgressBar instance.

        Raises:
            ValueError: If volume parameters out of range.
        """
        vol = (
            _percent_to_volume("Volume", volume) if volume is not None else self._default_volume
        )
        bg = (
            _percent_to_volume("Background volume", background_volume)
            if background_volume is not None
            else self._default_background_volume
        )
        self._apply_bar_volume(vol, bg)
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except (TypeError, AttributeError):
            total = None
        common: Dict[str, Any] = {
            "iterable": iterable,
            "desc": desc,
            "total": total,
            "volume": vol,
            "background_volume": bg,
            "end_wait": end_wait,
            "ten_percent_ticks": ten_percent_ticks,
            "play_end_sound": play_end_sound,
            "all_ticks_semi_major_tone": all_ticks_semi_major_tone,
            "sound_manager": self,
        }
        common.update(tqdm_kwargs)
        return SoundProgressBar(**common)

    @staticmethod
    def _stop_listener(listener: Any) -> None:
        """
        Stop a pynput listener, which ignores stop() until its thread is running.
        """
        deadline = time.monotonic() + 0.5
        while listener.is_alive() and not listener.running and time.monotonic() < deadline:
            time.sleep(0.001)
        listener.stop()

    def close(self) -> None:
        """
        Stop listeners and the background loop, let playing sounds finish, and clean up.
        """
        for name in ("mouse_listener", "keyboard_listener"):
            listener = getattr(self, name, None)
            if listener is not None:
                setattr(self, name, None)
                self._stop_listener(listener)
        if hasattr(self, "_mixer"):
            self._loop_requested = False
            self._mixer.close()
        if hasattr(self, "_mute_thread"):
            self._stop_mute_watcher()


class SoundProgressBar(tqdm):
    """
    tqdm subclass that triggers sounds at progress milestones.

    A disabled bar makes no sound.
    """

    # Class defaults, because tqdm calls close() even if __init__ failed.
    _manual = False  # sounds are driven by update() rather than by iterating
    _failed = False

    def __init__(
        self,
        iterable: Optional[Iterable] = None,
        desc: Optional[str] = None,
        total: Optional[int] = None,
        volume: float = 1.0,
        background_volume: float = 1.0,
        end_wait: float = 0.04,
        ten_percent_ticks: bool = False,
        play_end_sound: bool = True,
        sound_manager: TqdmSound = None,
        all_ticks_semi_major_tone: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the SoundProgressBar.

        Args:
            iterable: Iterable to wrap, or None to update manually.
            desc: Description text.
            total: Total count for tqdm (optional).
            volume: Foreground volume (0-1).
            background_volume: Background volume (0-1).
            end_wait: Delay after finish (sec).
            ten_percent_ticks: Toggle 10% ticks.
            play_end_sound: Play end tone.
            sound_manager: TqdmSound instance for playback.
            all_ticks_semi_major_tone: Play semi_major on every iteration.
            **kwargs: Other tqdm parameters.
        """
        self.sound_manager = sound_manager
        self.volume = volume
        self.background_volume = background_volume
        self.end_wait = end_wait
        self.ten_percent_ticks = ten_percent_ticks
        self.play_end_sound = play_end_sound
        self.all_ticks_semi_major_tone = all_ticks_semi_major_tone
        self.mid_played = False
        self._played_milestones: set[int] = set()
        self._iterating = False
        super().__init__(iterable=iterable, desc=desc, total=total, **kwargs)
        if iterable is None and not self.disable:
            self._start_manual()

    def _update_volume(self) -> None:
        """Re-apply this bar's volumes. Muting is checked separately at playback."""
        self.sound_manager._apply_bar_volume(self.volume, self.background_volume)

    def _play_start_sequence(self) -> None:
        """Play the start tone and background loop."""
        self.sound_manager.play_sound("start")
        self.sound_manager._enter_bar(self)
        self._skip_passed_milestones()

    def _percent(self, completed: float) -> int:
        """Whole percent complete, or 0 if the total is unknown."""
        if not self.total:
            return 0
        # The small addition absorbs rounding when update() is given fractions.
        return min(100, int(completed * 100 / self.total + 1e-9))

    def _skip_passed_milestones(self) -> None:
        """Mark the milestones up to the current position as already played."""
        pct = self._percent(self.n)
        self.mid_played = pct >= 50
        self._played_milestones = set(range(0, pct + 1, 10))

    def _start_manual(self) -> None:
        """Start a bar that is driven by update()."""
        self._manual = True
        self._play_start_sequence()

    def _play_tick(self) -> None:
        """Play the sound for starting an item: semi_major or a random click."""
        self._update_volume()
        if self.all_ticks_semi_major_tone:
            self.sound_manager.play_sound("semi_major")
        else:
            self.sound_manager.play_random_click()

    def _play_milestones(self, completed: float) -> None:
        """Play the midpoint and 10% tones reached by completing this much."""
        if not self.total:
            return
        self._update_volume()
        pct = self._percent(completed)
        if not self.mid_played and pct >= 50:
            self.mid_played = True
            self._played_milestones.add(50)
            # If one step goes straight to 100%, only the end tone fits.
            if pct < 100:
                self.sound_manager.play_sound("mid")
        if self.ten_percent_ticks:
            tick = (pct // 10) * 10
            if tick not in self._played_milestones:
                self.sound_manager.play_sound("semi_major")
                self._played_milestones.add(tick)

    def _play_end_sequence(self) -> None:
        """Play the end tone, if enabled, and wait before the background stops."""
        self._update_volume()
        if self.play_end_sound:
            self.sound_manager.play_sound("end")
        time.sleep(self.end_wait)

    def update(self, n: float = 1) -> Optional[bool]:
        """
        Advance the bar by n, playing a click and any milestones reached.

        Inside a loop over the bar itself, only the display changes.
        """
        if self.disable or self._iterating:
            return super().update(n)
        if not self._manual:
            self._start_manual()
        displayed = super().update(n)
        if n > 0:
            self._play_tick()
            self._play_milestones(self.n)
        return displayed

    def reset(self, total: Optional[float] = None) -> None:
        """Return to zero, so that milestones can play again."""
        super().reset(total)
        self._skip_passed_milestones()

    def close(self) -> None:
        """
        Close the bar. A manual bar also stops its sounds, after an end tone if it
        reached its total. With no total, it counts as complete unless it failed.
        """
        manual, self._manual = self._manual, False
        super().close()
        if not manual:
            return
        try:
            complete = not self.total or self._percent(self.n) >= 100
            if complete and not self._failed:
                self._play_end_sequence()
        finally:
            self.sound_manager._exit_bar(self)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self._failed = exc_type is not None
        super().__exit__(exc_type, exc_value, traceback)

    def __del__(self) -> None:
        # A bar dropped without close() was probably abandoned part-way.
        self._failed = True
        super().__del__()

    def __iter__(self) -> Iterator:
        """
        Iterate with sound callbacks:
          - start tone
          - background drone
          - click or semi_major as each item starts
          - mid-tone once 50% is complete
          - optional ticks as each 10% is completed
          - end tone, unless the loop stops early
          - stop drone
        """
        if self.disable:
            yield from super().__iter__()
            return

        already_started, self._manual = self._manual, False
        self._iterating = True
        before = self.n
        if not already_started:
            self._play_start_sequence()
        try:
            for i, item in enumerate(super().__iter__(), start=1):
                self._play_tick()
                yield item
                self._play_milestones(before + i)
            self._play_end_sequence()
        finally:
            self._iterating = False
            # Also reached when the loop breaks or raises.
            self.sound_manager._exit_bar(self)


@atexit.register
def _close_open_bars() -> None:
    """
    Close bars that are still open when the program ends.

    tqdm would otherwise close them while Python is shutting down, which can crash
    some Python versions.
    """
    for bar in list(tqdm._instances):
        if isinstance(bar, SoundProgressBar):
            bar._failed = True  # no end tone
            bar.close()
