import json
import random
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
from importlib import resources
from tqdm import tqdm

from tqdm_sound._mixer import Mixer, prepare


class TqdmSound:
    """
    Manages sound playback for progress bars.

    All sounds are mixed into one audio stream, so they can overlap.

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
        if not 0 <= volume <= 100:
            raise ValueError("Volume must be between 0 and 100")
        if not 0 <= background_volume <= 100:
            raise ValueError("Background volume must be between 0 and 100")

        self.volume = volume / 100
        self.background_volume = background_volume / 100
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
        self._bars: List["SoundProgressBar"] = []
        self._bars_lock = threading.RLock()
        self._loop_requested = False
        self._mixer = Mixer(
            samplerate=self.bg_samplerate,
            background=self.bg_data,
            is_muted=lambda: self._muted,
            background_volume=lambda: self.background_volume,
            on_error=self._warn_audio_error,
        )

        self.last_activity_time: float = time.time()
        self.mouse_listener: Any
        self.keyboard_listener: Any
        self._setup_activity_monitors()

        self._muted: bool = False
        self._stop_flag: bool = False
        self._mute_thread: Optional[threading.Thread] = None
        self._start_mute_watcher()

    def __del__(self) -> None:
        self.close()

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

        self.mouse_listener = mouse.Listener(
            on_move=self._update_activity,
            on_click=self._update_activity,
            on_scroll=self._update_activity,
        )
        self.keyboard_listener = keyboard.Listener(on_press=self._update_activity)
        self.mouse_listener.start()
        self.keyboard_listener.start()

        # allow immediate sound if starting muted
        self.last_activity_time = time.time() - self.activity_mute_seconds

    def _update_activity(self, *args: Any, **kwargs: Any) -> None:
        """
        Record the time of latest user interaction.
        """
        self.last_activity_time = time.time()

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

    def _check_muted_flag(self) -> None:
        """
        Background thread: update self._muted every 100ms.
        """
        while not self._stop_flag:
            self._muted = self._compute_muted_state()
            time.sleep(0.1)

    def _start_mute_watcher(self) -> None:
        """
        Start the thread watching for mute changes.
        """
        self._mute_thread = threading.Thread(target=self._check_muted_flag, daemon=True)
        self._mute_thread.start()

    def _stop_mute_watcher(self) -> None:
        """
        Stop and join the mute watcher thread.
        """
        self._stop_flag = True
        if self._mute_thread:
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
            self._bars.append(bar)
            self._mixer.set_background(True)

    def _exit_bar(self, bar: "SoundProgressBar") -> None:
        """
        Unregister a bar, handing the volumes back to the bar around it, if any.
        """
        with self._bars_lock:
            # Compare by identity: tqdm bars compare equal by screen position.
            self._bars = [other for other in self._bars if other is not bar]
            if self._bars:
                self._bars[-1]._update_volume()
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
        iterable: Iterable,
        desc: str,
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

        Args:
            iterable: Any iterable to track.
            desc: Progress description.
            volume: Foreground volume percent override. Defaults to the manager's volume.
            background_volume: Background volume percent override. Defaults to the manager's.
            end_wait: Delay after completion (sec).
            ten_percent_ticks: Enable ticks every 10%.
            play_end_sound: Plays a final tone at the end.
            all_ticks_semi_major_tone: Play 'semi_major' on every tick instead of random clicks.
            **tqdm_kwargs: Additional tqdm args.

        Returns:
            SoundProgressBar instance.
        """
        vol = volume / 100 if volume is not None else self._default_volume
        bg = (
            background_volume / 100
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

    def close(self) -> None:
        """
        Stop listeners and the background loop, let playing sounds finish, and clean up.
        """
        if getattr(self, "mouse_listener", None) and self.mouse_listener.running:
            self.mouse_listener.stop()
        if getattr(self, "keyboard_listener", None) and self.keyboard_listener.running:
            self.keyboard_listener.stop()
        if hasattr(self, "_mixer"):
            self._loop_requested = False
            self._mixer.close()
        if hasattr(self, "_mute_thread"):
            self._stop_mute_watcher()


class SoundProgressBar(tqdm):
    """
    tqdm subclass that triggers sounds at progress milestones.
    """

    def __init__(
        self,
        iterable: Iterable,
        desc: str,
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
            iterable: Iterable to wrap.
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
        super().__init__(iterable=iterable, desc=desc, total=total, **kwargs)

    def _update_volume(self) -> None:
        """Re-apply this bar's volumes. Muting is checked separately at playback."""
        self.sound_manager._apply_bar_volume(self.volume, self.background_volume)

    def _play_start_sequence(self) -> None:
        """Play the start tone and background loop."""
        self.sound_manager.play_sound("start")
        self.sound_manager._enter_bar(self)
        self._played_milestones = {0}

    def _play_iteration_milestones(self, index: int) -> None:
        """
        On each iteration, play either semi_major or a random click,
        plus midpoint and 10% milestones.
        """
        self._update_volume()
        if self.all_ticks_semi_major_tone:
            self.sound_manager.play_sound("semi_major")
        else:
            self.sound_manager.play_random_click()
        if not self.total:
            return
        pct = int((index + 1) / self.total * 100)
        if not self.mid_played and pct >= 50:
            self.sound_manager.play_sound("mid")
            self.mid_played = True
            self._played_milestones.add(50)
        if self.ten_percent_ticks:
            tick = (pct // 10) * 10
            if tick not in self._played_milestones and pct >= tick:
                self.sound_manager.play_sound("semi_major")
                self._played_milestones.add(tick)

    def _play_end_sequence(self) -> None:
        """Play the end tone and stop background loop."""
        if self.play_end_sound:
            # bug
            if not self.sound_manager._muted:
                self.sound_manager.play_sound("end")

        time.sleep(self.end_wait)
        self.sound_manager._exit_bar(self)

    def __iter__(self) -> Iterator:
        """
        Iterate with sound callbacks:
          - start tone
          - background drone
          - click per iteration or semi_major
          - mid-tone at 50%
          - optional ticks every 10%
          - end tone and stop drone
        """
        self._play_start_sequence()
        try:
            for i, item in enumerate(super().__iter__()):
                self._play_iteration_milestones(i)
                yield item
        finally:
            self._play_end_sequence()
