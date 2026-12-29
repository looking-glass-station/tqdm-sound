# tests/test_tqdm_sound.py

import json
import os
import subprocess
import sys
import time
import warnings

import pytest
from tqdm_sound import tqdm_sound as module
from tqdm_sound.tqdm_sound import TqdmSound, SoundProgressBar

class DummyManager:
    def __init__(self):
        # record of all calls for assertions
        self.calls = []
        # read by SoundProgressBar._play_end_sequence()
        self._muted = False
        # placeholders for volume values
        self.volume = 1.0
        self.background_volume = 1.0

    def _apply_bar_volume(self, volume, background_volume):
        self.volume = volume
        self.background_volume = background_volume

    def play_sound(self, name):
        self.calls.append(("sound", name))

    def play_random_click(self):
        self.calls.append(("random_click", None))

    def _stop_background(self):
        self.calls.append(("stop_background", None))


def test_set_volume_mute_and_unmute():
    ts = TqdmSound(theme="ryoji_ikeda")
    ts.set_volume(volume=0.7, mute=True, background_volume=0.4)
    assert ts.volume == 0.0
    assert ts.background_volume == 0.0

    ts.set_volume(volume=0.3, mute=False, background_volume=0.2)
    assert ts.volume == 0.3
    assert ts.background_volume == 0.2


def test_invalid_volume_parameters():
    with pytest.raises(ValueError):
        TqdmSound(volume=-1)
    with pytest.raises(ValueError):
        TqdmSound(background_volume=101)


def test_missing_theme_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        TqdmSound(theme="this_theme_does_not_exist")


def test_compute_muted_state_dynamic_overrides_activity(tmp_path):
    cfg = tmp_path / "settings.json"
    cfg.write_text(json.dumps({"is_muted": True}))
    ts = TqdmSound(activity_mute_seconds=5, dynamic_settings_file=str(cfg))
    assert ts._compute_muted_state() is True

    cfg.write_text(json.dumps({"is_muted": False}))
    assert ts._compute_muted_state() is False


def test_compute_muted_state_activity_timeout():
    ts = TqdmSound(activity_mute_seconds=1)
    ts.last_activity_time = time.time()
    assert ts._compute_muted_state() is True

    ts.last_activity_time = time.time() - 5
    assert ts._compute_muted_state() is False


def test_iteration_sound_sequence_and_end_behavior():
    dummy = DummyManager()
    data = [0, 1, 2, 3]
    bar = SoundProgressBar(
        iterable=data,
        desc="test",
        total=len(data),
        ten_percent_ticks=False,
        play_end_sound=True,
        all_ticks_semi_major_tone=False,
        sound_manager=dummy,
    )

    result = list(bar)
    assert result == data

    # start sequence
    assert dummy.calls[0] == ("sound", "start")
    assert dummy.calls[1] == ("sound", "background")

    # one click per iteration
    assert sum(1 for c in dummy.calls if c[0] == "random_click") == len(data)

    # midpoint at 50%
    assert sum(1 for c in dummy.calls if c == ("sound", "mid")) == 1

    # end and stop background
    assert dummy.calls[-2] == ("sound", "end")
    assert dummy.calls[-1] == ("stop_background", None)


def test_all_ticks_semi_major_tone_flag():
    dummy = DummyManager()
    data = [0, 1, 2, 3]
    bar = SoundProgressBar(
        iterable=data,
        desc="semi-test",
        total=len(data),
        ten_percent_ticks=False,
        play_end_sound=False,
        all_ticks_semi_major_tone=True,
        sound_manager=dummy,
    )

    _ = list(bar)
    semi_calls = [c for c in dummy.calls if c == ("sound", "semi_major")]
    assert len(semi_calls) == len(data)


class FakeAudio:
    """Stands in for sounddevice, recording playback instead of making sound."""

    def __init__(self):
        self.played = []
        self.streams = []

    def play(self, data, samplerate):
        self.played.append(data)

    def OutputStream(self, **kwargs):
        stream = FakeStream(**kwargs)
        self.streams.append(stream)
        return stream


class FakeStream:
    def __init__(self, samplerate, channels, callback):
        self.channels = channels
        self.callback = callback

    def start(self):
        pass

    stop = close = start

    def peak(self):
        out = module.np.zeros((512, self.channels), dtype="float32")
        self.callback(out, 512, None, None)
        return float(abs(out).max())


class BrokenAudio:
    def play(self, *args, **kwargs):
        raise RuntimeError("no output device")

    OutputStream = play


@pytest.fixture
def audio(monkeypatch):
    fake = FakeAudio()
    monkeypatch.setattr(module, "sd", fake)
    return fake


@pytest.fixture
def make_manager():
    managers = []

    def make(**kwargs):
        managers.append(TqdmSound(**kwargs))
        return managers[-1]

    yield make
    for manager in managers:
        manager.close()


def wait_for(condition, timeout=3):
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.01)


def write_muted(path, muted):
    """Replace the settings file atomically."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"is_muted": muted}))
    os.replace(temp, path)


@pytest.mark.parametrize("broken", [BrokenAudio(), None])
def test_audio_failure_does_not_stop_loop_and_warns_once(monkeypatch, make_manager, broken):
    monkeypatch.setattr(module, "sd", broken)
    manager = make_manager()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert list(manager.progress_bar(range(5), "x")) == [0, 1, 2, 3, 4]
    assert len([w for w in caught if "cannot play audio" in str(w.message)]) == 1
    assert manager._bg_started is False


def test_mute_watcher_survives_invalid_settings(tmp_path, make_manager):
    cfg = tmp_path / "settings.json"
    write_muted(cfg, True)
    manager = make_manager(dynamic_settings_file=str(cfg))
    wait_for(lambda: manager._muted)

    for bad in ("", "{", "[]"):
        cfg.write_text(bad)
        assert manager._compute_muted_state() is True  # keeps the last state
    time.sleep(0.25)  # let the watcher poll the invalid file
    assert manager._mute_thread.is_alive()

    write_muted(cfg, False)
    wait_for(lambda: not manager._muted)


def test_unreadable_settings_warn_once(tmp_path, make_manager):
    cfg = tmp_path / "settings.json"
    write_muted(cfg, False)
    manager = make_manager(dynamic_settings_file=str(cfg))
    manager._stop_mute_watcher()
    cfg.write_text("{")
    with pytest.warns(RuntimeWarning, match="cannot read") as caught:
        for _ in range(30):
            manager._compute_muted_state()
    assert len(caught) == 1


def test_bar_uses_manager_volume_unless_overridden(audio, make_manager):
    manager = make_manager(volume=20, background_volume=10)
    manager.progress_bar([1], "x")
    assert (manager.volume, manager.background_volume) == (0.2, 0.1)

    manager.progress_bar([1], "x", volume=70, background_volume=60)
    assert (manager.volume, manager.background_volume) == (0.7, 0.6)

    # an override does not leak into the next bar
    manager.progress_bar([1], "x")
    assert (manager.volume, manager.background_volume) == (0.2, 0.1)

    manager.set_volume(0.4, background_volume=0.3)
    manager.progress_bar([1], "x")
    assert (manager.volume, manager.background_volume) == (0.4, 0.3)


def test_sound_returns_after_unmuting(tmp_path, audio, make_manager):
    cfg = tmp_path / "settings.json"
    write_muted(cfg, True)
    manager = make_manager(dynamic_settings_file=str(cfg))
    wait_for(lambda: manager._muted)

    bar = iter(manager.progress_bar(range(2), "x"))
    next(bar)
    assert audio.streams[0].peak() == 0
    write_muted(cfg, False)
    wait_for(lambda: not manager._muted)
    assert audio.streams[0].peak() > 0  # without waiting for the next item

    write_muted(cfg, True)
    wait_for(lambda: manager._muted)
    list(bar)
    assert audio.played == []
    write_muted(cfg, False)
    wait_for(lambda: not manager._muted)
    manager.play_final_end_tone()
    assert len(audio.played) == 1


def test_works_without_pynput():
    """pynput raises ImportError on Linux without a display."""
    code = (
        "import sys, warnings\n"
        "sys.modules['pynput'] = None\n"
        "from tqdm_sound import TqdmSound\n"
        "warnings.simplefilter('error')\n"
        "TqdmSound().close()\n"
        "warnings.simplefilter('always')\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    TqdmSound(activity_mute_seconds=5).close()\n"
        "assert 'activity muting is unavailable' in str(caught[0].message)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
