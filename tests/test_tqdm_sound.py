# tests/test_tqdm_sound.py

import gc
import json
import os
import subprocess
import sys
import threading
import time
import types
import warnings
import weakref

import numpy as np
import pytest
import soundfile as sf

from tqdm_sound import _mixer
from tqdm_sound.tqdm_sound import TqdmSound, SoundProgressBar

class DummyManager:
    def __init__(self):
        # record of all calls for assertions
        self.calls = []
        # mirrors TqdmSound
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

    def _enter_bar(self, bar):
        self.calls.append(("enter_bar", bar))

    def _exit_bar(self, bar):
        self.calls.append(("exit_bar", bar))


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
    assert dummy.calls[1] == ("enter_bar", bar)

    # one click per iteration
    assert sum(1 for c in dummy.calls if c[0] == "random_click") == len(data)

    # midpoint at 50%
    assert sum(1 for c in dummy.calls if c == ("sound", "mid")) == 1

    # end and stop background
    assert dummy.calls[-2] == ("sound", "end")
    assert dummy.calls[-1] == ("exit_bar", bar)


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
    """Stands in for sounddevice. Tests pull audio out with render()."""

    class CallbackStop(Exception):
        pass

    def __init__(self):
        self.streams = []

    def OutputStream(self, **kwargs):
        self.streams.append(FakeStream(self, **kwargs))
        return self.streams[-1]

    def render(self, blocks=1):
        """Return the next blocks from the newest stream."""
        return np.concatenate([self.streams[-1].next_block() for _ in range(blocks)])

    def peak(self):
        return float(abs(self.render()).max())


class FakeStream:
    def __init__(self, audio, samplerate, blocksize, channels, dtype, callback):
        self.audio = audio
        self.shape = (blocksize, channels)
        self.callback = callback
        self.active = False
        self.closed = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True

    def next_block(self):
        out = np.full(self.shape, 9.0, dtype="float32")  # real buffers hold old data
        try:
            self.callback(out, len(out), None, None)
        except self.audio.CallbackStop:
            self.active = False
        return out


class BrokenAudio:
    def __init__(self):
        self.attempts = 0

    def OutputStream(self, **kwargs):
        self.attempts += 1
        raise RuntimeError("no output device")


@pytest.fixture
def audio(monkeypatch):
    fake = FakeAudio()
    monkeypatch.setattr(_mixer, "sd", fake)
    return fake


@pytest.fixture
def make_manager(audio):
    managers = []

    def make(**kwargs):
        managers.append(TqdmSound(**kwargs))
        return managers[-1]

    yield make
    for stream in audio.streams:
        stream.active = False  # nothing pulls audio now, so close() must not wait for it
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
    monkeypatch.setattr(_mixer, "sd", broken)
    manager = make_manager()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert list(manager.progress_bar(range(5), "x")) == [0, 1, 2, 3, 4]
    assert len([w for w in caught if "cannot play audio" in str(w.message)]) == 1
    if broken:
        assert broken.attempts == 1  # does not retry on every item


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
    assert audio.peak() == 0
    write_muted(cfg, False)
    wait_for(lambda: not manager._muted)
    assert audio.peak() > 0  # without waiting for the next item

    write_muted(cfg, True)
    wait_for(lambda: manager._muted)
    list(bar)
    assert audio.peak() == 0
    write_muted(cfg, False)
    wait_for(lambda: not manager._muted)
    manager.play_final_end_tone()
    audio.render(4)  # the tone fades in
    assert audio.peak() > 0


def test_sounds_overlap_instead_of_cutting_each_other_off(audio, make_manager):
    manager = make_manager()
    start, mid = manager.sounds["start"][0], manager.sounds["mid"][0]
    manager.play_sound("start")
    first = audio.render()
    manager.play_sound("mid")
    rest = audio.render(60)

    assert np.allclose(first, start[:512])
    expected = np.zeros_like(rest)
    expected[: len(start) - 512] += start[512:]
    expected[: len(mid)] += mid
    assert np.allclose(rest, expected, atol=1e-6)
    assert len(audio.streams) == 1


def test_mix_never_exceeds_full_scale(audio, make_manager):
    manager = make_manager()
    manager.volume = 5
    for name in ("start", "end", "mid"):
        manager.play_sound(name)
    assert abs(audio.render(10)).max() == 1.0


def test_fast_loop_does_not_stack_clicks(audio, make_manager):
    manager = make_manager()
    for _ in range(1000):
        manager.play_random_click()
    loudest = max(abs(data).max() for data, _ in manager.click_sounds)
    assert 0 < audio.peak() <= loudest


def test_nested_bar_keeps_outer_background_and_volume(audio, make_manager):
    manager = make_manager()
    outer = iter(manager.progress_bar(range(2), "outer", volume=60, background_volume=50))
    next(outer)
    list(manager.progress_bar(range(2), "inner", volume=10, background_volume=5))
    assert (manager.volume, manager.background_volume) == (0.6, 0.5)

    audio.render(60)  # let every tone finish
    background = abs(manager.bg_data).max() * 0.5
    assert abs(audio.render(40)).max() == pytest.approx(background, rel=1e-3)

    list(outer)
    audio.render(60)
    assert audio.peak() == 0


def test_stream_stops_when_idle_and_reopens(audio, make_manager):
    manager = make_manager()
    manager.play_sound("start")
    audio.render(200)
    assert audio.streams[0].active is False

    manager.play_sound("start")
    assert len(audio.streams) == 2
    assert audio.streams[0].closed
    assert audio.peak() > 0


def test_lost_device_is_reopened(audio, make_manager):
    manager = make_manager()
    bar = iter(manager.progress_bar(range(3), "x"))
    next(bar)
    audio.streams[0].active = False
    next(bar)
    assert len(audio.streams) == 2
    assert audio.peak() > 0


def test_close_lets_the_final_tone_finish(audio, make_manager):
    manager = make_manager()
    manager.play_final_end_tone()
    stream = audio.streams[0]
    blocks = []

    def device():
        while not stream.closed and stream.active:
            blocks.append(stream.next_block())
            time.sleep(0.001)

    thread = threading.Thread(target=device)
    thread.start()
    manager.close()
    thread.join(timeout=5)
    tone = manager.sounds["program_end"][0]
    assert np.allclose(np.concatenate(blocks)[: len(tone)], tone)
    assert stream.closed


@pytest.mark.parametrize("shape", [(100,), (100, 1), (100, 2), (100, 6)])
def test_prepare_converts_any_format_to_stereo(shape):
    data = np.ones(shape, dtype="float32")
    out = _mixer.prepare(data, 22050, 44100)
    assert out.shape == (200, 2)
    assert out.dtype == np.float32
    assert np.allclose(out, 1)


def test_custom_theme_with_mixed_formats(tmp_path, audio, make_manager):
    names = ("start", "mid", "end", "program_end", "background")
    for name in names:
        sf.write(tmp_path / f"{name}_tone.wav", np.full(300, 0.1), 22050)  # mono
    sf.write(tmp_path / "semi_major.wav", np.full((300, 2), 0.1), 48000)
    manager = make_manager(theme=str(tmp_path))
    assert list(manager.progress_bar(range(4), "x", ten_percent_ticks=True)) == [0, 1, 2, 3]
    assert audio.peak() > 0


def sounds(calls):
    """Names of the sounds played, with clicks as "click"."""
    return [name or "click" for kind, name in calls if kind in ("sound", "random_click")]


def dummy_bar(items, **kwargs):
    dummy = DummyManager()
    bar = SoundProgressBar(
        iterable=items, desc="x", total=len(items), sound_manager=dummy, end_wait=0, **kwargs
    )
    return dummy, bar


def test_no_end_tone_after_break():
    dummy, bar = dummy_bar(range(4))
    for _ in bar:
        break
    gc.collect()
    assert "end" not in sounds(dummy.calls)
    assert dummy.calls[-1] == ("exit_bar", bar)


def test_no_end_tone_after_exception():
    dummy, bar = dummy_bar(range(4))
    with pytest.raises(RuntimeError):
        for _ in bar:
            raise RuntimeError
    gc.collect()
    assert "end" not in sounds(dummy.calls)
    assert dummy.calls[-1] == ("exit_bar", bar)


def test_milestones_play_when_reached():
    dummy, bar = dummy_bar(range(10), ten_percent_ticks=True)
    heard = []
    for done in bar:
        heard.append((done, sounds(dummy.calls)))
        dummy.calls.clear()
    # heard[n] is what played before the body of item n, when n items were complete
    assert heard[0] == (0, ["start", "click"])
    assert heard[4] == (4, ["semi_major", "click"])
    assert heard[5] == (5, ["mid", "click"])
    assert sounds(dummy.calls) == ["semi_major", "end"]


def test_manual_updates_play_sounds():
    dummy = DummyManager()
    with SoundProgressBar(
        total=100, sound_manager=dummy, end_wait=0, ten_percent_ticks=True
    ) as bar:
        assert sounds(dummy.calls) == ["start"]
        dummy.calls.clear()
        bar.update(5)
        assert sounds(dummy.calls) == ["click"]
        bar.update(45)
        assert sounds(dummy.calls) == ["click", "click", "mid"]
        bar.update(0)
        assert len(dummy.calls) == 3
        bar.update(50)
        dummy.calls.clear()
    assert sounds(dummy.calls) == ["end"]
    assert dummy.calls[-1] == ("exit_bar", bar)
    bar.close()
    assert sounds(dummy.calls) == ["end"]


def test_manual_bar_handles_fractions():
    dummy = DummyManager()
    bar = SoundProgressBar(total=1, sound_manager=dummy, end_wait=0)
    for _ in range(10):
        bar.update(0.1)  # adds up to slightly less than 1
    bar.close()
    assert sounds(dummy.calls)[-1] == "end"


@pytest.mark.parametrize("total", [10, None])
def test_unfinished_manual_bar_has_no_end_tone(total):
    dummy = DummyManager()
    with pytest.raises(RuntimeError):
        with SoundProgressBar(total=total, sound_manager=dummy) as bar:
            bar.update(3)
            raise RuntimeError
    assert "end" not in sounds(dummy.calls)
    assert dummy.calls[-1] == ("exit_bar", bar)


def test_manual_bar_without_total_ends_on_close():
    dummy = DummyManager()
    bar = SoundProgressBar(sound_manager=dummy, end_wait=0)
    bar.update()
    bar.close()
    assert sounds(dummy.calls) == ["start", "click", "end"]


def test_dropped_manual_bar_stops_background(audio, make_manager):
    manager = make_manager()
    bar = manager.progress_bar(total=10)
    bar.update()
    del bar
    gc.collect()
    assert manager._mixer._background_on is False


def test_reset_lets_milestones_play_again():
    dummy = DummyManager()
    bar = SoundProgressBar(total=4, sound_manager=dummy, end_wait=0)
    bar.update(2)
    bar.reset()
    dummy.calls.clear()
    bar.update(2)
    assert sounds(dummy.calls) == ["click", "mid"]
    bar.close()


def test_resumed_bar_skips_passed_milestones():
    dummy = DummyManager()
    bar = SoundProgressBar(
        range(4), total=10, initial=6, sound_manager=dummy, end_wait=0, ten_percent_ticks=True
    )
    list(bar)
    assert sounds(dummy.calls) == ["start"] + ["click", "semi_major"] * 4 + ["end"]


def test_display_updates_while_iterating_add_no_sounds():
    # with mininterval=0, tqdm calls update() itself on every item
    dummy, bar = dummy_bar(range(4), mininterval=0, miniters=1)
    list(bar)
    assert sounds(dummy.calls).count("click") == 4


def test_disabled_bar_is_silent():
    dummy, bar = dummy_bar(range(4), disable=True)
    assert list(bar) == [0, 1, 2, 3]
    with SoundProgressBar(total=4, sound_manager=dummy, disable=True) as manual:
        manual.update(4)
    assert dummy.calls == []


@pytest.mark.parametrize("name", ["volume", "background_volume"])
@pytest.mark.parametrize("value", [-1, 101])
def test_progress_bar_rejects_volume_out_of_range(make_manager, name, value):
    with pytest.raises(ValueError):
        make_manager().progress_bar([1], "x", **{name: value})


def test_single_item_has_no_mid_tone():
    dummy, bar = dummy_bar([1])
    list(bar)
    assert sounds(dummy.calls) == ["start", "click", "end"]


def test_unused_manager_is_cleaned_up(audio):
    manager = TqdmSound()
    list(manager.progress_bar(range(2), "x"))
    for stream in audio.streams:
        stream.active = False
    thread, ref = manager._mute_thread, weakref.ref(manager)
    del manager
    wait_for(lambda: gc.collect() is not None and ref() is None)
    wait_for(lambda: not thread.is_alive())
    assert audio.streams[-1].closed


def test_context_manager_closes(audio):
    with TqdmSound() as manager:
        assert manager._mute_thread.is_alive()
    assert not manager._mute_thread.is_alive()


def test_close_stops_listeners_that_are_still_starting(monkeypatch, audio):
    class SlowListener(threading.Thread):
        """Like a pynput listener: stop() does nothing until run() has begun."""

        def __init__(self, **callbacks):
            super().__init__(daemon=True)
            self.running = False
            self.stopped = threading.Event()

        def run(self):
            time.sleep(0.05)
            self.running = True
            self.stopped.wait()

        def stop(self):
            if self.running:
                self.stopped.set()

    backend = types.SimpleNamespace(Listener=SlowListener)
    monkeypatch.setitem(
        sys.modules, "pynput", types.SimpleNamespace(mouse=backend, keyboard=backend)
    )
    manager = TqdmSound(activity_mute_seconds=5)
    listeners = [manager.mouse_listener, manager.keyboard_listener]
    manager.close()
    for listener in listeners:
        listener.join(timeout=2)
        assert not listener.is_alive()
    manager.close()  # closing twice is harmless


def test_does_not_close_while_python_exits():
    """Waiting for a thread at that point would hang the program."""
    code = (
        "from tqdm_sound import TqdmSound\n"
        "manager = TqdmSound()\n"
        "TqdmSound.close = lambda self: print('closed', flush=True)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=30
    )
    assert result.stdout == ""


def test_bar_left_open_is_closed_before_python_shuts_down():
    code = (
        "import sys\n"
        "from tqdm_sound.tqdm_sound import SoundProgressBar, TqdmSound\n"
        "close = SoundProgressBar.close\n"
        "def record(self):\n"
        "    if not self.disable:\n"
        "        print('finalizing' if sys.is_finalizing() else 'in time', flush=True)\n"
        "    close(self)\n"
        "SoundProgressBar.close = record\n"
        "bar = TqdmSound().progress_bar(total=5)\n"
        "bar.update()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, stdout=subprocess.PIPE, text=True, timeout=30
    )
    assert result.stdout == "in time\n"


def test_failed_constructor_is_quiet(monkeypatch):
    errors = []
    monkeypatch.setattr(sys, "unraisablehook", errors.append)
    for kwargs in ({"volume": -1}, {"theme": "missing"}):
        with pytest.raises((ValueError, FileNotFoundError)):
            TqdmSound(**kwargs)
    gc.collect()
    assert errors == []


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
