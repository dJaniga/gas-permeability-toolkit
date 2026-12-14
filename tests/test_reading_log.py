"""``ReadingLog``: the run's readings, bounded in memory once the CSV backs them.

The point of the log is that a long run stops growing without changing what it
reports. So the tests that matter run the *same* synthetic run twice -- once
holding every reading, once with a tail of a few dozen -- and require the same
summary, with the reported window lying wholly in the part that was spilled.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from gasperm.acquisition import (
    AcquisitionLoop,
    PulseDecayLoop,
    PulseProcessor,
    SampleProcessor,
)
from gasperm.gas_properties import FixedPropertyProvider
from gasperm.reading_log import ReadingLog, SlimWindow
from gasperm.storage import RunWriter, iter_readings, reading_from_row, _reading_row

from conftest import decay_voltages

VOLTAGES = {"ai0": 2.5, "ai1": 0.5, "ai2": 4.0}


class _Clock:
    """Advances a fixed step per call, like the clock in ``test_acquisition``."""

    def __init__(self, step: float = 0.05) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


class _IndexClock:
    """Tied to the sample index, as ``test_pulse_integration`` needs."""

    def __init__(self, source, step_s: float) -> None:
        self._source = source
        self._step = step_s

    def __call__(self) -> float:
        return self._source.read_count * self._step


def _provider() -> FixedPropertyProvider:
    return FixedPropertyProvider("Nitrogen", 0.0178, reason="test fixture")


def _steady_run(config, analog, temperature, tmp_path, *, limit, samples=400):
    config.run.output_dir = str(tmp_path)
    config.run.max_samples = samples
    writer = RunWriter(config)
    writer.open()
    loop = AcquisitionLoop(
        config,
        SampleProcessor(config, _provider()),
        analog([VOLTAGES] * samples),
        temperature(),
        on_reading=writer.write,
        clock=_Clock(),
        sleep=lambda _s: None,
    )
    if limit is not None:
        loop.readings.attach(writer.readings_path, writer.flush, limit)
    loop.run(install_signal_handler=False)
    writer.close()
    return loop, writer


def _pulse_run(config, analog, temperature, tmp_path, *, limit):
    config.run.output_dir = str(tmp_path)
    step_s = 0.1
    frames = decay_voltages(config, decay_rate_per_s=0.05, step_s=step_s, duration_s=120.0)
    source = analog(frames)
    config.run.max_samples = len(frames)
    writer = RunWriter(config)
    writer.open()
    loop = PulseDecayLoop(
        config,
        PulseProcessor(config, _provider()),
        source,
        temperature(),
        on_reading=writer.write,
        clock=_IndexClock(source, step_s),
        sleep=lambda _s: None,
    )
    if limit is not None:
        loop.readings.attach(writer.readings_path, writer.flush, limit)
    loop.run(install_signal_handler=False)
    writer.close()
    return loop, writer


class TestCsvRoundTrip:
    def test_a_row_rebuilds_the_reading_it_came_from(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, writer = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path, limit=None, samples=60,
        )
        original = list(loop.readings)
        rebuilt = list(iter_readings(writer.readings_path))
        assert len(rebuilt) == len(original)
        for before, after in zip(original, rebuilt):
            assert after.index == before.index
            assert after.timestamp == before.timestamp
            assert after.elapsed_s == pytest.approx(before.elapsed_s, abs=5e-5)
            assert after.permeability_darcy == pytest.approx(
                before.permeability_darcy, rel=1e-7
            )
            assert after.flow_cm3_s == pytest.approx(before.flow_cm3_s, rel=1e-7)
            assert after.steady_state is before.steady_state
            assert after.steady_state_passes == before.steady_state_passes
            assert after.temperature_ok is before.temperature_ok
            assert after.note == before.note

    def test_blank_cells_come_back_as_none_not_zero(
        self, pulse_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, writer = _pulse_run(
            pulse_config, fake_analog_source, fake_temperature_source, tmp_path, limit=None
        )
        reading = next(iter_readings(writer.readings_path))
        # A pulse-decay run reads no flowmeter.
        assert reading.flow_voltage is None
        assert reading.flow_cm3_s is None
        assert reading.flow_reference_cm3_s is None

    def test_a_row_without_a_required_value_is_refused(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path, limit=None, samples=5,
        )
        row = {k: str(v) for k, v in _reading_row(loop.readings[0]).items()}
        row["elapsed_s"] = ""
        with pytest.raises(ValueError, match="elapsed_s"):
            reading_from_row(row)


class TestUnattachedLog:
    def test_behaves_like_the_list_it_replaces(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path, limit=None, samples=150,
        )
        log = loop.readings
        assert isinstance(log, ReadingLog)
        assert len(log) == 150
        assert log.spilled == 0 and log.in_memory == 150
        assert log[0].index == 0 and log[-1].index == 149
        assert [r.index for r in log[10:13]] == [10, 11, 12]
        assert [r.index for r in log[::50]] == [0, 50, 100]
        with pytest.raises(IndexError):
            log[150]

    def test_never_drops_anything_without_a_csv_to_read_back_from(self):
        assert ReadingLog()._limit is None


class TestBoundedTail:
    def test_the_tail_stays_bounded_while_the_log_stays_whole(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path, limit=100, samples=500,
        )
        log = loop.readings
        assert len(log) == 500
        assert log.in_memory <= 100
        assert log.spilled == 500 - log.in_memory
        assert log[0].index == 0
        assert log[-1].index == 499
        assert [r.index for r in log] == list(range(500))
        # A spilled reading comes back from the file at the CSV's precision.
        assert log[3].index == 3
        assert log[3].elapsed_s == pytest.approx(log.elapsed[3], abs=5e-5)

    def test_the_whole_run_stays_reachable_through_the_resident_columns(
        self, pulse_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, _ = _pulse_run(
            pulse_config, fake_analog_source, fake_temperature_source, tmp_path, limit=100
        )
        log = loop.readings
        assert log.spilled > 0
        assert len(log.elapsed) == len(log.deltas) == len(log)
        assert max(log.deltas) > 0.0

    def test_between_picks_the_same_samples_whether_or_not_they_spilled(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        spilled, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path / "a", limit=100, samples=500,
        )
        whole, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path / "b", limit=None, samples=500,
        )
        lo, hi = 2.0, 9.0
        assert spilled.readings.spilled > 0
        a = spilled.readings.between(lo, hi)
        b = whole.readings.between(lo, hi)
        assert [r.index for r in a] == [r.index for r in b]
        assert 0 < len(a) < 500
        slim = spilled.readings.between(lo, hi, slim=True, usable_only=True)
        assert isinstance(slim, SlimWindow)
        assert len(slim) == len([r for r in b if r.permeability_darcy is not None])
        assert slim[0].permeability_darcy == pytest.approx(
            next(r for r in b if r.permeability_darcy is not None).permeability_darcy,
            rel=1e-7,
        )

    def test_usable_span_matches_a_scan_of_the_readings(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path, limit=100, samples=500,
        )
        log = loop.readings
        first, last, count = log.usable_span(1.0, 12.0)
        usable = [
            i
            for i, r in enumerate(log)
            if 1.0 <= log.elapsed[i] <= 12.0 and r.permeability_darcy is not None
        ]
        assert (first, last, count) == (usable[0], usable[-1], len(usable))

    def test_flushes_before_it_forgets(self):
        events: list[str] = []
        log = ReadingLog()
        log.attach("unused.csv", lambda: events.append("flush"), 100)

        class _Stub:
            def __init__(self, i):
                self.elapsed_s = float(i)
                self.delta_pressure_atm = 1.0
                self.permeability_darcy = 1.0

        for i in range(101):
            log.append(_Stub(i))  # type: ignore[arg-type]
        assert events == ["flush"]
        assert log.in_memory == 50 and log.spilled == 51

    def test_a_csv_that_lost_a_row_is_refused_not_misread(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        loop, writer = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path, limit=100, samples=300,
        )
        lines = writer.readings_path.read_text(encoding="utf-8").splitlines(keepends=True)
        del lines[5]  # one data row gone
        writer.readings_path.write_text("".join(lines), encoding="utf-8")
        with pytest.raises(RuntimeError, match="lost"):
            list(loop.readings)


class TestSummariesAreUnchangedBySpilling:
    def test_a_steady_run_reports_the_same_result(
        self, quick_steady_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        whole, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path / "whole", limit=None, samples=500,
        )
        spilled, _ = _steady_run(
            quick_steady_config, fake_analog_source, fake_temperature_source,
            tmp_path / "spilled", limit=100, samples=500,
        )
        reference = whole.summarize()
        result = spilled.summarize()

        window = result.steady_state_window
        assert reference.steady_state_reached and window is not None
        # The window must reach into what was spilled, or it proves nothing: it
        # starts on disk and ends in the tail, so both halves are exercised.
        assert window.start_index < spilled.readings.spilled <= window.end_index

        assert result.steady_state_window == reference.steady_state_window
        assert result.sample_count == reference.sample_count
        assert result.averaged_samples == reference.averaged_samples
        assert result.permeability_darcy == pytest.approx(reference.permeability_darcy, rel=1e-6)
        assert result.mean_pressure_atm == pytest.approx(reference.mean_pressure_atm, rel=1e-7)
        assert result.mean_temperature_c == pytest.approx(reference.mean_temperature_c, abs=1e-4)
        assert result.uncertainty.relative_expanded_uncertainty == pytest.approx(
            reference.uncertainty.relative_expanded_uncertainty, rel=1e-5
        )
        assert result.warnings == reference.warnings

    def test_a_pulse_decay_run_reports_the_same_result(
        self, pulse_config, fake_analog_source, fake_temperature_source, tmp_path
    ):
        whole, _ = _pulse_run(
            pulse_config, fake_analog_source, fake_temperature_source,
            tmp_path / "whole", limit=None,
        )
        spilled, _ = _pulse_run(
            pulse_config, fake_analog_source, fake_temperature_source,
            tmp_path / "spilled", limit=100,
        )
        assert spilled.readings.spilled > 0
        reference = whole.summarize()
        result = spilled.summarize()

        assert result.sample_count == reference.sample_count
        assert result.averaged_samples == reference.averaged_samples
        assert result.permeability_darcy == pytest.approx(reference.permeability_darcy, rel=1e-6)
        assert result.pulse_decay.decay_rate_per_s == pytest.approx(
            reference.pulse_decay.decay_rate_per_s, rel=1e-9
        )
        assert result.pulse_decay.pulse_amplitude_atm == pytest.approx(
            reference.pulse_decay.pulse_amplitude_atm, rel=1e-12
        )
        assert result.pulse_decay.pulse_at_elapsed_s == reference.pulse_decay.pulse_at_elapsed_s
        assert result.pulse_decay.initial_upstream_pressure_atm == pytest.approx(
            reference.pulse_decay.initial_upstream_pressure_atm, rel=1e-7
        )
        assert result.mean_pressure_atm == pytest.approx(reference.mean_pressure_atm, rel=1e-7)
        assert result.warnings == reference.warnings


class TestConfig:
    def test_the_default_bounds_memory(self, base_config):
        assert base_config.run.max_readings_in_memory == 20_000

    def test_none_means_keep_everything(self, base_config):
        base_config.run.max_readings_in_memory = None
        assert base_config.run.max_readings_in_memory is None

    def test_a_tiny_limit_is_refused(self, base_config):
        data = base_config.run.model_dump()
        data["max_readings_in_memory"] = 10
        with pytest.raises(ValidationError):
            type(base_config.run).model_validate(data)
