"""``gasperm preview``: the signal catalogue, the loop, and what it refuses to do.

Preview is defined as much by what it does *not* do -- no permeability, no run
directory, no sample file, no channel opened that was not asked for -- so a fair
share of these assert absences. The rest check that a previewed number really
did come through the config's own calibration, since a preview that disagreed
with what ``collect`` computes from the same voltage would be worse than none.
"""

from __future__ import annotations

import math
import re

import matplotlib
import pytest

matplotlib.use("Agg")  # noqa: E402 - must precede any pyplot import

from typer.testing import CliRunner  # noqa: E402

from gasperm import units  # noqa: E402
from gasperm.cli import app  # noqa: E402
from gasperm.config import ConfigError, GaspermConfig, load_bench_config  # noqa: E402
from gasperm.hardware.daq import DaqError  # noqa: E402
from gasperm.preview import (  # noqa: E402
    ConsoleThrottle,
    BaselineTracker,
    PreviewError,
    PreviewLoop,
    PreviewRecorder,
    PreviewSample,
    available_signals,
    default_selection,
    format_preview_line,
    preview_channel_specs,
    preview_header,
    resolve_signals,
    rotated_path,
)

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def init_rig_with_pulse_pair(directory, upstream="ai4", downstream="ai5"):
    """A rig with a dedicated low-range pulse pair on its own inputs.

    Written into hardware.yaml directly: the section is absent by default, so
    there is nothing for ``init --set`` to descend into.
    """
    import yaml

    from gasperm.config import HARDWARE_FILENAME, PulseTransducersConfig

    rig = init_rig(directory)
    path = rig / HARDWARE_FILENAME
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    pair = PulseTransducersConfig()
    pair.upstream.channel = upstream
    pair.downstream.channel = downstream
    data["pulse_transducers"] = pair.model_dump(mode="json", by_alias=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return rig


def init_rig(directory, *overrides: str):
    args = ["init", str(directory), "--non-interactive", "--force"]
    for override in overrides:
        args += ["--set", override]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return directory


class TestCatalogue:
    """What a rig offers to preview, built from its config and nothing else."""

    def test_the_shipped_rig_offers_its_pressures_flow_and_probe(self):
        keys = list(available_signals(GaspermConfig()))
        assert "inlet_pressure" in keys
        assert "outlet_pressure" in keys
        assert "temperature" in keys
        assert any(key.startswith("flow.") for key in keys)

    def test_every_flowmeter_is_offered_not_only_the_selected_one(self):
        """Checking the meter a run is *not* using is the normal case here."""
        config = GaspermConfig()
        assert len(config.hardware.flowmeters) > 1
        offered = {
            key for key in available_signals(config) if key.startswith("flow.")
        }
        assert offered == {f"flow.{name}" for name in config.hardware.flowmeters}

    def test_a_dedicated_pulse_pair_is_taken_when_the_rig_has_one(self):
        from gasperm.config import PulseTransducersConfig

        config = GaspermConfig()
        config.hardware.pulse_transducers = PulseTransducersConfig()
        catalogue = available_signals(config)
        assert catalogue["pulse_upstream"].channel == "ai4"
        assert catalogue["pulse_downstream"].channel == "ai5"
        assert "dedicated" in catalogue["pulse_upstream"].detail

    def test_without_one_the_pulse_pair_falls_back_to_the_steady_state_pair(self):
        """The same fallback the measurement takes, so the two cannot disagree."""
        config = GaspermConfig()
        assert config.hardware.pulse_transducers is None
        catalogue = available_signals(config)
        assert catalogue["pulse_upstream"].channel == config.daq.inlet_pressure_channel
        assert catalogue["pulse_downstream"].channel == config.daq.outlet_pressure_channel

    def test_the_fallback_is_stated_rather_than_silent(self):
        """A pulse run on 0-68.95 MPa transducers cannot resolve its own pulse."""
        detail = available_signals(GaspermConfig())["pulse_upstream"].detail
        assert "NO dedicated pulse pair" in detail

    def test_preview_resolves_the_pair_the_way_the_daq_task_does(self):
        """Same channels as `collect --method pulse_decay` would open."""
        from gasperm.config import PulseTransducersConfig
        from gasperm.hardware.daq import _pressure_channels

        for equipped in (False, True):
            config = GaspermConfig()
            config.run.method = "pulse_decay"
            if equipped:
                config.hardware.pulse_transducers = PulseTransducersConfig()
            (_, up, _), (_, down, _) = _pressure_channels(config)
            catalogue = available_signals(config)
            assert catalogue["pulse_upstream"].channel == up
            assert catalogue["pulse_downstream"].channel == down

    def test_the_pulse_pair_ignores_the_configured_method(self):
        """You check the dedicated pair on a rig still set to steady state."""
        from gasperm.config import PulseTransducersConfig

        config = GaspermConfig()
        config.hardware.pulse_transducers = PulseTransducersConfig()
        assert config.run.method == "steady_state"
        assert available_signals(config)["pulse_upstream"].channel == "ai4"

    def test_the_default_selection_takes_one_meter(self):
        """Opening both would put an unwired input into the task and fail."""
        config = GaspermConfig()
        chosen = [key for key in default_selection(config) if key.startswith("flow.")]
        assert chosen == [f"flow.{config.flowmeter_name}"]

    def test_signals_carry_their_channel_and_range(self):
        catalogue = available_signals(GaspermConfig())
        assert catalogue["inlet_pressure"].channel == "ai0"
        assert catalogue["inlet_pressure"].volts_range == (0.0, 5.0)
        # The flowmeter is a 0-10 V input; a shared range would clip it.
        meter = catalogue["flow.low_range"]
        assert meter.volts_range == (0.0, 10.0)


def midscale_pressure(config, channel="inlet"):
    """``(volts, pressure in the channel's own unit)`` halfway up its range."""
    calibration = getattr(config.hardware.pressure_calibration, channel)
    volts = (calibration.volts_min + calibration.volts_max) / 2.0
    return volts, (calibration.value_min + calibration.value_max) / 2.0


class TestConversion:
    """A previewed number must be the config's calibration, not a constant."""

    def test_a_pressure_is_shown_in_the_configured_display_unit(self):
        config = GaspermConfig()
        config.run.display_pressure_unit = "kPa"
        volts, expected_in_own_unit = midscale_pressure(config)
        signal = available_signals(config)["inlet_pressure"]
        assert signal.unit == "kPa"
        assert signal.convert(volts) == pytest.approx(
            units.from_atm(
                units.to_atm(
                    expected_in_own_unit,
                    config.hardware.pressure_calibration.inlet.unit,
                ),
                "kPa",
            )
        )

    def test_a_requested_unit_overrides_the_configured_one(self):
        config = GaspermConfig()
        volts, _ = midscale_pressure(config)
        in_kpa = available_signals(config)["inlet_pressure"].convert(volts)
        in_bar = available_signals(
            config, unit_overrides={"inlet_pressure": "bar"}
        )["inlet_pressure"]
        assert in_bar.unit == "bar"
        assert in_bar.convert(volts) == pytest.approx(
            units.from_atm(units.to_atm(in_kpa, "kPa"), "bar")
        )

    def test_a_gauge_transducer_is_previewed_as_absolute(self):
        """The same number collect would use, so the two can never disagree."""
        config = GaspermConfig()
        volts, _ = midscale_pressure(config)
        as_absolute = available_signals(config)["inlet_pressure"].convert(volts)

        config.hardware.pressure_calibration.inlet.reading_type = "gauge"
        signal = available_signals(config)["inlet_pressure"]
        expected = as_absolute + units.from_atm(
            config.run.atmospheric_pressure_atm, "kPa"
        )
        assert signal.convert(volts) == pytest.approx(expected)
        assert "gauge" in signal.detail

    def test_a_flow_signal_goes_through_the_meter_calibration(self):
        config = GaspermConfig()
        meter = config.hardware.flowmeters["low_range"]
        signal = available_signals(config)["flow.low_range"]
        midpoint = (meter.volts_min + meter.volts_max) / 2.0
        expected_in_meter_unit = (meter.flow_min + meter.flow_max) / 2.0
        expected = units.flow_from_cm3_s(
            units.flow_to_cm3_s(expected_in_meter_unit, meter.unit), signal.unit
        )
        assert signal.convert(midpoint) == pytest.approx(expected)

    def test_temperature_can_be_previewed_in_fahrenheit(self):
        config = GaspermConfig()
        signal = available_signals(config, unit_overrides={"temperature": "F"})[
            "temperature"
        ]
        assert signal.convert(100.0) == pytest.approx(212.0)


class TestResolution:
    """Turning --signal arguments into signals, and failing before the DAQ opens."""

    def test_no_argument_selects_the_rig_default(self):
        config = GaspermConfig()
        assert [s.key for s in resolve_signals(config, None)] == default_selection(config)

    def test_flow_is_an_alias_for_the_selected_meter(self):
        config = GaspermConfig()
        config.run.flowmeter = "high_range"
        assert [s.key for s in resolve_signals(config, ["flow"])] == ["flow.high_range"]

    def test_pulse_selects_both_halves_of_the_differential_and_the_difference(self):
        from gasperm.config import PulseTransducersConfig

        config = GaspermConfig()
        config.hardware.pulse_transducers = PulseTransducersConfig()
        signals = resolve_signals(config, ["pulse"])
        assert [s.key for s in signals] == [
            "pulse_upstream", "pulse_downstream", "pulse_dp"
        ]
        assert [s.channel for s in signals] == ["ai4", "ai5", "ai4"]
        assert preview_channel_specs(signals) and [
            spec.name for spec in preview_channel_specs(signals)
        ] == ["ai4", "ai5"]

    def test_pulse_works_on_a_rig_with_no_dedicated_pair(self):
        signals = resolve_signals(GaspermConfig(), ["pulse"])
        assert [s.channel for s in signals] == ["ai0", "ai1", "ai0"]

    def test_a_unit_on_a_group_applies_to_every_member(self):
        """Two halves of one differential in different units is unreadable."""
        signals = resolve_signals(GaspermConfig(), ["pulse:bar"])
        assert [s.unit for s in signals] == ["bar", "bar", "bar"]

    def test_pressure_is_a_pair_too(self):
        signals = resolve_signals(GaspermConfig(), ["pressure"])
        assert [s.key for s in signals] == ["inlet_pressure", "outlet_pressure"]

    def test_the_same_pair_twice_is_refused(self):
        with pytest.raises(PreviewError, match="repeats"):
            resolve_signals(GaspermConfig(), ["pulse", "pulse"])

    def test_a_fallback_pulse_pair_alongside_the_steady_state_one_reads_one_input(self):
        """They are the same transducer under two names, which is the point of
        the banner note -- but the DAQ task must still name each input once."""
        signals = resolve_signals(GaspermConfig(), ["pulse", "inlet_pressure"])
        assert [s.key for s in signals] == [
            "pulse_upstream", "pulse_downstream", "pulse_dp", "inlet_pressure"
        ]
        assert [spec.name for spec in preview_channel_specs(signals)] == ["ai0", "ai1"]

    def test_the_default_selection_skips_a_pulse_pair_that_is_the_same_hardware(self):
        """Otherwise two channels would be drawn on four panels."""
        config = GaspermConfig()
        assert "pulse_upstream" not in default_selection(config)

        from gasperm.config import PulseTransducersConfig

        config.hardware.pulse_transducers = PulseTransducersConfig()
        assert "pulse_upstream" in default_selection(config)

    def test_a_unit_suffix_is_applied(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure:MPa"])
        assert signals[0].unit == "MPa"

    def test_a_unit_from_the_wrong_family_is_refused(self):
        """'sccm' is a real unit, just not one a transducer can be shown in."""
        with pytest.raises(PreviewError, match="pressure unit"):
            resolve_signals(GaspermConfig(), ["inlet_pressure:sccm"])

    def test_an_unknown_signal_names_the_alternatives(self):
        with pytest.raises(PreviewError) as excinfo:
            resolve_signals(GaspermConfig(), ["p1"])
        message = str(excinfo.value)
        assert "inlet_pressure" in message and "temperature" in message

    def test_a_repeated_signal_is_refused(self):
        with pytest.raises(PreviewError, match="repeats"):
            resolve_signals(GaspermConfig(), ["inlet_pressure", "inlet_pressure"])

    def test_a_bare_channel_becomes_raw_volts(self):
        """The wiring check: look at an input the config says nothing about."""
        signals = resolve_signals(GaspermConfig(), ["ai7"])
        assert signals[0].raw_only is True
        assert signals[0].unit == "V"
        assert signals[0].volts_range == (-10.0, 10.0)
        assert signals[0].convert(3.3) == 3.3

    def test_a_unit_on_an_uncalibrated_channel_is_refused(self):
        with pytest.raises(PreviewError, match="no calibration"):
            resolve_signals(GaspermConfig(), ["ai7:bar"])

    def test_flow_with_no_meter_defined_says_so(self):
        """A rig built only for pulse decay legitimately has no meter at all."""
        from gasperm.config import HardwareConfig, RunConfig

        config = GaspermConfig(
            hardware=HardwareConfig(flowmeters={}, default_flowmeter=None),
            run=RunConfig(method="pulse_decay"),
        )
        with pytest.raises(PreviewError, match="defines none"):
            resolve_signals(config, ["flow"])


class TestChannelSpecs:
    """Only what was asked for is opened."""

    def test_one_signal_opens_one_channel(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        specs = preview_channel_specs(signals)
        assert [spec.name for spec in specs] == ["ai0"]
        assert (specs[0].min_volts, specs[0].max_volts) == (0.0, 5.0)

    def test_each_channel_keeps_its_own_range(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure", "flow"])
        ranges = {s.name: (s.min_volts, s.max_volts) for s in preview_channel_specs(signals)}
        assert ranges == {"ai0": (0.0, 5.0), "ai2": (0.0, 10.0)}

    def test_the_probe_adds_no_channel(self):
        signals = resolve_signals(GaspermConfig(), ["temperature"])
        assert preview_channel_specs(signals) == []

    def test_two_signals_on_one_channel_open_it_once(self):
        """NI-DAQmx rejects a task that names the same input twice."""
        signals = resolve_signals(GaspermConfig(), ["flow.low_range", "ai2"])
        assert [spec.name for spec in preview_channel_specs(signals)] == ["ai2"]


class _Clock:
    """A clock that advances a fixed step per call.

    The loop reads it more than once per sample, so a per-call tick would
    desynchronise elapsed time from the sample index. This one is driven
    explicitly by the test instead.
    """

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class TestLoop:
    def make(self, config, keys, source, **kwargs):
        clock = _Clock()
        signals = resolve_signals(config, keys)
        loop = PreviewLoop(
            signals, source, kwargs.pop("temperature_source", None),
            rate_hz=kwargs.pop("rate_hz", 10.0),
            clock=clock, sleep=clock.sleep, **kwargs,
        )
        return loop, signals

    def test_it_stops_after_the_requested_samples(self, fake_analog_source):
        loop, _ = self.make(
            GaspermConfig(), ["inlet_pressure"], fake_analog_source({"ai0": 2.5}),
            max_samples=5,
        )
        assert loop.run(install_signal_handler=False) == 5
        assert "5 samples" in loop.stop_reason

    def test_it_stops_after_the_requested_duration(self, fake_analog_source):
        loop, _ = self.make(
            GaspermConfig(), ["inlet_pressure"], fake_analog_source({"ai0": 2.5}),
            duration_s=1.0, rate_hz=10.0,
        )
        loop.run(install_signal_handler=False)
        assert loop.sample_count == 10
        assert "1 s" in loop.stop_reason

    def test_nothing_is_accumulated(self, fake_analog_source):
        """A preview left running for an hour must not grow without bound."""
        loop, _ = self.make(
            GaspermConfig(), ["inlet_pressure"], fake_analog_source({"ai0": 2.5}),
            max_samples=50,
        )
        loop.run(install_signal_handler=False)
        assert not hasattr(loop, "readings")
        assert loop.latest is not None
        assert loop.latest.index == 49

    def test_both_sources_are_closed(self, fake_analog_source, fake_temperature_source):
        source = fake_analog_source({"ai0": 2.5})
        probe = fake_temperature_source(21.0)
        loop, _ = self.make(
            GaspermConfig(), ["inlet_pressure", "temperature"], source,
            temperature_source=probe, max_samples=2,
        )
        loop.run(install_signal_handler=False)
        assert source.closed and probe.closed

    def test_a_sample_carries_both_the_value_and_the_volts(self, fake_analog_source):
        config = GaspermConfig()
        volts, _ = midscale_pressure(config)
        expected = available_signals(config)["inlet_pressure"].convert(volts)
        loop, _ = self.make(
            config, ["inlet_pressure"], fake_analog_source({"ai0": volts}),
            max_samples=1,
        )
        loop.run(install_signal_handler=False)
        assert loop.latest.raw["inlet_pressure"] == volts
        assert loop.latest.values["inlet_pressure"] == pytest.approx(expected)

    def test_a_mute_probe_leaves_a_gap_rather_than_a_number(
        self, fake_analog_source, fake_temperature_source
    ):
        loop, signals = self.make(
            GaspermConfig(), ["inlet_pressure", "temperature"],
            fake_analog_source({"ai0": 2.5}),
            temperature_source=fake_temperature_source(None), max_samples=1,
        )
        loop.run(install_signal_handler=False)
        assert "temperature" not in loop.latest.values
        assert loop.latest.temperature_ok is False
        # And the console says so rather than showing a blank column.
        assert "no probe reading" in format_preview_line(loop.latest, signals)

    def test_a_failing_display_does_not_end_the_preview(self, fake_analog_source):
        def explode(sample):
            raise RuntimeError("the window went away")

        loop, _ = self.make(
            GaspermConfig(), ["inlet_pressure"], fake_analog_source({"ai0": 2.5}),
            max_samples=3, on_sample=explode,
        )
        assert loop.run(install_signal_handler=False) == 3

    def test_a_daq_failure_stops_the_preview(self, fake_analog_source):
        from gasperm.hardware.daq import DaqError

        source = fake_analog_source({"ai0": 2.5})
        source.fail_after = 2
        loop, _ = self.make(GaspermConfig(), ["inlet_pressure"], source, max_samples=10)
        with pytest.raises(DaqError):
            loop.run(install_signal_handler=False)
        assert source.closed

    def test_a_probe_only_preview_needs_no_daq(self, fake_temperature_source):
        signals = resolve_signals(GaspermConfig(), ["temperature"])
        clock = _Clock()
        loop = PreviewLoop(
            signals, None, fake_temperature_source(23.5), rate_hz=10.0,
            max_samples=2, clock=clock, sleep=clock.sleep,
        )
        loop.run(install_signal_handler=False)
        assert loop.latest.values["temperature"] == pytest.approx(23.5)

    def test_a_non_positive_rate_is_refused(self):
        with pytest.raises(ValueError, match="must be positive"):
            PreviewLoop([], None, None, rate_hz=0.0)


def rig_with_pulse_pair():
    """The shipped rig plus its dedicated 0-100 bar pair on ai4/ai5, 0-10 V."""
    from gasperm.config import PulseTransducersConfig

    config = GaspermConfig()
    config.hardware.pulse_transducers = PulseTransducersConfig()
    return config


class TestPulseDifferential:
    """``pulse_dp``: the quantity pulse decay measures, which neither panel shows.

    A pulse is a fraction of a percent of either absolute trace, so it stays
    invisible until the difference gets its own panel. These check that the
    number on that panel really is the difference of the two above it -- and
    that it never pretends to be a voltage, because no wire carries it.
    """

    def dp_from(self, config, source_factory, *, up, down, channels=("ai4", "ai5")):
        """One sample through the real loop; returns its dP."""
        signals = resolve_signals(config, ["pulse_dp"])
        clock = _Clock()
        loop = PreviewLoop(
            signals,
            source_factory(dict(zip(channels, (up, down)))),
            None, rate_hz=10.0, max_samples=1, clock=clock, sleep=clock.sleep,
        )
        loop.run(install_signal_handler=False)
        return loop.latest

    def test_it_is_offered_next_to_the_pair_it_subtracts(self):
        catalogue = available_signals(rig_with_pulse_pair())
        keys = list(catalogue)
        assert keys.index("pulse_dp") == keys.index("pulse_downstream") + 1
        signal = catalogue["pulse_dp"]
        assert signal.label == "dP"
        assert signal.is_differential
        assert (signal.channel, signal.subtracted.channel) == ("ai4", "ai5")

    def test_it_is_the_difference_of_the_two_panels_above_it(self):
        """0-10 V over 0-100 bar: 6 V against 5 V is 10 bar, hand-checkable."""
        config = rig_with_pulse_pair()
        config.run.display_pressure_unit = "kPa"
        catalogue = available_signals(config)
        difference = (
            catalogue["pulse_upstream"].convert(6.0)
            - catalogue["pulse_downstream"].convert(5.0)
        )
        assert catalogue["pulse_dp"].unit == "kPa"
        assert difference == pytest.approx(units.from_atm(units.to_atm(10.0, "bar"), "kPa"))

    def test_the_loop_computes_it_from_both_channels(self, fake_analog_source):
        config = rig_with_pulse_pair()
        config.run.display_pressure_unit = "bar"
        sample = self.dp_from(config, fake_analog_source, up=6.0, down=5.0)
        assert sample.values["pulse_dp"] == pytest.approx(10.0)

    def test_it_shows_the_zero_mismatch_a_holding_rig_still_has(
        self, fake_analog_source
    ):
        """What the pulse-decay fit's free offset exists to absorb; see it first."""
        config = rig_with_pulse_pair()
        config.run.display_pressure_unit = "bar"
        sample = self.dp_from(config, fake_analog_source, up=5.0, down=5.02)
        assert sample.values["pulse_dp"] == pytest.approx(-0.2)

    def test_a_gauge_pair_does_not_add_atmospheric_twice(self, fake_analog_source):
        """dP is a difference, so the atmospheric term cancels out of it."""
        config = rig_with_pulse_pair()
        absolute = self.dp_from(config, fake_analog_source, up=6.0, down=5.0)
        for end in ("upstream", "downstream"):
            getattr(config.hardware.pulse_transducers, end).reading_type = "gauge"
        gauge = self.dp_from(config, fake_analog_source, up=6.0, down=5.0)
        assert gauge.values["pulse_dp"] == pytest.approx(absolute.values["pulse_dp"])

    def test_it_carries_no_raw_value(self, fake_analog_source):
        """A difference of two voltages is not one, so there is nothing to store."""
        sample = self.dp_from(
            rig_with_pulse_pair(), fake_analog_source, up=6.0, down=5.0
        )
        assert "pulse_dp" not in sample.raw
        assert "pulse_dp" in sample.values

    def test_selecting_it_alone_still_opens_both_channels(self):
        signals = resolve_signals(rig_with_pulse_pair(), ["pulse_dp"])
        specs = preview_channel_specs(signals)
        assert [spec.name for spec in specs] == ["ai4", "ai5"]
        assert all((s.min_volts, s.max_volts) == (0.0, 10.0) for s in specs)

    def test_the_whole_group_still_opens_each_input_once(self):
        signals = resolve_signals(rig_with_pulse_pair(), ["pulse"])
        assert [spec.name for spec in preview_channel_specs(signals)] == ["ai4", "ai5"]

    def test_it_takes_its_own_unit_not_the_upstream_panels(self):
        """`pulse_upstream:bar` and `pulse_dp:kPa` must not cross over."""
        signals = resolve_signals(
            rig_with_pulse_pair(), ["pulse_upstream:bar", "pulse_dp:kPa"]
        )
        dp = signals[1]
        assert dp.unit == "kPa"
        assert dp.convert(6.0) - dp.subtracted.convert(5.0) == pytest.approx(
            units.from_atm(units.to_atm(10.0, "bar"), "kPa")
        )

    def test_a_unit_from_the_wrong_family_is_refused(self):
        with pytest.raises(PreviewError, match="pressure unit"):
            resolve_signals(rig_with_pulse_pair(), ["pulse_dp:sccm"])

    def test_it_stays_in_its_unit_under_volts(self):
        signals = resolve_signals(rig_with_pulse_pair(), ["pulse_dp"])
        dp = signals[0]
        assert dp.calibrated_only is True
        assert dp.shown_as_volts(volts=True) is False
        assert "dP (kPa)" in preview_header(signals, volts=True)
        sample = PreviewSample(0, 0.0, {"pulse_dp": 1000.0}, {})
        assert "1000" in format_preview_line(sample, signals, volts=True)

    def test_the_default_selection_includes_it_with_a_dedicated_pair(self):
        assert "pulse_dp" in default_selection(rig_with_pulse_pair())
        assert "pulse_dp" not in default_selection(GaspermConfig())

    def test_it_can_still_be_asked_for_on_a_rig_without_a_dedicated_pair(self):
        """The steady-state differential is worth watching too."""
        signals = resolve_signals(GaspermConfig(), ["pulse_dp"])
        assert (signals[0].channel, signals[0].subtracted.channel) == ("ai0", "ai1")
        assert "NO dedicated pulse pair" in signals[0].detail

    def test_it_gets_its_own_plot_panel_in_its_own_unit(self):
        from gasperm.plotting import PreviewPlot

        signals = resolve_signals(rig_with_pulse_pair(), ["pulse"])
        plot = PreviewPlot(signals, volts=True).open()
        try:
            assert [p.key for p in plot._panels] == [
                "pulse_upstream", "pulse_downstream", "pulse_dp"
            ]
            # --volts relabels the two transducers but not their difference.
            assert [p.ylabel for p in plot._panels] == ["pP1 (V)", "pP2 (V)", "dP (kPa)"]
            plot.add(
                PreviewSample(
                    0, 0.0,
                    {"pulse_upstream": 6e5, "pulse_downstream": 5e5, "pulse_dp": 1e5},
                    {"pulse_upstream": 6.0, "pulse_downstream": 5.0},
                )
            )
            assert plot._history.recent["pulse_upstream"] == [6.0]
            assert plot._history.recent["pulse_dp"] == [1e5]
        finally:
            plot.close()


class TestConsole:
    def sample(self, **values):
        return PreviewSample(
            index=0, elapsed_s=1.5,
            values=values, raw={key: 1.0 for key in values},
        )

    def test_the_header_matches_the_line_width(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure", "flow"])
        header = preview_header(signals)
        line = format_preview_line(
            self.sample(inlet_pressure=500.0, **{"flow.low_range": 12.5}), signals
        )
        assert len(header) == len(line)

    def test_the_header_names_the_unit(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure:bar"])
        assert "P1 (bar)" in preview_header(signals)

    def test_volts_mode_shows_the_raw_value_and_says_so(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        sample = PreviewSample(
            index=0, elapsed_s=1.5,
            values={"inlet_pressure": 34475.0}, raw={"inlet_pressure": 2.5},
        )
        assert "P1 (V)" in preview_header(signals, volts=True)
        assert "P1 (kPa)" in preview_header(signals, volts=False)
        assert "2.5" in format_preview_line(sample, signals, volts=True)
        assert "34475" not in format_preview_line(sample, signals, volts=True)
        assert "3.448e+04" in format_preview_line(sample, signals, volts=False)

    def test_an_uncalibrated_channel_is_always_volts(self):
        signals = resolve_signals(GaspermConfig(), ["ai7"])
        assert "ai7 (V)" in preview_header(signals)

    def test_a_missing_value_is_a_dash_not_a_zero(self):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        assert "--" in format_preview_line(self.sample(), signals)


class TestThrottle:
    def test_the_first_update_is_always_due(self):
        assert ConsoleThrottle(0.5).due(100.0) is True

    def test_updates_inside_the_interval_are_skipped(self):
        throttle = ConsoleThrottle(0.5)
        throttle.due(100.0)
        assert throttle.due(100.2) is False
        assert throttle.due(100.6) is True


class TestPreviewPlot:
    def plot_for(self, keys, **kwargs):
        from gasperm.plotting import PreviewPlot

        signals = resolve_signals(GaspermConfig(), keys)
        return PreviewPlot(signals, **kwargs).open(), signals

    def test_one_panel_per_signal_in_selection_order(self):
        plot, _ = self.plot_for(["flow", "inlet_pressure"])
        assert [p.key for p in plot._panels] == ["flow.low_range", "inlet_pressure"]
        assert len(plot._axes) == 2
        plot.close()

    def test_the_panel_is_labelled_with_the_signal_unit(self):
        plot, _ = self.plot_for(["inlet_pressure:bar"])
        assert plot._panels[0].ylabel == "P1 (bar)"
        plot.close()

    def test_volts_mode_relabels_and_plots_the_raw_value(self):
        plot, _ = self.plot_for(["inlet_pressure"], volts=True)
        assert plot._panels[0].ylabel == "P1 (V)"
        plot.add(PreviewSample(0, 0.0, {"inlet_pressure": 500.0}, {"inlet_pressure": 2.5}))
        assert plot._history.recent["inlet_pressure"] == [2.5]
        plot.close()

    def test_no_criteria_are_drawn_on_top_of_the_traces(self):
        """No detector runs, so bands or shading would assert an untested claim.

        The corner readout is not one of those: it restates the sample that was
        just plotted, which is the one thing preview is certain of.
        """
        plot, _ = self.plot_for(["inlet_pressure"])
        for index in range(20):
            plot.add(
                PreviewSample(index, index * 0.1, {"inlet_pressure": 500.0}, {"inlet_pressure": 2.5})
            )
        plot.maybe_redraw(now=1000.0)
        axis = plot._axes[0]
        assert list(axis.patches) == []      # no steady shading
        assert len(axis.lines) == 1          # the trace, and no criterion lines
        texts = [t.get_text() for t in axis.texts]
        assert texts == ["500 kPa"]          # the readout, and nothing else
        plot.close()

    def test_the_readout_shows_the_latest_value(self):
        plot, _ = self.plot_for(["inlet_pressure"])
        for index, value in enumerate((500.0, 512.5, 523.75)):
            plot.add(PreviewSample(index, index * 0.1, {"inlet_pressure": value}, {}))
        plot.maybe_redraw(now=1000.0)
        assert [t.get_text() for t in plot._axes[0].texts] == ["523.8 kPa"]
        plot.close()

    def test_the_readout_follows_volts_mode(self):
        """It is the number written down from a wiring check; it must not lie."""
        plot, _ = self.plot_for(["inlet_pressure"], volts=True)
        plot.add(PreviewSample(0, 0.0, {"inlet_pressure": 500.0}, {"inlet_pressure": 2.5}))
        plot.maybe_redraw(now=1000.0)
        assert [t.get_text() for t in plot._axes[0].texts] == ["2.5 V"]
        plot.close()

    def test_a_signal_with_no_reading_reads_as_a_gap(self):
        """Same '--' the console shows; never the last value it happened to have."""
        plot, _ = self.plot_for(["temperature"])
        plot.add(PreviewSample(0, 0.0, {"temperature": 21.5}, {}))
        plot.add(PreviewSample(1, 0.1, {}, {}, temperature_ok=False))
        plot.maybe_redraw(now=1000.0)
        assert [t.get_text() for t in plot._axes[0].texts] == ["--"]
        plot.close()

    def test_a_missing_signal_leaves_a_gap(self):
        plot, _ = self.plot_for(["temperature"])
        plot.add(PreviewSample(0, 0.0, {}, {}, temperature_ok=False))
        assert math.isnan(plot._history.recent["temperature"][0])
        plot.close()

    def test_the_title_says_which_view_and_which_mode(self):
        plot, _ = self.plot_for(["inlet_pressure"], volts=True, window_s=30.0)
        plot.add(PreviewSample(0, 0.0, {"inlet_pressure": 1.0}, {"inlet_pressure": 1.0}))
        plot.maybe_redraw(now=1000.0)
        title = plot._figure._suptitle.get_text()
        assert "raw volts" in title and "last 30 s" in title
        plot.close()


class TestRecorder:
    """The ``--save`` file: decimated, instantaneous, never overwriting."""

    def make(self, tmp_path, keys=("inlet_pressure",), interval_s=None):
        config = GaspermConfig()
        signals = resolve_signals(config, list(keys))
        return PreviewRecorder(tmp_path / "log.csv", signals, interval_s).open()

    @staticmethod
    def rows(recorder):
        import csv

        recorder.close()
        with open(recorder.path, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    @staticmethod
    def sample(elapsed, **values):
        return PreviewSample(
            index=0, elapsed_s=elapsed, values=values, raw={k: v / 100 for k, v in values.items()}
        )

    def test_every_sample_is_written_without_an_interval(self, tmp_path):
        recorder = self.make(tmp_path)
        for i in range(5):
            recorder.offer(self.sample(i * 0.1, inlet_pressure=100.0 + i))
        assert recorder.rows_written == 5

    def test_an_interval_keeps_one_instantaneous_sample_per_slot(self, tmp_path):
        recorder = self.make(tmp_path, interval_s=1.0)
        for i in range(31):  # 3 s of a 10 Hz signal
            recorder.offer(self.sample(i * 0.1, inlet_pressure=float(i)))
        rows = self.rows(recorder)
        # Slots at 0, 1, 2 and 3 s -- and the value is that sample's own, not a mean.
        assert [float(r["elapsed_s"]) for r in rows] == pytest.approx([0.0, 1.0, 2.0, 3.0])
        assert [float(r["inlet_pressure [kPa]"]) for r in rows] == [0.0, 10.0, 20.0, 30.0]

    def test_a_stall_gives_one_row_not_a_burst(self, tmp_path):
        recorder = self.make(tmp_path, interval_s=1.0)
        recorder.offer(self.sample(0.0, inlet_pressure=1.0))
        assert recorder.offer(self.sample(5.3, inlet_pressure=2.0))
        assert not recorder.offer(self.sample(5.4, inlet_pressure=3.0))
        assert recorder.offer(self.sample(6.0, inlet_pressure=4.0))
        assert recorder.rows_written == 3

    def test_the_header_carries_units_and_both_values(self, tmp_path):
        recorder = self.make(tmp_path, keys=("inlet_pressure",))
        recorder.offer(self.sample(0.0, inlet_pressure=250.0))
        rows = self.rows(recorder)
        assert list(rows[0]) == [
            "timestamp", "elapsed_s", "inlet_pressure [kPa]", "inlet_pressure raw [V]", "note",
        ]
        assert float(rows[0]["inlet_pressure [kPa]"]) == 250.0
        assert float(rows[0]["inlet_pressure raw [V]"]) == 2.5

    def test_a_differential_and_the_probe_have_no_raw_column(self, tmp_path):
        recorder = self.make(tmp_path, keys=("pulse_dp", "temperature"))
        columns = recorder.columns()
        assert not any("raw" in c for c in columns)
        assert any(c.startswith("pulse_dp [") for c in columns)

    def test_a_missing_value_is_an_empty_cell(self, tmp_path):
        recorder = self.make(tmp_path, keys=("inlet_pressure", "temperature"))
        recorder.offer(self.sample(0.0, inlet_pressure=1.0))  # probe gave nothing
        row = self.rows(recorder)[0]
        assert row["temperature [C]"] == ""

    def test_an_existing_file_is_never_overwritten(self, tmp_path):
        (tmp_path / "log.csv").write_text("precious", encoding="utf-8")
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        with pytest.raises(FileExistsError):
            PreviewRecorder(tmp_path / "log.csv", signals).open()
        assert (tmp_path / "log.csv").read_text(encoding="utf-8") == "precious"

    def test_a_non_positive_interval_is_refused(self, tmp_path):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        with pytest.raises(ValueError):
            PreviewRecorder(tmp_path / "x.csv", signals, 0.0)


class _Wall:
    """A settable wall clock for recorder tests."""

    def __init__(self, when) -> None:
        self.when = when

    def __call__(self):
        return self.when

    def advance(self, seconds: float) -> None:
        from datetime import timedelta

        self.when = self.when + timedelta(seconds=seconds)


def _t0():
    from datetime import datetime, timezone

    return datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


class TestRecorderForLongRuns:
    """What a log left running for weeks needs beyond writing rows."""

    def make(self, path, wall, *, keys=("inlet_pressure",), **kwargs):
        signals = resolve_signals(GaspermConfig(), list(keys))
        return PreviewRecorder(path, signals, clock=wall, **kwargs).open()

    @staticmethod
    def read(path):
        import csv

        with open(path, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    @staticmethod
    def sample(elapsed, value=1.0):
        return PreviewSample(0, elapsed, {"inlet_pressure": value}, {"inlet_pressure": 0.01})

    # -- append -----------------------------------------------------------

    def test_append_continues_the_file_and_its_timeline(self, tmp_path):
        path = tmp_path / "log.csv"
        wall = _Wall(_t0())
        first = self.make(path, wall)
        first.offer(self.sample(0.0))
        wall.advance(5)
        first.offer(self.sample(5.0))
        first.close()

        wall.advance(95)  # the PC was off for a while: 100 s since the first row
        second = self.make(path, wall, append=True)
        second.offer(self.sample(0.0))
        wall.advance(2)
        second.offer(self.sample(2.0))
        second.close()

        rows = self.read(path)
        assert [r["note"] for r in rows] == ["", "", "restart", "", ""]
        assert [float(r["elapsed_s"]) for r in rows] == pytest.approx(
            [0.0, 5.0, 100.0, 100.0, 102.0]
        )
        # Only data rows count as rows saved.
        assert second.rows_written == 2 and second.notes_written == 1

    def test_append_creates_a_missing_file(self, tmp_path):
        path = tmp_path / "log.csv"
        recorder = self.make(path, _Wall(_t0()), append=True)
        recorder.offer(self.sample(0.0))
        recorder.close()
        assert [r["note"] for r in self.read(path)] == [""]

    def test_append_refuses_different_columns_and_leaves_the_file_alone(self, tmp_path):
        path = tmp_path / "log.csv"
        first = self.make(path, _Wall(_t0()))
        first.offer(self.sample(0.0))
        first.close()
        before = path.read_bytes()
        with pytest.raises(PreviewError, match="different columns"):
            self.make(path, _Wall(_t0()), keys=("inlet_pressure", "outlet_pressure"), append=True)
        assert path.read_bytes() == before

    def test_a_row_cut_short_by_a_power_failure_does_not_fuse_with_the_next(self, tmp_path):
        path = tmp_path / "log.csv"
        first = self.make(path, _Wall(_t0()))
        first.offer(self.sample(0.0))
        first.close()
        with open(path, "a", encoding="utf-8", newline="") as handle:
            handle.write("2026-12-14T12:00:05.000+00:00,5.0,12")  # no newline: cut off
        second = self.make(path, _Wall(_t0()), append=True)
        second.close()
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[-2] == "2026-12-14T12:00:05.000+00:00,5.0,12"  # left as it was found
        assert lines[-1].startswith("2026-12-14T") and lines[-1].endswith("restart")

    def test_without_append_an_existing_file_is_still_refused(self, tmp_path):
        path = tmp_path / "log.csv"
        self.make(path, _Wall(_t0())).close()
        with pytest.raises(FileExistsError):
            self.make(path, _Wall(_t0()))

    # -- notes ------------------------------------------------------------

    def test_a_note_is_a_row_with_text_and_no_values(self, tmp_path):
        path = tmp_path / "log.csv"
        recorder = self.make(path, _Wall(_t0()))
        recorder.offer(self.sample(0.0, 7.0))
        recorder.note("daq lost: usb unplugged", 30.0)
        recorder.close()
        rows = self.read(path)
        assert rows[1]["note"] == "daq lost: usb unplugged"
        assert rows[1]["inlet_pressure [kPa]"] == "" and rows[1]["inlet_pressure raw [V]"] == ""
        assert float(rows[1]["elapsed_s"]) == 30.0
        assert recorder.rows_written == 1

    # -- rotation ---------------------------------------------------------

    def test_daily_rotation_starts_a_new_file_at_midnight(self, tmp_path):
        from datetime import datetime, timezone

        wall = _Wall(datetime(2026, 12, 14, 23, 59, 58, tzinfo=timezone.utc))
        recorder = self.make(tmp_path / "log.csv", wall, rotate="daily")
        recorder.offer(self.sample(0.0))
        wall.advance(3)  # 00:00:01 on the 15th
        recorder.offer(self.sample(3.0))
        recorder.close()

        assert sorted(f.name for f in tmp_path.iterdir()) == [
            "log_2026-12-14.csv", "log_2026-12-15.csv",
        ]
        second = self.read(tmp_path / "log_2026-12-15.csv")
        assert [r["note"] for r in second] == ["rotate", ""]
        # The new file has its own header, and the timeline keeps running.
        assert float(second[1]["elapsed_s"]) == 3.0

    def test_rotation_names(self):
        from datetime import datetime, timezone

        day = datetime(2026, 12, 14, tzinfo=timezone.utc)
        assert rotated_path("a/log.csv", "none", day).as_posix() == "a/log.csv"
        assert rotated_path("a/log.csv", "daily", day).name == "log_2026-12-14.csv"
        # 1 Jan 2027 belongs to ISO week 53 of *2026* -- the ISO year, not the calendar one.
        new_year = datetime(2027, 1, 1, tzinfo=timezone.utc)
        assert rotated_path("log.csv", "weekly", new_year).name == "log_2026-W53.csv"

    def test_an_unknown_rotation_is_refused(self, tmp_path):
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        with pytest.raises(ValueError):
            PreviewRecorder(tmp_path / "x.csv", signals, rotate="hourly")

    # -- durability -------------------------------------------------------

    def test_fsync_is_throttled_not_per_row(self, tmp_path, monkeypatch):
        import os

        calls = []
        monkeypatch.setattr(os, "fsync", lambda fd: calls.append(fd))
        mono = {"now": 0.0}
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        recorder = PreviewRecorder(
            tmp_path / "log.csv", signals, clock=_Wall(_t0()),
            monotonic=lambda: mono["now"], fsync_interval_s=1.0,
        ).open()
        for i in range(20):  # 20 rows inside one second
            recorder.offer(self.sample(i * 0.01))
        assert len(calls) == 1
        mono["now"] = 1.5
        recorder.offer(self.sample(1.5))
        assert len(calls) == 2
        recorder.close()
        assert len(calls) == 3  # and a final one on close


class TestLoopOutage:
    """A DAQ that stops answering is an outage to wait out, not the end of a log."""

    def make(self, first, reopen, **kwargs):
        clock = _Clock()
        signals = resolve_signals(GaspermConfig(), ["inlet_pressure"])
        events = []
        seen = []
        loop = PreviewLoop(
            signals, first, rate_hz=10.0, clock=clock, sleep=clock.sleep,
            reopen=reopen, on_event=lambda text, t: events.append((text, t)),
            on_sample=seen.append, **kwargs,
        )
        return loop, events, seen

    def test_it_reopens_and_carries_on(self, fake_analog_source):
        first = fake_analog_source({"ai0": 2.5})
        first.fail_after = 3
        attempts = []

        def reopen():
            attempts.append(1)
            if len(attempts) == 1:
                raise DaqError("still gone")
            return fake_analog_source({"ai0": 2.5})

        loop, events, seen = self.make(first, reopen, max_samples=8)
        assert loop.run(install_signal_handler=False) == 8
        assert first.closed
        assert [e[0].split(":")[0].split(" after")[0] for e in events] == [
            "daq lost", "daq restored",
        ]
        assert "usb" not in events[0][0] and "simulated DAQ unplug" in events[0][0]
        # Indices are continuous and elapsed time kept running through the outage...
        assert [x.index for x in seen] == list(range(8))
        assert seen[3].elapsed_s - seen[2].elapsed_s >= 3.0
        # ...and the loop did not sprint through the slots it missed afterwards.
        gaps = [b.elapsed_s - a.elapsed_s for a, b in zip(seen[3:], seen[4:])]
        assert gaps == pytest.approx([0.1] * len(gaps))

    def test_it_gives_up_after_the_maximum_outage(self, fake_analog_source):
        first = fake_analog_source({"ai0": 2.5})
        first.fail_after = 1

        def reopen():
            raise DaqError("never comes back")

        loop, events, _ = self.make(first, reopen, max_outage_s=5.0, max_samples=100)
        with pytest.raises(DaqError, match="never comes back"):
            loop.run(install_signal_handler=False)
        assert any("giving up" in text for text, _ in events)

    def test_a_task_that_opens_but_cannot_read_is_closed_and_retried(self, fake_analog_source):
        first = fake_analog_source({"ai0": 2.5})
        first.fail_after = 1
        broken = fake_analog_source({"ai0": 2.5})
        broken.fail_after = 0
        sources = iter([broken, fake_analog_source({"ai0": 2.5})])
        loop, events, _ = self.make(first, lambda: next(sources), max_samples=4)
        assert loop.run(install_signal_handler=False) == 4
        assert broken.closed

    def test_a_stop_request_ends_an_outage(self, fake_analog_source):
        first = fake_analog_source({"ai0": 2.5})
        first.fail_after = 1
        loop, events, _ = self.make(first, lambda: (_ for _ in ()).throw(DaqError("down")))
        original = loop.on_event
        loop.on_event = lambda text, t: (original(text, t), loop.request_stop("interrupted"))
        assert loop.run(install_signal_handler=False) == 1
        assert loop.stop_reason == "interrupted"

    def test_without_reopen_the_first_error_still_ends_the_run(self, fake_analog_source):
        first = fake_analog_source({"ai0": 2.5})
        first.fail_after = 2
        loop, _, _ = self.make(first, None, max_samples=10)
        with pytest.raises(DaqError):
            loop.run(install_signal_handler=False)


class TestBenchConfig:
    """Preview describes a rig, so it must load without a plug."""

    def test_it_loads_hardware_and_run_with_no_sample_file(self, tmp_path):
        rig = init_rig(tmp_path / "rig")
        assert not (rig / "sample.yaml").exists()
        config = load_bench_config(rig)
        assert config.hardware.daq.device_name
        assert config.run.display_pressure_unit

    def test_a_missing_hardware_file_still_fails_clearly(self, tmp_path):
        with pytest.raises(ConfigError, match="hardware"):
            load_bench_config(tmp_path)


class TestPreviewCommand:
    """The command end to end, against the fake driver."""

    def run_preview(self, rig, *args, **kwargs):
        return runner.invoke(app, ["preview", "-c", str(rig), *args], **kwargs)

    def test_list_needs_no_hardware_at_all(self, tmp_path):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "--list")
        assert result.exit_code == 0, result.output
        output = strip_ansi(result.output)
        assert "inlet_pressure" in output
        assert "ai0" in output
        assert "raw volts" in output

    def test_it_samples_and_stores_nothing(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        volts, _ = midscale_pressure(load_bench_config(rig))
        expected = available_signals(load_bench_config(rig))["inlet_pressure"].convert(
            volts
        )
        fake_nidaqmx.voltages = {"ai0": volts}
        result = self.run_preview(
            rig, "--signal", "inlet_pressure", "-n", "3", "--rate", "50"
        )
        assert result.exit_code == 0, result.output
        output = strip_ansi(result.output)
        assert "3 sample(s) previewed" in output
        assert "Nothing was written" in output
        assert f"{expected:.4g}" in output
        # No run directory, no CSV, no sidecar -- anywhere.
        assert list(rig.rglob("*.csv")) == []
        assert not (rig / "runs").exists()

    def test_only_the_selected_channel_is_opened(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 1.0}
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output
        assert fake_nidaqmx.instances[-1].channel_names == ["ai0"]

    def test_the_inactive_flowmeter_can_be_watched(self, tmp_path, fake_nidaqmx):
        """The reason preview picks its own channels rather than the run's."""
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai3": 0.02}
        result = self.run_preview(rig, "-s", "flow.high_range", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output
        assert fake_nidaqmx.instances[-1].channel_names == ["ai3"]

    def test_a_bare_channel_is_read_as_volts(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai7": 3.3}
        result = self.run_preview(rig, "-s", "ai7", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output
        added = fake_nidaqmx.instances[-1].ai_channels.added[0]
        assert (added["min_val"], added["max_val"]) == (-10.0, 10.0)
        assert "3.3" in strip_ansi(result.output)

    def test_volts_mode_reports_the_wire(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        config = load_bench_config(rig)
        volts, _ = midscale_pressure(config)
        calibrated = available_signals(config)["inlet_pressure"].convert(volts)
        fake_nidaqmx.voltages = {"ai0": volts}
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "--volts", "-n", "1", "--rate", "50"
        )
        output = strip_ansi(result.output)
        assert "P1 (V)" in output
        assert f"{volts:.4g}" in output
        assert f"{calibrated:.4g}" not in output

    def test_a_unit_can_be_chosen_per_signal(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        result = self.run_preview(
            rig, "-s", "inlet_pressure:bar", "-n", "1", "--rate", "50"
        )
        assert result.exit_code == 0, result.output
        assert "P1 (bar)" in strip_ansi(result.output)

    def test_an_unknown_signal_fails_before_the_daq_is_touched(
        self, tmp_path, fake_nidaqmx
    ):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "-s", "p1", "-n", "1")
        assert result.exit_code == 1
        assert "not a signal on this rig" in strip_ansi(result.output)
        assert fake_nidaqmx.instances == []

    def test_opposite_plot_views_are_refused(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "--plot-window", "10", "--plot-from-start")
        assert result.exit_code == 1
        assert "opposite views" in strip_ansi(result.output)

    def test_the_plot_flag_opens_a_window_and_closes_it(
        self, tmp_path, fake_nidaqmx, monkeypatch
    ):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        opened = []

        from gasperm import plotting

        original = plotting.PreviewPlot

        class Recording(original):
            def open(self):
                opened.append(self)
                return self

            def close(self):
                self.closed = True

        monkeypatch.setattr(plotting, "PreviewPlot", Recording)
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "--plot", "-n", "2", "--rate", "50"
        )
        assert result.exit_code == 0, result.output
        assert len(opened) == 1
        assert opened[0].closed is True
        assert len(opened[0]._history) == 2

    def test_the_probe_is_only_opened_when_it_is_wanted(
        self, tmp_path, fake_nidaqmx, monkeypatch
    ):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}

        from gasperm import cli

        def refuse(config):
            raise AssertionError("the probe must not be opened for a pressure preview")

        monkeypatch.setattr(cli, "_open_temperature_source", refuse)
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output

    def test_an_explicitly_asked_for_probe_that_fails_is_fatal(
        self, tmp_path, fake_nidaqmx, monkeypatch
    ):
        rig = init_rig(tmp_path / "rig")

        from gasperm import cli

        def fail(config):
            raise OSError("COM4 could not be opened")

        monkeypatch.setattr(cli, "_open_temperature_source", fail)
        result = self.run_preview(rig, "-s", "temperature", "-n", "1")
        assert result.exit_code == 1
        assert "COM4" in strip_ansi(result.output)

    def test_a_default_probe_that_fails_only_drops_its_column(
        self, tmp_path, fake_nidaqmx, monkeypatch
    ):
        """The DAQ half of a default preview is still worth watching."""
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5, "ai1": 0.5, "ai2": 1.0}

        from gasperm import cli

        def fail(config):
            raise OSError("COM4 could not be opened")

        monkeypatch.setattr(cli, "_open_temperature_source", fail)
        result = self.run_preview(rig, "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output
        output = strip_ansi(result.output)
        assert "Previewing without the temperature probe" in output
        assert "P1 (kPa)" in output

    def test_the_console_is_throttled_but_ends_on_the_last_sample(
        self, tmp_path, fake_nidaqmx
    ):
        """The DAQ runs at full rate; the text does not, and must still be current."""

        class Ramp(dict):
            """A different voltage every read, so each sample is identifiable."""

            def __init__(self) -> None:
                super().__init__()
                self.reads = 0

            def get(self, key, default=0.0):  # noqa: ANN001
                if key != "ai0":
                    return default
                self.reads += 1
                return 0.1 * self.reads

        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = Ramp()
        config = load_bench_config(rig)
        convert = available_signals(config)["inlet_pressure"].convert

        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "8", "--rate", "400")
        assert result.exit_code == 0, result.output
        output = strip_ansi(result.output)

        data_lines = [
            line for line in output.splitlines() if re.match(r"\s*[\d.]+s\s", line)
        ]
        # Eight samples in 20 ms, against a 0.5 s console interval: one tick,
        # plus the final line.
        assert 0 < len(data_lines) < 8
        assert f"{convert(0.1):.4g}" in output   # the first, printed on the first tick
        assert f"{convert(0.8):.4g}" in output   # the last, printed unconditionally

    def test_the_pulse_pair_is_opened_by_one_flag(self, tmp_path, fake_nidaqmx):
        """The case that matters: check both pulse transducers, whichever they are."""
        rig = init_rig_with_pulse_pair(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai4": 1.0, "ai5": 0.99}
        result = self.run_preview(rig, "-s", "pulse", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output
        assert fake_nidaqmx.instances[-1].channel_names == ["ai4", "ai5"]
        output = strip_ansi(result.output)
        assert "pP1" in output and "pP2" in output
        assert "dedicated pulse transducer" in output

    def test_without_a_dedicated_pair_it_opens_the_steady_state_one_and_says_so(
        self, tmp_path, fake_nidaqmx
    ):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 1.0, "ai1": 0.99}
        result = self.run_preview(rig, "-s", "pulse", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output
        assert fake_nidaqmx.instances[-1].channel_names == ["ai0", "ai1"]
        assert "NO dedicated pulse pair" in strip_ansi(result.output)

    def test_list_warns_when_the_rig_has_no_dedicated_pulse_pair(self, tmp_path):
        rig = init_rig(tmp_path / "rig")
        output = strip_ansi(self.run_preview(rig, "--list").output)
        assert "NO dedicated pulse transducers" in output
        assert "hardware.pulse_transducers" in output

    def test_a_missing_rig_says_which_file(self, tmp_path):
        result = self.run_preview(tmp_path / "nowhere", "--list")
        assert result.exit_code == 1
        assert "hardware.yaml" in strip_ansi(result.output)

    def test_no_sample_file_is_required(self, tmp_path, fake_nidaqmx):
        """You preview a bench with nothing in the holder."""
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        for stray in rig.rglob("*.yaml"):
            assert stray.name != "sample.yaml"
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "1", "--rate", "50")
        assert result.exit_code == 0, result.output

    def test_the_flags_are_documented_in_help(self):
        result = runner.invoke(app, ["preview", "--help"], env={"COLUMNS": "200"})
        output = strip_ansi(result.output)
        for flag in ("--signal", "--list", "--volts", "--plot", "--rate", "--save", "--save-interval"):
            assert flag in output

    def test_save_logs_every_sample_by_default(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        out = tmp_path / "log.csv"
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "-n", "5", "--rate", "50", "--save", str(out)
        )
        assert result.exit_code == 0, result.output
        assert "5 row(s) saved" in strip_ansi(result.output)
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 + 5
        assert "inlet_pressure [" in lines[0]
        # Saving a log is still not a measurement: no run directory appears.
        assert not (rig / "runs").exists()

    def test_save_interval_decimates_the_file_not_the_display(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        out = tmp_path / "log.csv"
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "-n", "5", "--rate", "50",
            "--save", str(out), "--save-interval", "3600",
        )
        assert result.exit_code == 0, result.output
        output = strip_ansi(result.output)
        assert "5 sample(s) previewed" in output
        assert "1 row(s) saved" in output
        assert len(out.read_text(encoding="utf-8").splitlines()) == 2

    def test_an_existing_save_file_is_refused_before_any_hardware(
        self, tmp_path, fake_nidaqmx
    ):
        rig = init_rig(tmp_path / "rig")
        out = tmp_path / "log.csv"
        out.write_text("keep me", encoding="utf-8")
        before = len(fake_nidaqmx.instances)
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "1", "--save", str(out))
        assert result.exit_code == 1
        assert "already exists" in strip_ansi(result.output)
        assert out.read_text(encoding="utf-8") == "keep me"
        assert len(fake_nidaqmx.instances) == before

    def test_a_missing_save_directory_is_refused(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "-n", "1", "--save", str(tmp_path / "no" / "log.csv")
        )
        assert result.exit_code == 1
        assert "does not exist" in strip_ansi(result.output)

    def test_save_interval_needs_save(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "1", "--save-interval", "5")
        assert result.exit_code == 1
        assert "--save" in strip_ansi(result.output)

    @pytest.mark.parametrize("bad", ["0", "-1"])
    def test_a_non_positive_save_interval_is_refused(self, tmp_path, fake_nidaqmx, bad):
        rig = init_rig(tmp_path / "rig")
        out = tmp_path / "log.csv"
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "-n", "1",
            "--save", str(out), f"--save-interval={bad}",
        )
        assert result.exit_code == 1
        assert "positive" in strip_ansi(result.output)
        assert not out.exists()

    def test_append_continues_a_previous_log(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        out = tmp_path / "log.csv"
        args = ["-s", "inlet_pressure", "-n", "2", "--rate", "50", "--save", str(out)]
        assert self.run_preview(rig, *args).exit_code == 0
        result = self.run_preview(rig, *args, "--append")
        assert result.exit_code == 0, result.output
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 + 2 + 1 + 2  # header, 2 rows, restart, 2 rows
        assert lines[3].endswith("restart")

    def test_rotation_names_the_file_after_the_day(self, tmp_path, fake_nidaqmx):
        from datetime import datetime

        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.5}
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "-n", "2", "--rate", "50",
            "--save", str(tmp_path / "log.csv"), "--save-rotate", "daily",
        )
        assert result.exit_code == 0, result.output
        today = datetime.now().astimezone().strftime("%Y-%m-%d")
        assert (tmp_path / f"log_{today}.csv").exists()
        assert not (tmp_path / "log.csv").exists()

    @pytest.mark.parametrize("flag", [["--append"], ["--save-rotate", "daily"]])
    def test_save_options_need_save(self, tmp_path, fake_nidaqmx, flag):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "1", *flag)
        assert result.exit_code == 1
        assert "--save" in strip_ansi(result.output)

    def test_bad_rotation_and_outage_values_are_refused(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        base = ["-s", "inlet_pressure", "-n", "1", "--save", str(tmp_path / "log.csv")]
        bad_rotation = self.run_preview(rig, *base, "--save-rotate", "hourly")
        assert bad_rotation.exit_code == 1 and "daily" in strip_ansi(bad_rotation.output)
        bad_outage = self.run_preview(rig, *base, "--max-outage=-1")
        assert bad_outage.exit_code == 1 and "negative" in strip_ansi(bad_outage.output)

    def test_a_dead_daq_is_retried_when_saving_and_logged(self, tmp_path, fake_nidaqmx):
        """With --save a read failure is an outage to wait out, then recorded."""
        rig = init_rig(tmp_path / "rig")
        out = tmp_path / "log.csv"
        fake_nidaqmx.voltages = {"ai0": 2.5}
        # Opens fine, every read fails: the outage runs out after its first wait.
        fake_nidaqmx.read_error = RuntimeError("usb gone")
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "--rate", "50",
            "--save", str(out), "--max-outage", "0.5",
        )
        assert result.exit_code == 1, result.output
        output = strip_ansi(result.output)
        assert "daq lost" in output and "giving up" in output
        notes = [line.rsplit(",", 1)[-1] for line in out.read_text(encoding="utf-8").splitlines()[1:]]
        assert any(n.startswith("daq lost") for n in notes)

    def test_without_save_a_dead_daq_still_ends_the_preview(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.read_error = RuntimeError("usb gone")
        result = self.run_preview(rig, "-s", "inlet_pressure", "-n", "3", "--rate", "50")
        assert result.exit_code == 1
        assert "Preview stopped" in strip_ansi(result.output)


class TestBaselineTracker:
    """The initial state: a mean over the window, not one noisy sample."""

    @staticmethod
    def sample(elapsed, **values):
        return PreviewSample(
            index=0, elapsed_s=elapsed, values=values, raw={k: v / 100 for k, v in values.items()}
        )

    def test_it_is_the_mean_of_the_window_and_excludes_the_closing_sample(self):
        tracker = BaselineTracker(window_s=5.0)
        for elapsed, value in ((0.0, 10.0), (2.0, 12.0), (4.0, 14.0)):
            tracker.add(self.sample(elapsed, p=value))
        assert not tracker.complete and tracker.values is None
        tracker.add(self.sample(5.0, p=100.0))  # first sample at the window's end
        assert tracker.complete
        assert tracker.values == {"p": 12.0}
        assert tracker.raw == {"p": pytest.approx(0.12)}
        tracker.add(self.sample(6.0, p=999.0))  # a closed window takes nothing more
        assert tracker.values == {"p": 12.0}

    def test_the_window_counts_from_the_first_sample_not_from_zero(self):
        tracker = BaselineTracker(window_s=2.0)
        tracker.add(self.sample(100.0, p=1.0))
        tracker.add(self.sample(101.5, p=3.0))
        assert not tracker.complete
        tracker.add(self.sample(102.0, p=50.0))
        assert tracker.values == {"p": 2.0} and tracker.elapsed_s == 100.0

    def test_a_signal_missing_from_some_samples_is_averaged_over_the_rest(self):
        tracker = BaselineTracker(window_s=5.0)
        tracker.add(self.sample(0.0, p=10.0, t=20.0))
        tracker.add(self.sample(1.0, p=12.0))  # probe gap
        tracker.finish()
        assert tracker.values == {"p": 11.0, "t": 20.0}

    def test_finishing_early_uses_what_there_is_and_nothing_gives_none(self):
        tracker = BaselineTracker(window_s=5.0)
        tracker.add(self.sample(0.0, p=4.0))
        tracker.finish()
        assert tracker.complete and tracker.values == {"p": 4.0}
        empty = BaselineTracker()
        empty.finish()
        assert empty.complete and empty.values is None

    def test_a_non_positive_window_is_refused(self):
        with pytest.raises(ValueError):
            BaselineTracker(window_s=0.0)


class TestBaselineConsole:
    def signals(self, *keys):
        return resolve_signals(GaspermConfig(), list(keys))

    @staticmethod
    def completed(values, raw=None):
        tracker = BaselineTracker(window_s=1.0)
        tracker.add(PreviewSample(index=0, elapsed_s=0.0, values=values, raw=raw or {}))
        tracker.finish()
        return tracker

    def test_the_header_and_line_gain_a_delta_column_per_signal(self):
        signals = self.signals("inlet_pressure", "outlet_pressure")
        header = preview_header(signals, deltas=True)
        assert "d P1 (kPa)" in header and "d P2 (kPa)" in header
        assert header.index("P1 (kPa)") < header.index("d P1 (kPa)") < header.index("P2 (kPa)")
        assert preview_header(signals) == preview_header(signals, deltas=False)
        assert "d P1" not in preview_header(signals)

    def test_delta_is_current_minus_initial_and_signed(self):
        signals = self.signals("inlet_pressure")
        tracker = self.completed({"inlet_pressure": 250.0})
        sample = PreviewSample(index=1, elapsed_s=9.0, values={"inlet_pressure": 247.5})
        line = format_preview_line(sample, signals, baseline=tracker)
        assert line.split()[-2:] == ["247.5", "-2.5"]
        up = PreviewSample(index=1, elapsed_s=9.0, values={"inlet_pressure": 251.0})
        assert format_preview_line(up, signals, baseline=tracker).split()[-1] == "+1"

    def test_it_reads_dashes_until_the_window_has_closed(self):
        signals = self.signals("inlet_pressure")
        tracker = BaselineTracker(window_s=5.0)
        sample = PreviewSample(index=0, elapsed_s=0.0, values={"inlet_pressure": 250.0})
        tracker.add(sample)
        assert format_preview_line(sample, signals, baseline=tracker).split()[-2:] == ["250", "--"]

    def test_a_probe_gap_reads_dashes_not_a_stale_number(self):
        signals = self.signals("temperature")
        tracker = self.completed({"temperature": 20.0})
        sample = PreviewSample(index=1, elapsed_s=2.0, values={}, temperature_ok=False)
        line = format_preview_line(sample, signals, baseline=tracker)
        assert line.split()[1:3] == ["--", "--"]

    def test_volts_mode_differences_the_volts(self):
        signals = self.signals("inlet_pressure")
        tracker = self.completed({"inlet_pressure": 250.0}, raw={"inlet_pressure": 2.5})
        sample = PreviewSample(
            index=1, elapsed_s=2.0, values={"inlet_pressure": 300.0}, raw={"inlet_pressure": 2.75}
        )
        line = format_preview_line(sample, signals, volts=True, baseline=tracker)
        assert line.split()[-2:] == ["2.75", "+0.25"]
        assert "d P1 (V)" in preview_header(signals, volts=True, deltas=True)

    def test_without_a_baseline_the_line_is_unchanged(self):
        signals = self.signals("inlet_pressure")
        sample = PreviewSample(index=0, elapsed_s=0.0, values={"inlet_pressure": 250.0})
        assert format_preview_line(sample, signals) == format_preview_line(
            sample, signals, baseline=None
        )


class TestRecorderBaseline:
    """``--save --baseline``: the initial state is the first data row."""

    def make(self, tmp_path, *, window_s=1.0, keys=("inlet_pressure",), interval_s=None, **kw):
        signals = resolve_signals(GaspermConfig(), list(keys))
        tracker = BaselineTracker(window_s=window_s)
        recorder = PreviewRecorder(
            tmp_path / "log.csv", signals, interval_s, baseline=tracker, **kw
        ).open()
        return recorder, tracker

    @staticmethod
    def feed(recorder, tracker, elapsed, value):
        sample = PreviewSample(
            index=0,
            elapsed_s=elapsed,
            values={"inlet_pressure": value},
            raw={"inlet_pressure": value / 100},
        )
        tracker.add(sample)  # the command's order: tracker first, then the recorder
        return recorder.offer(sample)

    @staticmethod
    def rows(recorder):
        import csv

        recorder.close()
        with open(recorder.path, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_the_initial_row_comes_first_then_the_held_rows_in_order(self, tmp_path):
        recorder, tracker = self.make(tmp_path, window_s=1.0)
        for i, value in enumerate((100.0, 102.0, 104.0)):  # t = 0, 0.5, 1.0 (closes)
            self.feed(recorder, tracker, i * 0.5, value)
        assert recorder.rows_written == 3
        self.feed(recorder, tracker, 1.5, 110.0)
        rows = self.rows(recorder)
        assert [r["note"] for r in rows] == ["initial", "", "", "", ""]
        assert [float(r["elapsed_s"]) for r in rows] == [0.0, 0.0, 0.5, 1.0, 1.5]
        # Mean of the two samples inside the window; the closing one is excluded.
        assert float(rows[0]["inlet_pressure [kPa]"]) == 101.0
        assert float(rows[0]["inlet_pressure raw [V]"]) == pytest.approx(1.01)
        assert [float(r["inlet_pressure [kPa]"]) for r in rows[1:]] == [100.0, 102.0, 104.0, 110.0]

    def test_nothing_reaches_the_file_until_the_window_closes(self, tmp_path):
        recorder, tracker = self.make(tmp_path, window_s=10.0)
        assert self.feed(recorder, tracker, 0.0, 1.0) is False
        assert recorder.rows_written == 0
        assert recorder.path.read_text(encoding="utf-8").count("\n") == 1  # header only

    def test_closing_early_still_writes_initial_then_the_held_rows(self, tmp_path):
        recorder, tracker = self.make(tmp_path, window_s=60.0)
        self.feed(recorder, tracker, 0.0, 10.0)
        self.feed(recorder, tracker, 1.0, 20.0)
        rows = self.rows(recorder)
        assert [r["note"] for r in rows] == ["initial", "", ""]
        assert float(rows[0]["inlet_pressure [kPa]"]) == 15.0
        assert recorder.rows_written == 2

    def test_a_run_with_no_samples_writes_no_initial_row(self, tmp_path):
        recorder, _ = self.make(tmp_path)
        assert self.rows(recorder) == []

    def test_an_event_during_the_window_is_ordered_after_the_initial_row(self, tmp_path):
        recorder, tracker = self.make(tmp_path, window_s=1.0)
        self.feed(recorder, tracker, 0.0, 10.0)
        recorder.note("daq lost: test", 0.4)
        self.feed(recorder, tracker, 1.2, 30.0)
        rows = self.rows(recorder)
        assert [r["note"] for r in rows] == ["initial", "", "daq lost: test", ""]

    def test_decimation_applies_to_the_held_rows_too(self, tmp_path):
        recorder, tracker = self.make(tmp_path, window_s=2.0, interval_s=1.0)
        for i in range(31):  # 3 s at 10 Hz
            self.feed(recorder, tracker, i * 0.1, float(i))
        rows = self.rows(recorder)
        assert rows[0]["note"] == "initial"
        assert [float(r["elapsed_s"]) for r in rows[1:]] == pytest.approx([0.0, 1.0, 2.0, 3.0])

    def test_the_header_is_unchanged_and_no_difference_is_ever_saved(self, tmp_path):
        recorder, tracker = self.make(tmp_path)
        self.feed(recorder, tracker, 0.0, 1.0)
        columns = recorder.columns()
        assert columns == [
            "timestamp", "elapsed_s", "inlet_pressure [kPa]", "inlet_pressure raw [V]", "note",
        ]

    def test_append_writes_this_sessions_initial_row_after_the_restart_row(self, tmp_path):
        recorder, tracker = self.make(tmp_path, window_s=1.0)
        self.feed(recorder, tracker, 0.0, 5.0)
        self.feed(recorder, tracker, 1.0, 6.0)
        recorder.close()
        again, tracker2 = self.make(tmp_path, window_s=1.0, append=True)
        self.feed(again, tracker2, 0.0, 7.0)
        rows = self.rows(again)
        assert [r["note"] for r in rows] == ["initial", "", "", "restart", "initial", ""]


class TestBaselineCommand:
    def run_preview(self, rig, *args):
        return runner.invoke(app, ["preview", "-c", str(rig), *args])

    def test_the_console_gains_delta_columns(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.0}
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "--baseline", "--baseline-window", "0.05",
            "-n", "6", "--rate", "50",
        )
        assert result.exit_code == 0, result.output
        output = strip_ansi(result.output)
        assert "d P1 (kPa)" in output
        assert "+0" in output  # a steady signal differs from its own mean by nothing
        assert list(rig.rglob("*.csv")) == []

    def test_save_puts_the_initial_state_first(self, tmp_path, fake_nidaqmx):
        import csv

        rig = init_rig(tmp_path / "rig")
        fake_nidaqmx.voltages = {"ai0": 2.0}
        out = tmp_path / "log.csv"
        result = self.run_preview(
            rig, "-s", "inlet_pressure", "--baseline", "--baseline-window", "0.05",
            "--save", str(out), "-n", "6", "--rate", "50",
        )
        assert result.exit_code == 0, result.output
        with open(out, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows[0]["note"] == "initial"
        assert all(r["note"] == "" for r in rows[1:])
        assert len(rows) == 7  # six samples and the initial state
        assert not any(c.lstrip().startswith("d ") for c in rows[0])

    def test_baseline_window_needs_baseline(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "--baseline-window", "3", "-n", "1")
        assert result.exit_code != 0
        assert "--baseline" in strip_ansi(result.output)

    def test_a_non_positive_window_is_refused(self, tmp_path, fake_nidaqmx):
        rig = init_rig(tmp_path / "rig")
        result = self.run_preview(rig, "--baseline", "--baseline-window", "0", "-n", "1")
        assert result.exit_code != 0
        assert "positive" in strip_ansi(result.output)
