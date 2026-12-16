"""``gasperm preview``: watch the rig's raw signals, and nothing else.

This is a **diagnostic view, not a measurement**. Nothing here computes a
permeability, opens a run directory, writes a CSV or consults CoolProp. It
reads the channels you ask for, applies their configured calibration, and
shows the result -- on the console and, with ``--plot``, on a stacked live
window. When the command ends, nothing has been stored -- unless ``--save`` was
passed, which logs the same readings to one plain CSV at an interval of its own
(:class:`PreviewRecorder`). Even then there is no run directory, no sidecar and
no derived quantity: it is the console's numbers in a file, nothing more.

That restraint is the feature. The question preview answers is "is this
transducer reading what I think it is, and how noisy is it right now" --
asked while nobody is measuring anything, often with the plug not even in the
holder. A command that also derived a permeability would have to invent a
sample, a gas and a geometry to do it, and would then write a run directory
full of numbers that describe nothing.

Three consequences of that, all deliberate:

* **No sample file is loaded.** Preview describes a rig, not an experiment, so
  it reads ``hardware.yaml`` and ``run.yaml`` (for display units and the plot
  defaults) via :func:`gasperm.config.load_bench_config` and never asks for a
  plug. You can preview a bench with no core in it.
* **Only the selected channels are opened.** ``collect`` reads a fixed set
  determined by the method; preview reads exactly what was asked for. That is
  what lets you look at the *inactive* flowmeter, or at a bare ``ai7``, without
  editing a config file.
* **Samples are not accumulated.** :class:`PreviewLoop` holds one sample at a
  time. An operator leaves a preview running for an hour while chasing a
  wiring fault, and a loop that kept every sample would grow without bound for
  no purpose -- there is no summary at the end to need them.
  The recorder keeps nothing either: each row goes straight to disk.
"""

from __future__ import annotations

import atexit
import csv
import logging
import math
import os
import time
from datetime import datetime
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from gasperm import units
from gasperm.config import GaspermConfig
from gasperm.hardware.daq import ChannelSpec, DaqError
from gasperm.shutdown import install_stop_handlers

logger = logging.getLogger(__name__)

__all__ = [
    "PreviewError",
    "SignalSource",
    "PreviewSignal",
    "PreviewSample",
    "BaselineTracker",
    "DEFAULT_BASELINE_WINDOW_S",
    "INITIAL_NOTE",
    "PreviewLoop",
    "ConsoleThrottle",
    "PreviewRecorder",
    "ROTATIONS",
    "NOTE_COLUMN",
    "rotated_path",
    "available_signals",
    "default_selection",
    "pulse_transducer_pair",
    "resolve_signals",
    "GROUPS",
    "preview_channel_specs",
    "describe_signals",
    "format_preview_line",
    "preview_header",
    "RAW_CHANNEL_RANGE_V",
    "DEFAULT_CONSOLE_INTERVAL_S",
]

#: Voltage range used for a bare ``aiN`` asked for by name -- a channel with no
#: calibration in the config, previewed purely as volts. The widest range a
#: USB-6421 analog input supports, because the point of naming an unconfigured
#: channel is to find out what is on it: a narrower guess would clip the very
#: signal being looked for and show a flat line at the rail.
RAW_CHANNEL_RANGE_V: tuple[float, float] = (-10.0, 10.0)

#: How often the console line is refreshed. The DAQ is sampled at the full
#: configured rate -- the plot and any noise judgement want that -- but ten
#: console updates a second is unreadable, so the text is throttled and the
#: rest of the samples go to the plot only.
DEFAULT_CONSOLE_INTERVAL_S: float = 0.5

#: Panel colours, cycled in selection order.
_COLORS: tuple[str, ...] = (
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:purple",
    "tab:red",
    "tab:brown",
    "tab:olive",
    "tab:cyan",
)


class PreviewError(ValueError):
    """An unknown signal, or a unit that does not belong to it."""


@dataclass(frozen=True)
class SignalSource:
    """One DAQ channel behind a signal: where it is, and how its volts convert.

    Most signals are one channel and carry these fields directly; a
    *differential* reads a second one, and this is what describes it.
    """

    channel: str
    #: The range this channel must be added to the DAQ task at.
    volts_range: tuple[float, float]
    #: Volts -> display value.
    convert: Callable[[float], float]
    #: Label for DAQ log messages; the signal's own key by default.
    role: str = ""


@dataclass(frozen=True)
class PreviewSignal:
    """One previewable quantity: where it comes from and how it is displayed.

    ``convert`` maps the source's raw value -- volts for a DAQ channel, degC
    for the probe -- to ``unit``. It is the *only* place a preview number is
    derived, and it is always the config's own calibration, never a constant
    written here.
    """

    key: str
    #: Short column heading, e.g. ``P1``.
    label: str
    #: Display unit, or ``"V"`` when this signal is being previewed raw.
    unit: str
    #: Bare DAQ channel, or ``None`` for the temperature probe.
    channel: str | None
    #: The range this channel must be added to the DAQ task at.
    volts_range: tuple[float, float] | None
    #: Raw source value -> display value.
    convert: Callable[[float], float]
    #: One line for the startup banner and ``--list``.
    detail: str
    #: ``True`` when this signal has no calibration and can only be volts.
    raw_only: bool = False
    #: A second channel *subtracted* from this one, making the signal a
    #: differential: ``convert(volts[channel]) - subtracted.convert(...)``.
    subtracted: SignalSource | None = None
    #: ``True`` when this signal exists only in its unit and has no meaningful
    #: raw value -- the mirror of ``raw_only``. See :func:`_pulse_dp_signal`.
    calibrated_only: bool = False

    @property
    def from_probe(self) -> bool:
        """Whether this signal comes from the serial probe rather than the DAQ."""
        return self.channel is None

    @property
    def is_differential(self) -> bool:
        """Whether this signal is the difference of two channels."""
        return self.subtracted is not None

    def shown_as_volts(self, *, volts: bool) -> bool:
        """Whether this signal's column shows the raw voltage in this mode.

        ``--volts`` is a request, not a guarantee: an uncalibrated channel is
        volts whether or not it was asked for, and a differential has no single
        voltage to show, so it declines.
        """
        if self.calibrated_only:
            return False
        return volts or self.raw_only

    def display_unit(self, *, volts: bool) -> str:
        """The unit this signal's column is headed with in this mode."""
        return "V" if self.shown_as_volts(volts=volts) else self.unit

    def sources(self) -> tuple[SignalSource, ...]:
        """Every DAQ channel this signal reads, in ``convert``'s order.

        Empty for the probe, which is not on the DAQ at all.
        """
        if self.channel is None:
            return ()
        primary = SignalSource(
            channel=self.channel,
            volts_range=self.volts_range or RAW_CHANNEL_RANGE_V,
            convert=self.convert,
            role=self.key,
        )
        if self.subtracted is None:
            return (primary,)
        return (primary, self.subtracted)


@dataclass(frozen=True)
class PreviewSample:
    """One pass over the selected signals.

    A plain frozen dataclass rather than a pydantic model, matching
    :class:`~gasperm.hardware.temperature.TemperatureSample`: this is transient
    display data produced at the sample rate and never stored, so per-sample
    validation would cost more than it could catch.
    """

    index: int
    elapsed_s: float
    #: Display-unit value per signal key.
    values: Mapping[str, float]
    #: Raw source value per signal key -- volts, or degC for the probe.
    raw: Mapping[str, float] = field(default_factory=dict)
    #: False when the probe had nothing to give and its column is a gap.
    temperature_ok: bool = True


#: Default length of the ``--baseline`` averaging window, in seconds.
DEFAULT_BASELINE_WINDOW_S: float = 5.0

#: ``note`` text of the row that carries the baseline in a ``--save`` file.
INITIAL_NOTE = "initial"


class BaselineTracker:
    """The *initial state* of a preview: the mean of its first few seconds.

    ``--baseline`` shows every signal's change since the start. The reference is
    a mean over ``window_s`` rather than the first sample, because a single
    reading carries its own noise into every difference that follows -- and a
    preview is exactly the tool for looking at small drifts.

    Fed one sample at a time by the command (O(1) memory: running sums, not a
    list), it becomes :attr:`complete` on the first sample at or after the end
    of the window; that sample is *not* part of the mean. A signal absent from
    a sample (the probe had nothing to give) is simply skipped in that sample.
    Display-side only: the difference is never written to the ``--save`` file --
    the file carries the baseline itself, once, as an ``initial`` row.
    """

    def __init__(self, window_s: float = DEFAULT_BASELINE_WINDOW_S) -> None:
        if window_s <= 0.0:
            raise ValueError(f"window_s must be positive, got {window_s}")
        self.window_s = window_s
        #: Elapsed time of the first sample, or ``None`` before any.
        self.elapsed_s: float | None = None
        #: Mean display value per signal key; ``None`` until complete (or if
        #: the run ended without a single sample).
        self.values: dict[str, float] | None = None
        #: Mean raw source value per signal key, likewise.
        self.raw: dict[str, float] | None = None
        #: Whether the window has closed, so ``values`` is final.
        self.complete = False
        self._sums: dict[str, list[float]] = {}
        self._raw_sums: dict[str, list[float]] = {}

    @staticmethod
    def _accumulate(sums: dict[str, list[float]], source: Mapping[str, float]) -> None:
        for key, value in source.items():
            if not math.isfinite(value):
                continue
            slot = sums.setdefault(key, [0.0, 0.0])
            slot[0] += value
            slot[1] += 1.0

    def add(self, sample: PreviewSample) -> None:
        """Take one sample into the window, or close the window if it is over."""
        if self.complete:
            return
        if self.elapsed_s is None:
            self.elapsed_s = sample.elapsed_s
        elif sample.elapsed_s - self.elapsed_s >= self.window_s:
            self.finish()
            return
        self._accumulate(self._sums, sample.values)
        self._accumulate(self._raw_sums, sample.raw)

    def finish(self) -> None:
        """Close the window with what has been collected.

        Called by :meth:`add` when the window ends, and by whoever is stopping
        early so a short run still has a baseline. With no samples there is none.
        """
        if self.complete:
            return
        self.complete = True
        if self._sums:
            self.values = {k: total / n for k, (total, n) in self._sums.items()}
            self.raw = {k: total / n for k, (total, n) in self._raw_sums.items()}


# --------------------------------------------------------------------------
# The catalogue
# --------------------------------------------------------------------------


def _range_text(low: float, high: float) -> str:
    """A voltage range an operator can read at a glance.

    ``0-5 V`` for the usual unipolar input, but a bipolar one written the same
    way comes out as ``-10-10 V``, where the separator and the sign are the
    same character and the range is unreadable.
    """
    if low < 0.0:
        return f"{low:g} to {high:+g} V"
    return f"{low:g}-{high:g} V"


def _pressure_source(
    key: str, channel: str, channel_config, atmospheric_atm: float, unit: str
) -> tuple[SignalSource, str]:
    """One calibrated transducer as a DAQ source, with its banner text.

    Absolute, not gauge, because that is the number every other part of the
    package works in -- a preview that disagreed with what ``collect`` would
    use for the same voltage would be worse than no preview at all. The banner
    says so when the transducer is a gauge type, and ``--volts`` is the better
    tool for checking a zero anyway.
    """
    from gasperm.hardware.pressure import PressureChannel

    transducer = PressureChannel.from_config(key, channel, channel_config, atmospheric_atm)
    low, high = transducer.voltage_range
    sense = "gauge +atm" if transducer.is_gauge else "absolute"
    source = SignalSource(
        channel=channel,
        volts_range=(low, high),
        convert=lambda volts: units.from_atm(transducer.volts_to_absolute_atm(volts), unit),
        role=key,
    )
    detail = (
        f"{channel}  {_range_text(low, high)} -> "
        f"{channel_config.value_min:g}-{channel_config.value_max:g} "
        f"{channel_config.unit} ({sense})"
    )
    return source, detail


def _pressure_signal(
    key: str, label: str, channel: str, channel_config, atmospheric_atm: float, unit: str
) -> PreviewSignal:
    """A calibrated transducer, shown as **absolute** pressure."""
    source, detail = _pressure_source(key, channel, channel_config, atmospheric_atm, unit)
    return PreviewSignal(
        key=key,
        label=label,
        unit=unit,
        channel=source.channel,
        volts_range=source.volts_range,
        convert=source.convert,
        detail=detail,
    )


def _pulse_dp_signal(
    upstream: SignalSource, downstream: SignalSource, unit: str
) -> PreviewSignal:
    """``dP``: the pulse differential itself, upstream minus downstream.

    This is the quantity pulse decay actually measures -- ``P1 - P2`` decaying
    towards zero -- and neither transducer panel shows it. A 100 kPa pulse
    riding on 5 MPa of pore pressure is a fraction of a percent of either
    trace, invisible on an axis scaled to the absolute pressure; on its own
    panel it is the whole height of the plot. Previewing it is how you see the
    two things that decide whether a run is worth starting: the **zero
    mismatch** between the pair, which is what
    :mod:`gasperm.pulse_decay`'s free-offset fit exists to absorb, and the
    **noise floor** on the difference, which is what the decay has to be
    resolved against.

    The subtraction is done on the two *converted absolute* pressures, so a
    gauge pair's atmospheric term cancels rather than being added twice.

    It is deliberately ``calibrated_only``. There is no wire carrying dP, and
    a difference of two voltages is a pressure only if both transducers happen
    to share a span -- which the fallback pair, a wide-range inlet against
    whatever is on the outlet, need not. Under ``--volts`` the two member
    panels still show their own voltages; this one keeps its unit.
    """
    return PreviewSignal(
        key="pulse_dp",
        label="dP",
        unit=unit,
        channel=upstream.channel,
        volts_range=upstream.volts_range,
        convert=upstream.convert,
        subtracted=downstream,
        calibrated_only=True,
        detail=(
            f"{upstream.channel} - {downstream.channel}  differential of the two "
            f"above, always in {unit} (no wire of its own to show volts for)"
        ),
    )


def _flow_signal(key: str, name: str, meter, unit: str) -> PreviewSignal:
    from gasperm.hardware.flowmeter import FlowChannel

    channel = FlowChannel.from_config(meter)
    low, high = channel.voltage_range
    return PreviewSignal(
        key=key,
        label=f"Q:{name}" if key != "flow" else "Q",
        unit=unit,
        channel=meter.channel,
        volts_range=(low, high),
        convert=lambda volts: units.flow_from_cm3_s(channel.volts_to_cm3_s(volts), unit),
        detail=(
            f"{meter.channel}  {_range_text(low, high)} -> "
            f"{meter.flow_min:g}-{meter.flow_max:g} {meter.unit}  (meter {name!r})"
        ),
    )


def _temperature_signal(config: GaspermConfig, unit: str) -> PreviewSignal:
    probe = config.hardware.temperature
    return PreviewSignal(
        key="temperature",
        label="T",
        unit=unit,
        channel=None,
        volts_range=None,
        convert=lambda celsius: units.temperature_from_kelvin(
            units.celsius_to_kelvin(celsius), unit
        ),
        detail=(
            f"{probe.port} @ {probe.baud_rate} baud  (serial probe, not the DAQ)"
        ),
    )


def _default_unit(family: str, config: GaspermConfig) -> str:
    return {
        "pressure": config.run.display_pressure_unit,
        "flow": config.run.display_flow_unit,
        "temperature": "C",
    }[family]


def _validate_unit(key: str, family: str, unit: str) -> str:
    """Check a requested unit against the family the signal belongs to."""
    try:
        if family == "pressure":
            return units.normalize_pressure_unit(unit)
        if family == "flow":
            units.flow_to_cm3_s(1.0, unit)
            return unit
        units.temperature_to_kelvin(0.0, unit)
        return unit
    except ValueError as exc:
        raise PreviewError(f"{key}: {exc}") from exc


#: Which unit family each built-in signal belongs to, so a requested unit can
#: be checked against the right set rather than against all of them.
_FAMILIES: dict[str, str] = {
    "inlet_pressure": "pressure",
    "outlet_pressure": "pressure",
    "pulse_upstream": "pressure",
    "pulse_downstream": "pressure",
    "pulse_dp": "pressure",
    "temperature": "temperature",
}


def signal_family(key: str) -> str:
    """The unit family of a signal key. Flow meters are keyed ``flow`` or ``flow.*``."""
    if key == "flow" or key.startswith("flow."):
        return "flow"
    return _FAMILIES.get(key, "voltage")


def pulse_transducer_pair(config: GaspermConfig):
    """The two transducers a pulse-decay run would read, and whether they are its own.

    Returns ``((up_channel, up_config), (down_channel, down_config), dedicated)``.

    A rig may have a **dedicated** low-range pair on their own analog inputs --
    which is what makes pulse decay work, since a 0-68.95 MPa transducer cannot
    resolve a 100 kPa pulse -- or it may not, in which case pulse decay falls
    back to the same inlet/outlet transducers steady state uses. Preview must
    resolve that the same way ``daq._pressure_channels`` does for the
    measurement, or "check the pulse sensors" would mean one thing here and a
    different thing three minutes into a fourteen-hour run.

    Unlike the measurement path this does **not** consult ``run.method``:
    checking the dedicated pair is something you do on a rig whose run.yaml
    still says ``steady_state``, and often the reason you are checking is that
    you are about to switch it.
    """
    pulse = config.hardware.pulse_transducers
    if pulse is not None:
        return (
            (pulse.upstream.channel, pulse.upstream),
            (pulse.downstream.channel, pulse.downstream),
            True,
        )
    calibration = config.hardware.pressure_calibration
    return (
        (config.hardware.daq.inlet_pressure_channel, calibration.inlet),
        (config.hardware.daq.outlet_pressure_channel, calibration.outlet),
        False,
    )


def available_signals(
    config: GaspermConfig, *, unit_overrides: Mapping[str, str] | None = None
) -> dict[str, PreviewSignal]:
    """Every signal this rig defines, in a sensible display order.

    Built entirely from the config: the steady-state pressure pair on their
    configured channels, the pulse-decay pair -- **always** offered, resolved
    exactly as a pulse-decay run would resolve it, so it names the dedicated
    transducers when the rig has them and the steady-state pair when it does
    not -- their difference ``pulse_dp``, **every** flowmeter defined rather
    than only the selected one, and the serial probe.
    """
    overrides = dict(unit_overrides or {})

    def unit_for(key: str, family: str) -> str:
        requested = overrides.get(key)
        if requested is None:
            return _default_unit(family, config)
        return _validate_unit(key, family, requested)

    hardware = config.hardware
    atmospheric_atm = config.run.atmospheric_pressure_atm
    calibration = hardware.pressure_calibration

    signals: dict[str, PreviewSignal] = {
        "inlet_pressure": _pressure_signal(
            "inlet_pressure", "P1", hardware.daq.inlet_pressure_channel,
            calibration.inlet, atmospheric_atm, unit_for("inlet_pressure", "pressure"),
        ),
        "outlet_pressure": _pressure_signal(
            "outlet_pressure", "P2", hardware.daq.outlet_pressure_channel,
            calibration.outlet, atmospheric_atm, unit_for("outlet_pressure", "pressure"),
        ),
    }

    (up_channel, up_config), (down_channel, down_config), dedicated = (
        pulse_transducer_pair(config)
    )
    # Say which it is. A pulse pair that silently turned out to be the
    # steady-state transducers is the failure this whole method exists to
    # avoid -- they cannot resolve a pulse, and the run would look fine.
    note = (
        "dedicated pulse transducer"
        if dedicated
        else "NO dedicated pulse pair -- falls back to the steady-state transducer"
    )
    for key, label, channel, channel_config in (
        ("pulse_upstream", "pP1", up_channel, up_config),
        ("pulse_downstream", "pP2", down_channel, down_config),
    ):
        signal_ = _pressure_signal(
            key, label, channel, channel_config, atmospheric_atm,
            unit_for(key, "pressure"),
        )
        signals[key] = replace(signal_, detail=f"{signal_.detail}  [{note}]")

    # dP gets its own pair of sources rather than reusing the two above,
    # because it has its own unit: `--signal pulse:bar` sets all three, but
    # `--signal pulse_dp:kPa` sets only this one, and a converter built for
    # another panel's unit would silently mislabel this one's numbers.
    dp_unit = unit_for("pulse_dp", "pressure")
    dp = _pulse_dp_signal(
        _pressure_source("pulse_upstream", up_channel, up_config, atmospheric_atm, dp_unit)[0],
        _pressure_source(
            "pulse_downstream", down_channel, down_config, atmospheric_atm, dp_unit
        )[0],
        dp_unit,
    )
    dp_note = (
        "the dedicated pulse pair"
        if dedicated
        else "NO dedicated pulse pair -- this is the steady-state differential"
    )
    signals["pulse_dp"] = replace(dp, detail=f"{dp.detail}  [{dp_note}]")

    for name, meter in hardware.flowmeters.items():
        key = f"flow.{name}"
        signals[key] = _flow_signal(key, name, meter, unit_for(key, "flow"))

    signals["temperature"] = _temperature_signal(config, unit_for("temperature", "temperature"))
    return signals


def _selected_flow_key(config: GaspermConfig) -> str | None:
    """``flow.<name>`` for the meter this rig's run.yaml selects, if any."""
    try:
        name, _ = config.hardware.resolve_flowmeter(config.run.flowmeter)
    except ValueError:
        return None
    return f"flow.{name}"


#: Signals that stand for a *set*, expanded by :func:`resolve_signals`. A
#: pulse-decay rig is checked two channels at a time -- the differential is the
#: measurement -- so naming them one at a time is busywork. ``pulse`` adds
#: ``pulse_dp``, since the difference is the quantity the method actually
#: measures and neither transducer panel shows it.
GROUPS: dict[str, tuple[str, ...]] = {
    "pulse": ("pulse_upstream", "pulse_downstream", "pulse_dp"),
    "pressure": ("inlet_pressure", "outlet_pressure"),
}


def default_selection(config: GaspermConfig) -> list[str]:
    """What ``preview`` shows when no ``--signal`` is given.

    Everything the rig is wired for, with **one** flowmeter -- the one
    ``run.yaml`` selects. Opening both by default would put a second meter's
    channel into the DAQ task on a rig that only has one physically connected,
    which fails at open time rather than showing anything.

    The pulse group -- the pair and their difference -- is included only when
    the pair is **dedicated**. On a rig without one it resolves to the
    steady-state transducers, and listing it too would draw the same two
    channels on five panels. ``--signal pulse_dp`` still works there, for a
    steady-state rig where the differential is worth watching.
    """
    available = available_signals(config)
    dedicated = pulse_transducer_pair(config)[2]
    keys = [
        key
        for key in available
        if not key.startswith("flow.")
        and (dedicated or key not in GROUPS["pulse"])
    ]
    selected_flow = _selected_flow_key(config)
    if selected_flow is not None:
        # Between the pressures and the probe, matching the console order the
        # collect table uses.
        keys.insert(keys.index("temperature"), selected_flow)
    return keys


def _raw_channel_signal(channel: str) -> PreviewSignal:
    """A bare ``aiN`` with no calibration: volts, and only volts."""
    low, high = RAW_CHANNEL_RANGE_V
    return PreviewSignal(
        key=channel,
        label=channel,
        unit="V",
        channel=channel,
        volts_range=(low, high),
        convert=lambda volts: volts,
        detail=f"{channel}  {_range_text(low, high)}  (uncalibrated -- raw volts only)",
        raw_only=True,
    )


def _looks_like_a_channel(text: str) -> bool:
    return len(text) > 2 and text[:2] == "ai" and text[2:].isdigit()


def resolve_signals(
    config: GaspermConfig, requested: Sequence[str] | None
) -> list[PreviewSignal]:
    """Turn ``--signal`` arguments into the signals to read.

    Each argument is ``KEY`` or ``KEY:UNIT``. Three conveniences, all resolved
    here so a typo fails before the DAQ is opened:

    * ``pulse`` and ``pressure`` expand to a **group** -- the two transducers a
      pulse-decay run would read plus their difference, and the steady-state
      pair, respectively.
    * ``flow`` is whichever meter ``run.yaml`` selects.
    * a bare ``aiN`` the config does not describe is an uncalibrated,
      volts-only channel.

    Raises:
        PreviewError: an unknown key, a duplicate, or a unit that does not
            belong to the signal's family. All of it before the DAQ is opened.
    """
    if not requested:
        keys, overrides = default_selection(config), {}
    else:
        keys, overrides = [], {}
        for raw in requested:
            text = raw.strip()
            if not text:
                continue
            key, _, unit = text.partition(":")
            key = key.strip()
            if key in GROUPS:
                expanded = list(GROUPS[key])
            elif key == "flow":
                resolved = _selected_flow_key(config)
                if resolved is None:
                    raise PreviewError(
                        "'flow' means the meter run.yaml selects, and this rig "
                        "defines none. Name one explicitly, e.g. --signal flow.low_range."
                    )
                expanded = [resolved]
            else:
                expanded = [key]
            keys.extend(expanded)
            if unit.strip():
                # A unit on a group applies to every member: the two halves of
                # a differential in different units would be unreadable.
                for member in expanded:
                    overrides[member] = unit.strip()

    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise PreviewError(
            "--signal repeats " + ", ".join(duplicates) + "; each signal gets one panel."
        )

    catalogue = available_signals(config, unit_overrides=overrides)
    resolved: list[PreviewSignal] = []
    for key in keys:
        if key in catalogue:
            resolved.append(catalogue[key])
            continue
        if _looks_like_a_channel(key):
            if key in overrides:
                raise PreviewError(
                    f"{key} has no calibration in hardware.yaml, so it can only be "
                    f"previewed as volts -- {overrides[key]!r} has nothing to convert from."
                )
            resolved.append(_raw_channel_signal(key))
            continue
        raise PreviewError(
            f"--signal {key!r} is not a signal on this rig. Available: "
            + ", ".join(catalogue)
            + "; the groups " + ", ".join(GROUPS) + " and flow. "
            + "Any bare channel name (ai0, ai7, ...) also works, as raw volts."
        )
    return resolved


def preview_channel_specs(signals: Iterable[PreviewSignal]) -> list[ChannelSpec]:
    """The DAQ task for a preview: exactly the selected channels, nothing else.

    Two signals may share a channel -- ``flow.low_range`` and a bare ``ai2``,
    say, or ``pulse_dp`` and the two transducers it subtracts -- and NI-DAQmx
    rejects a task that names one input twice, so the first occurrence wins and
    the second reads the same voltage.
    """
    specs: list[ChannelSpec] = []
    seen: set[str] = set()
    for signal_ in signals:
        for source in signal_.sources():
            if source.channel in seen:
                continue
            seen.add(source.channel)
            low, high = source.volts_range
            specs.append(
                ChannelSpec(source.channel, low, high, role=source.role or signal_.key)
            )
    return specs


def describe_signals(signals: Sequence[PreviewSignal], *, volts: bool) -> list[str]:
    """Banner lines: what each selected signal is and where it comes from."""
    width = max((len(s.key) for s in signals), default=0)
    lines = []
    for signal_ in signals:
        unit = signal_.display_unit(volts=volts)
        lines.append(f"  {signal_.key:<{width}}  {unit:>7}   {signal_.detail}")
    return lines


# --------------------------------------------------------------------------
# Console
# --------------------------------------------------------------------------

#: Minimum width of one signal column: enough for a value with four
#: significant figures, an exponent and a sign.
_MIN_COLUMN = 15


def _column_heading(signal_: PreviewSignal, *, volts: bool) -> str:
    return f"{signal_.label} ({signal_.display_unit(volts=volts)})"


def _column_widths(signals: Sequence[PreviewSignal], *, volts: bool) -> list[int]:
    """Per-signal column widths, computed once for both the header and the rows.

    A heading like ``Q:high_range (cm3/min)`` is wider than any value under it,
    and the signals are chosen at the command line, so the widths cannot be
    literals the way ``format_reading_line``'s are. Deriving both from this
    keeps the header sitting over its own column.
    """
    return [
        max(len(_column_heading(s, volts=volts)) + 2, _MIN_COLUMN) for s in signals
    ]


def _delta_heading(signal_: PreviewSignal, *, volts: bool) -> str:
    # ASCII on purpose: the rest of the console output is, and a cp1252 Windows
    # console cannot encode a Greek capital delta.
    return f"d {_column_heading(signal_, volts=volts)}"


def _delta_width(signal_: PreviewSignal, *, volts: bool) -> int:
    return max(len(_delta_heading(signal_, volts=volts)) + 2, _MIN_COLUMN)


def preview_header(
    signals: Sequence[PreviewSignal], *, volts: bool = False, deltas: bool = False
) -> str:
    """Header matching :func:`format_preview_line`'s columns.

    ``deltas`` adds the ``d <heading>`` column that follows each signal when the
    line is formatted with a baseline.
    """
    widths = _column_widths(signals, volts=volts)
    columns = ""
    for signal_, width in zip(signals, widths):
        columns += f"{_column_heading(signal_, volts=volts):>{width}}"
        if deltas:
            delta_width = _delta_width(signal_, volts=volts)
            columns += f"{_delta_heading(signal_, volts=volts):>{delta_width}}"
    return f"{'time':>9}{columns}"


def format_preview_line(
    sample: PreviewSample,
    signals: Sequence[PreviewSignal],
    *,
    volts: bool = False,
    baseline: BaselineTracker | None = None,
) -> str:
    """One console line: the elapsed time and one column per signal.

    With a ``baseline`` each signal is followed by its change since the initial
    state (current minus baseline, in the unit the column shows). It reads ``--``
    until the baseline window has closed, or when either side is missing.
    """
    parts = [f"{sample.elapsed_s:8.1f}s"]
    for signal_, width in zip(signals, _column_widths(signals, volts=volts)):
        as_volts = signal_.shown_as_volts(volts=volts)
        source = sample.raw if as_volts else sample.values
        value = source.get(signal_.key)
        text = "--" if value is None else f"{value:.4g}"
        parts.append(f"{text:>{width}}")
        if baseline is not None:
            reference = baseline.raw if as_volts else baseline.values
            start = None if reference is None else reference.get(signal_.key)
            delta = "--" if value is None or start is None else f"{value - start:+.4g}"
            parts.append(f"{delta:>{_delta_width(signal_, volts=volts)}}")
    line = "".join(parts)
    if not sample.temperature_ok:
        # The probe column would otherwise just look like a steady reading.
        line += "   [no probe reading]"
    return line


class ConsoleThrottle:
    """Rate-limits the console without rate-limiting the acquisition.

    Preview samples at the configured rate so the plot is smooth and the
    scatter on screen is the real scatter; the text would be unreadable at
    that rate, so it updates on its own slower clock.
    """

    def __init__(self, interval_s: float = DEFAULT_CONSOLE_INTERVAL_S) -> None:
        self.interval_s = interval_s
        self._last: float | None = None

    def due(self, now: float) -> bool:
        """Whether enough time has passed to print again. The first call is always due."""
        if self._last is not None and (now - self._last) < self.interval_s:
            return False
        self._last = now
        return True


ROTATIONS: tuple[str, ...] = ("none", "daily", "weekly")

#: Name of the last column of a ``--save`` file: empty on a data row, and the
#: text of an event (``daq lost``, ``restart``, ``rotate``) on a row that has no
#: values. Last, so the columns a script indexes by position do not move.
NOTE_COLUMN = "note"


def rotated_path(base: str | Path, rotate: str, when: datetime) -> Path:
    """The file a ``--save`` log writes to at ``when``.

    ``pulse.csv`` becomes ``pulse_2026-12-14.csv`` (daily) or ``pulse_2026-W50.csv``
    (weekly, ISO week), by the local calendar. ``none`` is the path unchanged.
    """
    base = Path(base)
    if rotate == "none":
        return base
    if rotate == "daily":
        tag = when.strftime("%Y-%m-%d")
    elif rotate == "weekly":
        iso = when.isocalendar()
        tag = f"{iso[0]}-W{iso[1]:02d}"
    else:
        raise ValueError(f"rotate must be one of {ROTATIONS}, got {rotate!r}")
    return base.with_name(f"{base.stem}_{tag}{base.suffix}")


def _local_now() -> datetime:
    return datetime.now().astimezone()


class PreviewRecorder:
    """Logs previewed samples to a CSV, at an interval independent of the DAQ's.

    The loop samples at ``--rate`` so the plot and the console see the real
    signal; a log of an hour-long check wants one row every few seconds. This
    decimates: a row is the *instantaneous* sample that falls on each slot --
    not an average, which would hide exactly the spikes a signal check exists
    to find.

    Slots are a fixed grid (``0, I, 2I, ...`` of elapsed time), and a stall that
    skips several slots yields one row, not a burst of catch-up rows.

    It is built to run for weeks, which shapes four things:

    * **Never overwrites.** A new file is created exclusively (``"x"``). With
      ``append`` an existing file is continued instead -- but only if its header
      is exactly what this preview would write, so a changed ``--signal``
      selection cannot silently put different columns under old headings. A row
      cut short by a power failure is terminated so the next row does not fuse
      with it, and a ``restart`` event row marks the seam.
    * **Durable.** Every row is flushed, and fsynced at most once a second (an
      fsync per row at 10 Hz would be the dominant cost of the whole preview). A
      power cut therefore costs about a second, not whatever the OS had cached.
    * **Rotating.** ``daily`` / ``weekly`` start a new file at each calendar
      boundary, so one locked or damaged file cannot take the whole log with it.
      ``elapsed_s`` keeps running across files.
    * **Honest about gaps.** :meth:`note` writes an event row, so a DAQ outage
      reads as one in the file rather than as a quiet stretch of nothing.

    ``elapsed_s`` is seconds since the first row of the file's timeline: for a
    fresh file that is this session's start; for an appended file it continues
    from the first row already there, so a month plots on one axis across
    restarts.

    With a ``baseline`` (``--baseline``) the file also carries the *initial
    state*, as a row whose note is ``initial`` -- same columns, no new ones, so
    ``--append`` header matching and any reader of the file are unaffected. It is
    only known once the baseline window has closed, so the rows and events that
    arrive meanwhile are held back and written *after* it: the initial row is
    the first data row, at the cost of the window's rows reaching disk up to
    ``window_s`` late. Closing early finishes the baseline from what there is. The
    difference from the baseline is a display quantity and is never written.
    """

    def __init__(
        self,
        path: str | Path,
        signals: Sequence[PreviewSignal],
        interval_s: float | None = None,
        *,
        append: bool = False,
        rotate: str = "none",
        clock: Callable[[], datetime] = _local_now,
        monotonic: Callable[[], float] = time.monotonic,
        fsync_interval_s: float = 1.0,
        baseline: BaselineTracker | None = None,
    ) -> None:
        """Args:
        path: File to create (the base name when rotating).
        signals: What is being previewed, in column order.
        interval_s: Seconds between rows; ``None`` records every sample.
        append: Continue an existing file instead of refusing it.
        rotate: ``none``, ``daily`` or ``weekly``.
        baseline: Tracker the caller feeds with every sample. When given, the
            file starts (after any ``restart`` row) with an ``initial`` row.
        clock: Wall clock; injectable so rotation can be tested.
        monotonic: Clock for fsync throttling; injectable likewise.
        fsync_interval_s: Minimum seconds between fsyncs.
        """
        if interval_s is not None and interval_s <= 0.0:
            raise ValueError(f"interval_s must be positive, got {interval_s}")
        if rotate not in ROTATIONS:
            raise ValueError(f"rotate must be one of {ROTATIONS}, got {rotate!r}")
        self.base_path = Path(path)
        self.signals = list(signals)
        self.interval_s = interval_s
        self.append = append
        self.rotate = rotate
        self.rows_written = 0
        self.notes_written = 0
        self.current_path: Path | None = None
        self._clock = clock
        self._monotonic = monotonic
        self._fsync_interval_s = fsync_interval_s
        self._last_sync: float | None = None
        self._handle = None
        self._writer = None
        self._next_due = 0.0
        self._elapsed_offset = 0.0
        self._resume_first_timestamp: datetime | None = None
        self._baseline = baseline
        #: Rows and events held back until the baseline is known:
        #: ``("sample", when, sample)`` or ``("note", when, (text, elapsed_s))``.
        self._pending: list[tuple[str, datetime, object]] = []
        self._baseline_released = baseline is None

    @property
    def path(self) -> Path:
        """The file being written now (or last written), else the base path."""
        return self.current_path or self.base_path

    @staticmethod
    def _has_raw_column(signal_: PreviewSignal) -> bool:
        """Whether a raw value adds anything to the calibrated one.

        A differential has no single raw value, an uncalibrated channel *is*
        its raw value, and the probe's raw reading is already in degC.
        """
        return not (signal_.is_differential or signal_.raw_only or signal_.from_probe)

    def columns(self) -> list[str]:
        """Header: units in every heading, so a file never needs its config."""
        names = ["timestamp", "elapsed_s"]
        for signal_ in self.signals:
            names.append(f"{signal_.key} [{signal_.unit}]")
            if self._has_raw_column(signal_):
                names.append(f"{signal_.key} raw [V]")
        names.append(NOTE_COLUMN)
        return names

    # -- files ------------------------------------------------------------

    def _inspect_existing(self, path: Path) -> tuple[datetime | None, bool]:
        """Check an existing file's header; return (first row's time, ends mid-row).

        Raises:
            PreviewError: the header is not what this preview would write.
        """
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            first = next(reader, None)
        expected = self.columns()
        if header != expected:
            raise PreviewError(
                f"{path} has different columns from this preview, so it cannot be "
                f"continued.\n  file: {', '.join(header)}\n  now:  {', '.join(expected)}\n"
                "Use the same --signal selection, or save to a new file."
            )
        first_timestamp = None
        if first:
            try:
                first_timestamp = datetime.fromisoformat(first[0])
            except ValueError:
                first_timestamp = None
        with open(path, "rb") as raw:
            raw.seek(-1, 2)
            ends_mid_row = raw.read(1) not in (b"\n", b"\r")
        return first_timestamp, ends_mid_row

    def _open_file(self, path: Path, *, allow_existing: bool) -> bool:
        """Open ``path`` for writing; ``True`` if it continues earlier content."""
        exists = path.exists()
        if exists and not allow_existing:
            raise FileExistsError(f"{path} already exists")
        resumed = exists and path.stat().st_size > 0
        ends_mid_row = False
        self._resume_first_timestamp = None
        if resumed:
            self._resume_first_timestamp, ends_mid_row = self._inspect_existing(path)
        self._handle = open(  # noqa: SIM115 - closed by close()
            path, "a" if exists else "x", newline="", encoding="utf-8"
        )
        self._writer = csv.writer(self._handle)
        if ends_mid_row:
            self._handle.write("\r\n")
        if not resumed:
            self._writer.writerow(self.columns())
        self._handle.flush()
        self.current_path = path
        return resumed

    def open(self) -> PreviewRecorder:
        """Create (or, with ``append``, continue) the file and write the header.

        Raises:
            OSError: the file exists and ``append`` was not given, or cannot be
                created.
            PreviewError: ``append`` was given but the header does not match.
        """
        now = self._clock()
        resumed = self._open_file(
            rotated_path(self.base_path, self.rotate, now), allow_existing=self.append
        )
        if resumed:
            first = self._resume_first_timestamp
            if first is not None:
                try:
                    self._elapsed_offset = max(0.0, (now - first).total_seconds())
                except TypeError:  # a naive timestamp in the file: no offset to trust
                    self._elapsed_offset = 0.0
            self._write_row(now, 0.0, "restart")
            self.notes_written += 1
            self._sync()
        atexit.register(self.close)
        return self

    def _close_file(self) -> None:
        handle, self._handle, self._writer = self._handle, None, None
        if handle is None:
            return
        try:
            handle.flush()
            os.fsync(handle.fileno())
        except OSError as exc:
            logger.warning("Could not sync %s on close: %s", self.current_path, exc)
        handle.close()

    def close(self) -> None:
        """Sync and close the file. Safe to call twice or before ``open``.

        A baseline that never completed (the run was shorter than its window) is
        finished from what it has first, so the held-back rows are still written
        and in order.
        """
        if self._handle is not None and not self._baseline_released:
            self._baseline.finish()
            self._release_pending()
        self._close_file()
        atexit.unregister(self.close)

    # -- rows -------------------------------------------------------------

    @staticmethod
    def _cell(value: float | None) -> str:
        # An empty cell, never '--' or 'nan', which would turn a numeric column
        # into text for whatever reads the file.
        if value is None or not math.isfinite(value):
            return ""
        return f"{value:.10g}"

    def _sync(self) -> None:
        os.fsync(self._handle.fileno())
        self._last_sync = self._monotonic()

    def _write_row(
        self,
        when: datetime,
        elapsed_s: float,
        note: str = "",
        sample: PreviewSample | None = None,
    ) -> None:
        cells: list[str] = []
        for signal_ in self.signals:
            value = sample.values.get(signal_.key) if sample is not None else None
            cells.append(self._cell(value))
            if self._has_raw_column(signal_):
                raw = sample.raw.get(signal_.key) if sample is not None else None
                cells.append(self._cell(raw))
        self._writer.writerow(
            [
                when.isoformat(timespec="milliseconds"),
                f"{elapsed_s + self._elapsed_offset:.3f}",
                *cells,
                note,
            ]
        )
        self._handle.flush()
        if (
            self._last_sync is None
            or self._monotonic() - self._last_sync >= self._fsync_interval_s
        ):
            self._sync()

    def _rotate_if_due(self, now: datetime, elapsed_s: float) -> None:
        if self.rotate == "none":
            return
        target = rotated_path(self.base_path, self.rotate, now)
        if target == self.current_path:
            return
        self._close_file()
        # A file that already exists for the new period (a restart, or a hand-made
        # one) is continued rather than treated as an error in the middle of a run.
        self._open_file(target, allow_existing=True)
        self._write_row(now, elapsed_s, "rotate")
        self.notes_written += 1
        self._sync()

    def offer(self, sample: PreviewSample) -> bool:
        """Write ``sample`` if it falls on a slot. Returns whether a row was written."""
        if self._writer is None or self._handle is None:
            raise RuntimeError("PreviewRecorder.open() has not been called")
        now = self._clock()
        if not self._baseline_released:
            # The caller feeds the tracker before offering, so the sample that
            # closes the window is already counted as complete here.
            self._pending.append(("sample", now, sample))
            if self._baseline.complete:
                return self._release_pending()
            return False
        return self._write_sample(now, sample)

    def _write_sample(self, now: datetime, sample: PreviewSample) -> bool:
        self._rotate_if_due(now, sample.elapsed_s)
        if self.interval_s is not None and sample.elapsed_s < self._next_due:
            return False

        self._write_row(now, sample.elapsed_s, sample=sample)
        self.rows_written += 1

        if self.interval_s is not None:
            # The next slot on the grid strictly after this sample. The epsilon
            # keeps 0.3 / 0.1 == 2.9999999999999996 from re-firing the slot.
            slot = math.floor(sample.elapsed_s / self.interval_s + 1e-9) + 1
            self._next_due = slot * self.interval_s - 1e-9 * self.interval_s
        return True

    def note(self, text: str, elapsed_s: float) -> None:
        """Write an event row (no values), so a gap in the data explains itself."""
        if self._writer is None or self._handle is None:
            raise RuntimeError("PreviewRecorder.open() has not been called")
        if not self._baseline_released:
            self._pending.append(("note", self._clock(), (text, elapsed_s)))
            return
        self._write_note(self._clock(), text, elapsed_s)

    def _write_note(self, when: datetime, text: str, elapsed_s: float) -> None:
        self._write_row(when, elapsed_s, text)
        self.notes_written += 1
        self._sync()

    def _release_pending(self) -> bool:
        """Write the ``initial`` row, then everything held back behind it.

        Returns whether the *last* held sample was written, which is what
        :meth:`offer` reports for the sample that closed the window.
        """
        self._baseline_released = True
        pending, self._pending = self._pending, []
        tracker = self._baseline
        if tracker.values is not None:
            first_sample = next((p for p in pending if p[0] == "sample"), None)
            when = first_sample[1] if first_sample else self._clock()
            initial = PreviewSample(
                index=0,
                elapsed_s=tracker.elapsed_s or 0.0,
                values=tracker.values,
                raw=tracker.raw or {},
            )
            self._write_row(when, initial.elapsed_s, INITIAL_NOTE, sample=initial)
            self.notes_written += 1
            self._sync()
        wrote = False
        for kind, when, payload in pending:
            if kind == "sample":
                wrote = self._write_sample(when, payload)
            else:
                text, elapsed_s = payload
                self._write_note(when, text, elapsed_s)
        return wrote


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------


def _volts_for(
    signal_: PreviewSignal, channel: str, voltages: Mapping[str, float]
) -> float:
    """One channel's voltage out of a DAQ read, or a clear error saying which."""
    try:
        return voltages[channel]
    except KeyError:
        # The task was built from these same signals, so this means the device
        # returned a different set than it was configured with.
        raise KeyError(
            f"no voltage for {signal_.key} on channel {channel!r}; "
            f"the DAQ task returned {sorted(voltages)}"
        ) from None


class PreviewLoop:
    """Samples the selected signals until stopped, keeping nothing.

    A sibling of :class:`~gasperm.acquisition.AcquisitionLoop` rather than
    another subclass of ``_LoopBase``: that base exists to accumulate
    ``Reading`` objects and the warnings a run summary is built from, and
    preview is *defined* by producing neither. What it does share -- pacing to
    the next slot rather than sleeping a fixed interval, so a slow sample does
    not make the whole preview drift late -- is a dozen lines, and copying them
    is cheaper than a base class that has to understand a loop with no output.
    """

    def __init__(
        self,
        signals: Sequence[PreviewSignal],
        analog_source,
        temperature_source=None,
        *,
        rate_hz: float,
        duration_s: float | None = None,
        max_samples: int | None = None,
        on_sample: Callable[[PreviewSample], None] | None = None,
        reopen: Callable[[], object] | None = None,
        max_outage_s: float | None = None,
        on_event: Callable[[str, float], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Args:
        signals: What to read, in display order.
        analog_source: An ``AnalogInputSource``, or ``None`` when nothing
            selected comes from the DAQ.
        temperature_source: A ``TemperatureSource``, or ``None`` when the probe
            was not selected.
        rate_hz: Sampling rate.
        duration_s: Stop after this long. ``None`` runs until interrupted.
        max_samples: Stop after this many samples.
        on_sample: Called with each sample; exceptions in it are logged, never
            propagated -- a display fault must not end the preview.
        reopen: Builds a fresh, open analog source. When given, a failed DAQ
            read is an *outage* to wait out -- the source is closed and reopened
            with backoff -- instead of the end of the run. ``None`` keeps the
            old behaviour: the first ``DaqError`` propagates.
        max_outage_s: Give up (re-raise the last ``DaqError``) once an outage has
            lasted this long. ``None`` never gives up.
        on_event: Called with ``(text, elapsed_s)`` when the DAQ is lost and
            restored; failures in it are logged, never propagated.
        """
        if rate_hz <= 0.0:
            raise ValueError(f"rate_hz must be positive, got {rate_hz}")
        if max_outage_s is not None and max_outage_s <= 0.0:
            raise ValueError(f"max_outage_s must be positive, got {max_outage_s}")
        self.signals = list(signals)
        self.analog_source = analog_source
        self.temperature_source = temperature_source
        self.rate_hz = rate_hz
        self.duration_s = duration_s
        self.max_samples = max_samples
        self.on_sample = on_sample
        self.reopen = reopen
        self.max_outage_s = max_outage_s
        self.on_event = on_event
        self._clock = clock
        self._sleep = sleep

        self.sample_count = 0
        #: The most recent sample, and the only one held. See the module docstring.
        self.latest: PreviewSample | None = None
        self._stop_requested = False
        self._stop_reason = ""

    # -- control ----------------------------------------------------------

    def request_stop(self, reason: str = "requested") -> None:
        """Ask the loop to finish after the current sample."""
        self._stop_requested = True
        self._stop_reason = reason

    @property
    def stop_reason(self) -> str:
        """Why the loop ended."""
        return self._stop_reason

    # -- sampling ---------------------------------------------------------

    def sample_once(self, index: int, elapsed_s: float) -> PreviewSample:
        """Read every source once and convert. No state is kept but ``latest``."""
        voltages: dict[str, float] = {}
        if self.analog_source is not None:
            voltages = self.analog_source.read()

        celsius: float | None = None
        if self.temperature_source is not None:
            celsius = self.temperature_source.latest().temperature_c

        values: dict[str, float] = {}
        raw: dict[str, float] = {}
        for signal_ in self.signals:
            if signal_.from_probe:
                if celsius is None:
                    continue
                raw[signal_.key] = celsius
                values[signal_.key] = signal_.convert(celsius)
                continue
            volts = _volts_for(signal_, signal_.channel, voltages)
            if signal_.subtracted is not None:
                other = signal_.subtracted
                # Both halves are converted to the display unit first and then
                # subtracted, so a gauge pair's atmospheric term cancels
                # instead of being counted twice. There is no single raw value
                # for a difference, so it gets no `raw` entry -- see
                # PreviewSignal.calibrated_only.
                values[signal_.key] = signal_.convert(volts) - other.convert(
                    _volts_for(signal_, other.channel, voltages)
                )
                continue
            raw[signal_.key] = volts
            values[signal_.key] = signal_.convert(volts)

        sample = PreviewSample(
            index=index,
            elapsed_s=elapsed_s,
            values=values,
            raw=raw,
            temperature_ok=self.temperature_source is None or celsius is not None,
        )
        self.latest = sample
        self.sample_count = index + 1
        return sample

    def run(self, *, install_signal_handler: bool = True) -> int:
        """Sample until stopped. Returns how many samples were taken."""
        interval_s = 1.0 / self.rate_hz
        restore_handlers = None
        if install_signal_handler:
            restore_handlers = install_stop_handlers(self._on_stop_signal)

        start = self._clock()
        # Where the sampling grid is anchored. Separate from `start`, which is
        # what `elapsed` counts from: after an outage the grid moves to "now" so
        # the loop does not sprint through every slot it missed, while `elapsed`
        # keeps telling the truth.
        pace_origin = start
        index = 0
        try:
            while not self._stop_requested:
                if self.max_samples is not None and index >= self.max_samples:
                    self._stop_reason = f"reached {self.max_samples} samples"
                    break
                target = pace_origin + index * interval_s
                elapsed = self._clock() - start
                if self.duration_s is not None and elapsed >= self.duration_s:
                    self._stop_reason = f"reached {self.duration_s:g} s"
                    break

                try:
                    sample = self.sample_once(index, elapsed)
                except DaqError as exc:
                    if self.reopen is None:
                        raise
                    # Resumes, or returns with a stop/duration to be noticed above.
                    if self._recover(exc, start):
                        pace_origin = self._clock() - index * interval_s
                    continue
                self._emit(sample)
                index += 1

                remaining = (target + interval_s) - self._clock()
                if remaining > 0:
                    self._sleep(remaining)
        finally:
            if restore_handlers is not None:
                restore_handlers()
            self.close()
        return self.sample_count

    # -- outage recovery --------------------------------------------------

    #: Longest wait between attempts to reopen the DAQ.
    MAX_BACKOFF_S = 30.0

    def _recover(self, first_error: DaqError, start: float) -> bool:
        """Wait out a DAQ outage. ``True`` when sampling can resume.

        Returns ``False`` when a stop was requested or the duration ran out
        while waiting; the caller's loop then ends on its own checks. Raises the
        last ``DaqError`` once ``max_outage_s`` is exceeded.
        """
        lost_at = self._clock()
        self._event(f"daq lost: {_first_line(first_error)}", lost_at - start)
        self._close_analog()
        last: DaqError = first_error
        delay = 1.0
        while not self._stop_requested:
            now = self._clock()
            if self.duration_s is not None and now - start >= self.duration_s:
                return False
            if self.max_outage_s is not None and now - lost_at >= self.max_outage_s:
                self._event(
                    f"daq not recovered after {now - lost_at:.0f} s; giving up", now - start
                )
                raise last
            self._interruptible_sleep(delay)
            delay = min(delay * 2.0, self.MAX_BACKOFF_S)
            if self._stop_requested:
                break
            source = None
            try:
                source = self.reopen()
                # A task can open and still be unreadable; prove it before resuming.
                source.read()
            except DaqError as exc:
                last = exc
                if source is not None:
                    try:
                        source.close()
                    except Exception as close_exc:  # noqa: BLE001
                        logger.warning("Error closing a failed DAQ task: %s", close_exc)
                continue
            self.analog_source = source
            now = self._clock()
            self._event(f"daq restored after {now - lost_at:.0f} s", now - start)
            return True
        return False

    def _close_analog(self) -> None:
        source, self.analog_source = self.analog_source, None
        if source is None:
            return
        try:
            source.close()
        except Exception as exc:  # noqa: BLE001 - it is already failing
            logger.warning("Error closing the failed analog source: %s", exc)

    def _interruptible_sleep(self, seconds: float) -> None:
        """Sleep in short slices so a stop request is honoured within half a second."""
        remaining = seconds
        while remaining > 0 and not self._stop_requested:
            step = min(0.5, remaining)
            self._sleep(step)
            remaining -= step

    def _event(self, text: str, elapsed_s: float) -> None:
        logger.warning("%s", text)
        if self.on_event is None:
            return
        try:
            self.on_event(text, elapsed_s)
        except Exception as exc:  # noqa: BLE001 - reporting must never kill the loop
            logger.warning("Preview event handler failed: %s", exc)

    def _on_stop_signal(self, signum, frame) -> None:  # noqa: ANN001, ARG002
        self.request_stop("interrupted")

    def _emit(self, sample: PreviewSample) -> None:
        if self.on_sample is None:
            return
        try:
            self.on_sample(sample)
        except Exception as exc:  # noqa: BLE001 - display must never kill the loop
            logger.warning("Preview handler failed at sample %d: %s", sample.index, exc)

    def close(self) -> None:
        """Close both sources, reporting but not re-raising failures."""
        for name, source in (
            ("temperature source", self.temperature_source),
            ("analog source", self.analog_source),
        ):
            if source is None:
                continue
            try:
                source.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing the %s: %s", name, exc)


def _first_line(exc: BaseException, limit: int = 200) -> str:
    """An exception's message squeezed onto one short line, for an event row."""
    lines = str(exc).splitlines()
    return (lines[0] if lines else type(exc).__name__)[:limit]


def preview_color(index: int) -> str:
    """Trace colour for the ``index``-th selected signal."""
    return _COLORS[index % len(_COLORS)]
