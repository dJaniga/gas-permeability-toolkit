"""The loop's record of its own readings, bounded in memory.

A ``Reading`` is a ~28-field model of 1-2 KB, so a 14 h run at 10 Hz held in a
list is 0.5-1 GB and grows for as long as the run does. ``readings.csv``
already receives every sample as it is taken, so there is no need to keep a
second copy: :class:`ReadingLog` keeps a bounded **tail** of recent readings
and lets the older ones go, reading them back from the CSV if -- and only if --
the end-of-run summary asks for them.

What the loop and the summarisers actually need from the *whole* run is small
and is kept resident in compact form: the elapsed time and the differential of
every sample (16 bytes each), the first reading, the first and last usable
permeability, and a count.

Nothing is ever dropped until :meth:`ReadingLog.attach` has been told where the
CSV is. A log that was never attached -- every test, ``reprocess``, any caller
that is not ``collect`` -- therefore behaves exactly like the list it replaces.
"""

from __future__ import annotations

import csv
import logging
import math
from array import array
from bisect import bisect_left, bisect_right
from itertools import islice
from pathlib import Path
from typing import Callable, Iterator, NamedTuple, Sequence, overload

from gasperm.models import Reading
from gasperm.storage import reading_from_row

logger = logging.getLogger(__name__)

__all__ = ["ReadingLog", "SlimReading", "SlimWindow"]

#: How far a CSV row's ``elapsed_s`` may sit from the one the log remembers
#: before the two are judged to be different samples. The CSV stores four
#: decimals, so a faithful row is within 5e-5 s.
_ALIGNMENT_TOLERANCE_S = 1e-3

_NAN = float("nan")


class SlimReading(NamedTuple):
    """The handful of fields a window reduction reads, and nothing else."""

    elapsed_s: float
    mean_pressure_atm: float
    inlet_pressure_atm: float
    outlet_pressure_atm: float
    downstream_pressure_atm: float
    temperature_c: float
    temperature_age_s: float | None
    viscosity_cp: float
    permeability_darcy: float | None
    flow_cm3_s: float | None
    flow_reference_cm3_s: float | None
    flow_reference_pressure_atm: float | None


_SLIM_FIELDS = SlimReading._fields
_SLIM_COLUMN_FOR = {
    "elapsed_s": "elapsed_s",
    "mean_pressure_atm": "mean_pressure_atm",
    "inlet_pressure_atm": "inlet_pressure_atm",
    "outlet_pressure_atm": "outlet_pressure_atm",
    "downstream_pressure_atm": "downstream_pressure_atm",
    "temperature_c": "temperature_C",
    "temperature_age_s": "temperature_age_s",
    "viscosity_cp": "viscosity_cP",
    "permeability_darcy": "permeability_D",
    "flow_cm3_s": "flow_cm3_s",
    "flow_reference_cm3_s": "flow_reference_cm3_s",
    "flow_reference_pressure_atm": "flow_reference_pressure_atm",
}
#: Fields that may be ``None``; stored as NaN in a column of doubles.
_SLIM_OPTIONAL = tuple(
    i
    for i, name in enumerate(_SLIM_FIELDS)
    if name
    in (
        "temperature_age_s",
        "permeability_darcy",
        "flow_cm3_s",
        "flow_reference_cm3_s",
        "flow_reference_pressure_atm",
    )
)
_PERMEABILITY_AT = _SLIM_FIELDS.index("permeability_darcy")


class SlimWindow(Sequence[SlimReading]):
    """A window of readings held as columns of doubles rather than objects.

    A pulse-decay fit window can be the whole decay -- hundreds of thousands of
    samples. As :class:`Reading` objects that is the memory the log exists to
    avoid; as eight ``array('d')`` columns it is 64 bytes a sample. Iterating
    builds each :class:`SlimReading` on the fly, so the reductions that consume
    a window (``r.temperature_c for r in window``) are unchanged. A missing
    optional value (``temperature_age_s``, the flow columns) is stored as NaN and
    comes back as ``None``.
    """

    def __init__(self) -> None:
        self._columns = [array("d") for _ in _SLIM_FIELDS]

    def add(self, values: Sequence[float | None]) -> None:
        for column, value in zip(self._columns, values):
            column.append(_NAN if value is None else value)

    def __len__(self) -> int:
        return len(self._columns[0])

    @staticmethod
    def _restore(values: Sequence[float]) -> SlimReading:
        restored = list(values)
        for i in _SLIM_OPTIONAL:
            if math.isnan(restored[i]):
                restored[i] = None
        return SlimReading(*restored)

    def _at(self, position: int) -> SlimReading:
        return self._restore([column[position] for column in self._columns])

    def __iter__(self) -> Iterator[SlimReading]:
        for values in zip(*self._columns):
            yield self._restore(values)

    @overload
    def __getitem__(self, key: int) -> SlimReading: ...
    @overload
    def __getitem__(self, key: slice) -> list[SlimReading]: ...

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self._at(i) for i in range(*key.indices(len(self)))]
        position = key + len(self) if key < 0 else key
        if not 0 <= position < len(self):
            raise IndexError(key)
        return self._at(position)


def _slim_values(reading: Reading) -> tuple:
    return tuple(getattr(reading, name) for name in _SLIM_FIELDS)


def _csv_float(text: str | None) -> float | None:
    if text is None or text.strip() == "":
        return None
    return float(text)


class ReadingLog(Sequence[Reading]):
    """``list[Reading]``-compatible record of a run, bounded once attached.

    Positions are global: ``log[i]`` is the ``i``-th sample of the run whether
    it is still in memory or has been spilled. Only the **newest** readings are
    ever dropped from memory, and only after the CSV has been flushed, so a
    dropped row is always readable.

    Reads of the recent tail (``log[-1]``, ``len``) are O(1). Reading anything
    older goes back to ``readings.csv``; :meth:`between` locates the range from
    the resident elapsed-time column and parses only the rows inside it.
    """

    def __init__(self) -> None:
        self._tail: list[Reading] = []
        #: Readings already dropped from the tail; ``log[i]`` for ``i`` below
        #: this lives only in the CSV.
        self._spilled = 0
        self._elapsed = array("d")
        self._delta = array("d")
        self._first: Reading | None = None
        self._first_usable: Reading | None = None
        self._last_usable: Reading | None = None
        self._csv_path: Path | None = None
        self._flush: Callable[[], None] | None = None
        self._limit: int | None = None
        self._announced = False

    # -- configuration ------------------------------------------------------

    def attach(
        self, csv_path: str | Path, flush: Callable[[], None], limit: int | None
    ) -> None:
        """Let old readings go, trusting ``csv_path`` to hold them.

        Call this only when something writes **every** reading to that CSV, in
        order -- ``collect``'s ``on_reading`` does. ``flush`` is called before
        any row is dropped, so what the log forgets is on disk. ``limit`` is the
        most readings kept in memory; ``None`` keeps them all, as before.
        """
        self._csv_path = Path(csv_path)
        self._flush = flush
        self._limit = limit

    @property
    def spilled(self) -> int:
        """How many readings are no longer held in memory."""
        return self._spilled

    @property
    def in_memory(self) -> int:
        """How many readings are held as objects right now."""
        return len(self._tail)

    # -- recording ----------------------------------------------------------

    def append(self, reading: Reading) -> None:
        """Record one reading, dropping the oldest in bulk if over the limit."""
        self._tail.append(reading)
        self._elapsed.append(reading.elapsed_s)
        self._delta.append(reading.delta_pressure_atm)
        if self._first is None:
            self._first = reading
        if reading.permeability_darcy is not None:
            if self._first_usable is None:
                self._first_usable = reading
            self._last_usable = reading
        if (
            self._limit is not None
            and self._csv_path is not None
            and len(self._tail) > self._limit
        ):
            self._spill()

    def _spill(self) -> None:
        # The newest ``limit // 2`` stay; the oldest go in one slice, which is
        # amortised O(1) per append and keeps the tail contiguous.
        assert self._limit is not None and self._flush is not None
        self._flush()
        drop = len(self._tail) - max(self._limit // 2, 1)
        del self._tail[:drop]
        self._spilled += drop
        if not self._announced:
            self._announced = True
            logger.info(
                "Keeping the last %d readings in memory; older ones are read back "
                "from %s when needed.",
                self._limit,
                self._csv_path,
            )

    # -- what stays resident for the whole run ------------------------------

    @property
    def elapsed(self) -> array:
        """Elapsed seconds of every reading, exact (not CSV-rounded)."""
        return self._elapsed

    @property
    def deltas(self) -> array:
        """``P1 - P2`` (atm) of every reading, exact."""
        return self._delta

    @property
    def first(self) -> Reading | None:
        return self._first

    @property
    def first_usable(self) -> Reading | None:
        """The first reading that produced a permeability."""
        return self._first_usable

    @property
    def last_usable(self) -> Reading | None:
        """The latest reading that produced a permeability."""
        return self._last_usable

    # -- reading back -------------------------------------------------------

    def __len__(self) -> int:
        return len(self._elapsed)

    def __bool__(self) -> bool:
        return bool(self._elapsed)

    def _csv_rows(self, start: int, stop: int) -> Iterator[tuple[list[str], list[str]]]:
        """``(header, row)`` for global positions ``[start, stop)`` of the CSV."""
        if self._csv_path is None or self._flush is None:
            raise RuntimeError("Readings were dropped but no CSV is attached to read them from.")
        self._flush()
        with self._csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            taken = start
            for row in islice(reader, start, stop):
                self._check_aligned(header, row, taken)
                yield header, row
                taken += 1
        if taken < stop:
            raise RuntimeError(
                f"{self._csv_path} holds fewer rows than the {stop} readings taken; "
                "it can no longer stand in for the readings that were dropped."
            )

    def _check_aligned(self, header: list[str], row: list[str], position: int) -> None:
        """Refuse a CSV that no longer lines up with the log.

        A row the writer failed to write would shift every later position by
        one and silently summarise the wrong samples. The resident elapsed
        column makes the mismatch visible.
        """
        stored = float(row[header.index("elapsed_s")])
        if abs(stored - self._elapsed[position]) > _ALIGNMENT_TOLERANCE_S:
            raise RuntimeError(
                f"{self._csv_path} row {position} is at {stored} s but the reading "
                f"taken there was at {self._elapsed[position]} s; the file has lost "
                "or gained a row, so the dropped readings cannot be recovered."
            )

    def _range(self, start: int, stop: int) -> Iterator[Reading]:
        """Full readings for global positions ``[start, stop)``."""
        stop = min(stop, len(self))
        if start < self._spilled:
            for header, row in self._csv_rows(start, min(stop, self._spilled)):
                yield reading_from_row(dict(zip(header, row)))
        lo = max(start, self._spilled) - self._spilled
        hi = stop - self._spilled
        if hi > lo:
            yield from self._tail[lo:hi]

    def _slim_range(
        self, start: int, stop: int, window: SlimWindow, usable_only: bool
    ) -> None:
        stop = min(stop, len(self))
        if start < self._spilled:
            for header, row in self._csv_rows(start, min(stop, self._spilled)):
                cells = dict(zip(header, row))
                values = [_csv_float(cells[_SLIM_COLUMN_FOR[n]]) for n in _SLIM_FIELDS]
                if usable_only and values[_PERMEABILITY_AT] is None:
                    continue
                window.add(values)
        lo = max(start, self._spilled) - self._spilled
        hi = stop - self._spilled
        for reading in self._tail[lo:hi] if hi > lo else ():
            if usable_only and reading.permeability_darcy is None:
                continue
            window.add(_slim_values(reading))

    def __iter__(self) -> Iterator[Reading]:
        return self._range(0, len(self))

    @overload
    def __getitem__(self, key: int) -> Reading: ...
    @overload
    def __getitem__(self, key: slice) -> list[Reading]: ...

    def __getitem__(self, key):
        n = len(self)
        if isinstance(key, slice):
            start, stop, step = key.indices(n)
            if step == 1:
                return list(self._range(start, max(stop, start)))
            return [self[i] for i in range(start, stop, step)]
        position = key + n if key < 0 else key
        if not 0 <= position < n:
            raise IndexError(key)
        if position >= self._spilled:
            return self._tail[position - self._spilled]
        if position == 0 and self._first is not None:
            return self._first
        return next(self._range(position, position + 1))

    def between(
        self,
        start_s: float | None = None,
        end_s: float | None = None,
        *,
        slim: bool = False,
        usable_only: bool = False,
    ):
        """Readings with ``start_s <= elapsed_s <= end_s`` (``None`` = unbounded).

        Membership is decided on the **exact** resident elapsed times, so the
        same samples are chosen whether or not the run spilled. ``slim`` returns
        a :class:`SlimWindow` for windows that may span the whole run;
        ``usable_only`` keeps only readings that produced a permeability.
        """
        lo = 0 if start_s is None else bisect_left(self._elapsed, start_s)
        hi = len(self) if end_s is None else bisect_right(self._elapsed, end_s)
        if slim:
            window = SlimWindow()
            self._slim_range(lo, hi, window, usable_only)
            return window
        rows = self._range(lo, hi)
        if usable_only:
            return [r for r in rows if r.permeability_darcy is not None]
        return list(rows)

    def usable_span(
        self, start_s: float | None, end_s: float | None
    ) -> tuple[int | None, int | None, int]:
        """``(first, last, count)`` of the usable readings in a time range.

        Positions are global indices into the log. Answers "where does this
        window start and end" without building a single :class:`Reading`: the
        spilled part only checks whether the permeability cell is blank.
        """
        lo = 0 if start_s is None else bisect_left(self._elapsed, start_s)
        hi = len(self) if end_s is None else bisect_right(self._elapsed, end_s)
        first: int | None = None
        last: int | None = None
        count = 0
        if lo < self._spilled:
            permeability_at: int | None = None
            positions = range(lo, min(hi, self._spilled))
            for position, (header, row) in zip(positions, self._csv_rows(lo, min(hi, self._spilled))):
                if permeability_at is None:
                    permeability_at = header.index("permeability_D")
                if row[permeability_at].strip() == "":
                    continue
                first = position if first is None else first
                last = position
                count += 1
        for position in range(max(lo, self._spilled), hi):
            if self._tail[position - self._spilled].permeability_darcy is None:
                continue
            first = position if first is None else first
            last = position
            count += 1
        return first, last, count

    def first_at_or_after(self, elapsed_s: float) -> Reading | None:
        """The first reading at or after ``elapsed_s``, or ``None``."""
        position = bisect_left(self._elapsed, elapsed_s)
        if position >= len(self):
            return None
        return self[position]
