# gas-permeability-toolkit

Gas permeability of core plugs on a lab rig built around an **NI USB-6421** DAQ
(inlet/outlet pressure, gas flow) and an **Arduino** temperature probe on USB
serial.

Two measurement methods — steady-state Darcy flow, and pulse decay for rock too
tight to measure by flow — with a full ISO/IEC Guide 98-3 uncertainty budget on
every result.

> **This file is the usage guide.** The physics, the metrology and the reasoning
> behind the defaults are in **[MANUAL.md](MANUAL.md)**.

| command | what it does |
|---|---|
| `init` | write the rig and experiment configuration — once per bench |
| `new-sample` | add a core plug — one file per plug, rig config untouched |
| `preview` | watch the raw signals — computes nothing, stores nothing |
| `collect` | acquire, detect steady state, compute permeability with its budget |
| `klinkenberg` | regress runs at different mean pressures for `k_L` and `b` |
| `summarize` | one plug's whole history — every run, the fit, and what is missing |
| `compare` | before/after a treatment, or two plugs, with a paired uncertainty |
| `reprocess` | re-derive stored runs from raw voltages under a changed config |

## Install

The project is managed with [uv](https://docs.astral.sh/uv/), and `uv.lock` is
committed — so an install resolves to exactly the versions this was tested
against, on any machine.

```bash
uv sync                   # create .venv and install; no DAQ bindings
uv sync --extra daq       # ...plus nidaqmx, for the real rig
```

`uv` fetches a suitable Python itself if you have not got one (the project needs
≥ 3.10). Then either prefix commands with `uv run`, or activate the environment
once and drop the prefix:

```bash
uv run gasperm --help

source .venv/bin/activate          # Windows: .venv\Scripts\activate
gasperm --help
```

**Every example below assumes one of those two** — either an activated `.venv`,
or a `uv run` in front.

`nidaqmx` is an extra because it also needs NI-DAQmx itself, a system-level
driver from National Instruments. Leaving it out is deliberate: the whole test
suite installs and runs on a machine that has never seen a DAQ, and so does
everything except `collect` and `preview`.

<details>
<summary>Using pip instead</summary>

```bash
pip install -e .
pip install -e ".[daq]"
```

This works, but resolves fresh rather than from `uv.lock`, so you may not get
the versions the suite was tested against.
</details>

## Quick start

The rig is configured **once**. After that a new plug is one file, and a run is
one command.

```bash
gasperm init tight-gas-rig                       # once per bench; creates the folder
cd tight-gas-rig

gasperm preview --plot                           # check the signals; measures nothing
gasperm new-sample core-041 --dir samples        # -> samples/core-041.yaml

# one collect per mean pressure -- at least three for a Klinkenberg fit
gasperm collect --sample samples/core-041.yaml --flowmeter low_range
gasperm collect --sample samples/core-041.yaml --flowmeter low_range
gasperm collect --sample samples/core-041.yaml --flowmeter high_range --stop-after-steady 120

gasperm klinkenberg --sample core-041 --plot     # k_L and b
gasperm summarize core-041                       # everything this plug has been through
```

`init` prints the exact `new-sample` and `collect` lines for the folder you
named, so the paths are never guesswork.

### Rock below ~10 µD

Steady-state flow cannot measure it — the flow is smaller than the flowmeter's
own zero offset, and the symptom is a *negative* `k_L` from runs that every
check passed. Use pulse decay, which measures no flow at all:

```bash
gasperm collect --sample samples/core-041.yaml --leak-test          # do this first
gasperm collect --sample samples/core-041.yaml --method pulse_decay
```

See [Low-permeability rock](MANUAL.md#low-permeability-rock) and
[Pulse decay](MANUAL.md#pulse-decay).

### Before and after a treatment

```bash
gasperm summarize core-041                             # notices two campaigns
gasperm compare core-041 --split 2026-06-01 --plot     # reports the change
```

## Configuration

`gasperm init <folder>` creates a folder per rig, and everything that bench
produces lives inside it:

```
tight-gas-rig/
  hardware.yaml       the bench  -- DAQ, transducer calibrations, every
                                    flowmeter wired, probe, uncertainties
  run.yaml            the run    -- operator, gas, which flowmeter, confining
                                    pressure, steady-state criteria, output
  samples/
    core-041.yaml     the rock   -- one file per core plug: id, lithology,
    core-042.yaml                   geometry, porosity, provenance
  runs/
    core-041_20260803T142530Z/    readings.csv, run_metadata.yaml, run.log
```

Three files because they change on completely different timescales: the rig on
recalibration, the run on every pressure step, the plug whenever a new one is
loaded. `examples/` holds a generated set in this layout.

Each run directory is self-describing: `readings.csv` holds every sample
**including the raw voltages**, and `run_metadata.yaml` holds a full config
snapshot plus the summary and uncertainty budget. That is what lets
`reprocess` re-derive a result under a corrected calibration without repeating
the experiment.

Every pressure-bearing field carries its **own** unit from
`Pa, kPa, MPa, bar, psi, atm`; plug dimensions likewise
(`mm | cm | m | in | ft`, defaulting to `mm` because that is what a caliper
reads); and porosity may be written either way:

```yaml
porosity_unit: '%'        # fraction | %  (aliases: v/v, pct, p.u.)
porosity: 10.4            # or 0.104 with porosity_unit: fraction
porosity_uncertainty: 0.5 # same unit -- half a percentage POINT, not half a percent
```

Nothing has to be converted by hand, and a percentage left labelled `fraction`
is refused rather than quietly measured.

## Commands

Every command takes `-c/--config-dir` to point at a rig folder from anywhere,
and `--help` for the full option list. Only the options you reach for often are
listed here.

### `init`

```bash
gasperm init <folder> [--non-interactive] [--set section.field=value] [--force]
```

Writes **only** `hardware.yaml` and `run.yaml`. Plugs come from `new-sample`,
because a sample describes one plug and a rig measures many. Interactive by
default.

### `new-sample`

```bash
gasperm new-sample core-041 --dir samples
gasperm new-sample --dir samples --from samples/core-041.yaml
```

`--from` carries over what describes the **core** — lithology, formation, well,
depth, grain density, porosity method. It never carries the id, the geometry or
the per-plug porosity: those are always asked for, because inheriting another
plug's length would put a wrong number straight into the Darcy equation.

### `preview`

```bash
gasperm preview                                  # every signal this rig defines
gasperm preview --list                           # what it can show; touches no hardware
gasperm preview -s pulse --plot                  # both pulse transducers and their dP
gasperm preview -s pulse_dp:kPa                  # just the differential the method measures
gasperm preview -s inlet_pressure:bar            # one signal, in a unit you choose
gasperm preview --volts                          # raw volts, uncalibrated
gasperm preview -s ai7 -d 30                     # an input the config says nothing about
gasperm preview -s pulse --save pulse.csv --save-interval 5   # also log a row every 5 s
gasperm preview -s pulse --save pulse.csv --save-interval 5 --save-rotate daily --append   # weeks-long log
gasperm preview -s pulse --baseline --save pulse.csv   # show change since the start; save the initial state
```

| option | |
|---|---|
| `-s, --signal NAME[:UNIT]` | repeatable; `pressure` selects a pair, `pulse` the pair plus `pulse_dp` |
| `--list` | the signal catalogue, with each channel and range |
| `--volts` | raw voltage instead of the calibrated value |
| `--plot`, `--plot-window`, `--plot-from-start` | live stacked panels |
| `--rate`, `-d/--duration`, `-n/--samples` | sampling and stop conditions |
| `--save FILE.csv` | also log the readings to a CSV; refuses an existing file |
| `--save-interval SECONDS` | seconds between rows in that file (default: every sample); display keeps running at `--rate` |
| `--save-rotate none\|daily\|weekly` | new file per day / ISO week (`pulse_2026-12-14.csv`) for logs left running |
| `--append` | continue an existing `--save` file after a restart (columns must match) |
| `--baseline` | capture the initial state (mean of the first few seconds) and show each signal's change since as a `d ...` column; with `--save` the first data row (`note = initial`) holds it. Differences are never saved |
| `--baseline-window SECONDS` | with `--baseline`: how long to average for the initial state (default 5) |
| `--max-outage SECONDS` | with `--save`: how long to keep reopening a DAQ that stopped answering (default 3600; 0 = forever) |

Computes nothing and, unless you pass `--save`, stores nothing — no permeability,
no run directory. Only the channels you name are opened, which is what lets you watch the
flowmeter a run is *not* using, or a bare `ai7`, without editing a config file.
Details: [preview](MANUAL.md#preview).

### `collect`

```bash
gasperm collect --sample samples/core-041.yaml
gasperm collect --sample samples/core-041.yaml --method pulse_decay --spacer wide:50
gasperm collect --sample samples/core-041.yaml --leak-test
```

| option | |
|---|---|
| `--sample FILE` | the plug being measured |
| `--method steady_state\|pulse_decay` | overrides `run.yaml` for this run |
| `--flowmeter NAME` | which meter, by name from `hardware.yaml` |
| `--stop-after-steady SECONDS` | end the run once steady state has held that long |
| `-d/--duration`, `-n/--samples` | other stop conditions |
| `--outlet-pressure VALUE` | supply P2 instead of reading the transducer |
| `--leak-test` | the pulse-decay pre-step: measure the *apparatus* |
| `--spacer TYPE:LENGTH` | repeatable; upstream spacers, pulse decay only |
| `--plot`, `--plot-window`, `--plot-from-start`, `--plot-panels` | live view |

On a two-screen bench, put the live window on the other monitor once in
`run.yaml` and every plot follows — `collect`, `preview`, `klinkenberg`,
`compare`:

```yaml
plot:
  monitor: 2          # 1-based; null = wherever the desktop puts it
  window: fullscreen  # normal | maximised | fullscreen
```

The result comes from the **detected steady-state window**; a run that never
settles is written in full but marked not representative, and `klinkenberg`
refuses it unless you pass `--allow-unsteady`. Exit code 2 means the run
produced no confirmed measurement.

A long run does not grow in memory: `collect` keeps the newest
`run.max_readings_in_memory` readings (default 20 000, about two hours at
10 Hz) and reads older ones back from the run's own `readings.csv` when it
summarises. `null` keeps everything.

Details: [steady state](MANUAL.md#steady-state-is-required-not-optional),
[the live plot](MANUAL.md#watching-it-live),
[long runs and memory](MANUAL.md#long-runs-and-memory),
[a supplied P2](MANUAL.md#a-supplied-downstream-pressure),
[pulse decay](MANUAL.md#pulse-decay).

### `klinkenberg`

```bash
gasperm klinkenberg --sample core-041 --plot
gasperm klinkenberg runs/core-041_2026... runs/core-041_2026...
gasperm klinkenberg --csv points.csv
```

`--sample` finds **every** run for that plug and regresses `k_g` against
`1/P_mean`; the intercept is `k_L` and `slope/intercept` is the slippage factor
`b`. Results go to `runs/klinkenberg_<plug>.yaml` and its `.png`.

It refuses three things unless told otherwise, because each mistake would
otherwise be silent: more than one plug (`--allow-mixed-samples`), mixed P2
conventions (`--allow-mixed-conditions`), and mixed methods
(`--allow-mixed-methods`). Runs that never settled are skipped with a reason;
`--allow-unsteady` includes them. Details:
[Klinkenberg](MANUAL.md#the-klinkenberg-correction).

### `summarize`

```bash
gasperm summarize                       # every plug the runs directory holds
gasperm summarize core-041              # one plug, in full
gasperm summarize core-041 -o core-041.yaml
gasperm summarize core-041 --csv core-041.csv   # a spreadsheet table
gasperm summarize --csv bench.csv               # ...every plug, in one file
```

Identity — geometry, and the porosity and bulk density exactly as the sample
file states them, unrounded and in the unit they were entered in — then every
run with its result and uncertainty, the fit across them, the
leak tests behind them — and **the gaps**: a run that never confirmed, a series
one pressure short of a fit, two meters where there should be one, a
pulse-decay campaign with no leak test. It also notices when a plug's history is
two campaigns rather than one and points at `compare --split`.

`--csv` writes the same reduction as one flat table for Excel: **one row per
run**, carrying the plug's porosity, geometry and Klinkenberg result beside that
run's `P_in`, `P_out`, `P_mean`, `dP0`, `k` and `U(k)`. Pressures and
permeabilities are in the rig's display units, named in each heading. With no
plug named, every plug goes into the one file. `-o` still writes the YAML, in
stored units, for a script to parse. Details:
[summarize](MANUAL.md#summarize-and-its-findings).

### `compare`

```bash
gasperm compare core-041 --split 2026-06-01 --plot
gasperm compare core-041 core-042
gasperm compare core-041 --split 2026-06-01 -o change.yaml \
    --label-before as-received --label-after "after 720 h H2"
```

The measurand is the **change**, not either value. Errors common to both
measurements cancel out of their ratio, so a rig reporting `U(k) = 20 %` on each
of two runs can still resolve a 5 % change between them — and every cancellation
is itemised. Exit code 2 means nothing measurable changed. Details:
[comparing two campaigns](MANUAL.md#comparing-two-campaigns).

### `reprocess`

```bash
gasperm reprocess runs/core-041_2026...                        # check it re-derives
gasperm reprocess --sample core-041 --set sample.porosity_uncertainty=0.005
gasperm reprocess --sample core-041 --set sample.length=50.4 --write
gasperm reprocess --sample core-041 --sample-file samples/core-041.yaml
gasperm reprocess --all --samples-dir samples --write          # every plug, re-measured
gasperm reprocess --sample core-041 --from-config              # after fixing hardware.yaml
gasperm reprocess --all --from-config --write                  # every plug on the bench
gasperm reprocess --all --verify -j -2                         # every core but one
```

Re-derives stored runs from their **raw voltages**, so a calibration correction
or a newly measured uncertainty does not mean repeating a fourteen-hour run. It
says which class of change you made — one that moves `k` (a correction), one
that moves only `U(k)` (a re-costing), or neither — and checks that prediction
against the arithmetic.

`--sample` takes one plug's whole campaign; **`--all`** takes every run in the
runs directory, for a rig-level correction — a transducer recalibrated, a
vessel re-measured — that applies to everything the bench recorded. Each run
still re-derives from its **own** stored snapshot, so every plug keeps its own
geometry.

A re-measured *plug* is the other direction, and comes from its sample file
rather than a `--set`: `--sample-file` replaces one run's sample section,
**`--samples-dir`** does a whole bench by matching each run to
`DIR/<plug id>.yaml`. `--samples-dir` is the one that is safe with `--all`,
because every run is looked up by the plug it recorded — a file whose `id`
disagrees with the run is refused rather than applied.

Because runs do not interact, a batch is re-derived in parallel worker
processes — one per CPU by default, which is most of an hour saved on a season's
work. `-j N` sets the count, negative counting back from the CPUs as joblib does
(`-1` all of them, `-2` all but one); `-j 1` keeps everything in this process.
Small batches stay serial, since starting a worker costs more than a short run
does.

Reports only, unless `--write`, which writes a **new** `<original>_reprocessed`
directory and never touches the original. Details:
[reprocessing](MANUAL.md#reprocessing-a-stored-run).

## Where the details are

**[MANUAL.md](MANUAL.md)** covers the reasoning, the physics and the failure
modes:

- [Steady state](MANUAL.md#steady-state-is-required-not-optional) — the detector,
  the drift criterion, stopping on a soak
- [Watching it live](MANUAL.md#watching-it-live) — panels, criterion bands, the
  two time views
- [Uncertainty](MANUAL.md#uncertainty-isoiec-guide-98-3) — the GUM budget,
  sensitivity coefficients, correlations
- [Low-permeability rock](MANUAL.md#low-permeability-rock) — why a negative `k_L`
  happens and how to size a meter
- [Pulse decay](MANUAL.md#pulse-decay) — the two models, run times, vessels,
  spacers, transducer sizing, the leak test
- [Comparing two campaigns](MANUAL.md#comparing-two-campaigns) — the paired
  uncertainty and what cancels
- [Reference](MANUAL.md#reference) — gas properties, the temperature probe, units

## Development

```bash
uv sync --extra dev              # pytest, pytest-cov, ruff
uv run pytest                    # no hardware required
uv run ruff check gasperm tests
uv run pytest tests/test_pulse_decay.py -k brace_limit    # one test
```

Dependencies are edited through `uv`, which keeps `uv.lock` in step:

```bash
uv add scipy                     # runtime dependency
uv add --optional dev mypy       # into the dev extra
uv lock --upgrade                # refresh the lock
```

`gasperm/hardware/` is the only package allowed to import `nidaqmx` or `serial`.
Everything else — the physics, the regression, the steady-state detector, the
uncertainty engine — works on plain floats, which is what lets the whole suite
run in CI with nothing plugged in.

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).
