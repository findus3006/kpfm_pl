"""Reference writers of synthetic PTU files for the tests (not a test module).

Small record encoders that follow PicoQuant's ``Read_PTU.py`` (bit layouts,
overflow records, markers, sync events), so the vectorised decoders of
:mod:`kpfm_pl.ptu` are checked against known events.
"""

import struct
from pathlib import Path

import numpy as np

from kpfm_pl.ptu import _TAG_TYPES

PICOHARP_T3, PICOHARP_T2 = 0x00010303, 0x00010203
HYDRA1_T3, HYDRA1_T2 = 0x00010304, 0x00010204
GENERIC_T3, GENERIC_T2 = 0x00010307, 0x00010207

T2_WRAP = {("picoharp", 1): 210698240, ("generic", 1): 33552000, ("generic", 2): 33554432}
T3_WRAP = {"picoharp": 65536, "generic": 1024}


# ------------------------------------------------------------------ encoders
def _tag(name: str, typ: str, value: bytes = b"\x00" * 8, idx: int = -1) -> bytes:
    return name.encode().ljust(32, b"\x00") + struct.pack("<ii", idx, _TAG_TYPES[typ]) + value


def write_ptu(path: Path, records: np.ndarray, *, record_type: int | None,
              global_resolution: float, resolution: float | None = None,
              acquisition_ms: int = 1000, sync_rate: int | None = None,
              declared: int | None = None,
              int_tags: dict[tuple[str, int], int] | None = None) -> Path:
    """Write a minimal PTU file holding ``records`` (uint32).

    ``int_tags`` adds integer tags ``{(name, index): value}`` (index -1 for
    none), e.g. ``{("HWInpChan_Offset", 1): -14300}``.
    """
    records = np.asarray(records, dtype="<u4")
    n = len(records) if declared is None else declared
    data = b"PQTTTR\x00\x00" + b"1.0.00\x00\x00"
    data += _tag("TTResult_NumberOfRecords", "Int8", struct.pack("<q", n))
    data += _tag("MeasDesc_GlobalResolution", "Float8", struct.pack("<d", global_resolution))
    if resolution is not None:
        data += _tag("MeasDesc_Resolution", "Float8", struct.pack("<d", resolution))
    data += _tag("MeasDesc_AcquisitionTime", "Int8", struct.pack("<q", acquisition_ms))
    if record_type is not None:
        data += _tag("TTResultFormat_TTTRRecType", "Int8", struct.pack("<q", record_type))
    if sync_rate is not None:
        data += _tag("TTResult_SyncRate", "Int8", struct.pack("<q", sync_rate))
    for (name, idx), value in (int_tags or {}).items():
        data += _tag(name, "Int8", struct.pack("<q", value), idx)
    data += _tag("Header_End", "Empty8")
    path.write_bytes(data + records.tobytes())
    return path


def encode_t2(events, layout: str, version: int = 2) -> np.ndarray:
    """Encode time-sorted ``(tick, kind, value)`` events as T2 records.

    ``kind`` is ``"photon"`` (``value`` = detector, 1-based), ``"sync"`` or
    ``"marker"`` (``value`` = marker bits). Overflow records are inserted
    where the time tag wraps (a counted one for the generic V2 layout).
    """
    wrap = T2_WRAP[(layout, 1 if layout == "picoharp" else version)]
    out, overflows = [], 0
    for tick, kind, value in events:
        missing = int(tick) // wrap - overflows
        if missing > 0:
            if layout == "picoharp":
                out += [0xF0000000] * missing
            elif version == 1:
                out += [(1 << 31) | (0x3F << 25)] * missing
            else:
                out.append((1 << 31) | (0x3F << 25) | missing)
            overflows += missing
        t = int(tick) - overflows * wrap
        if layout == "picoharp":
            if kind == "photon":
                out.append(((value - 1) << 28) | t)
            elif kind == "marker":
                out.append((0xF << 28) | (t & ~0xF) | value)
            else:
                raise ValueError("the PicoHarp 300 records no sync events in T2")
        elif kind == "photon":
            out.append(((value - 1) << 25) | t)
        elif kind == "sync":
            out.append((1 << 31) | t)
        else:
            out.append((1 << 31) | (value << 25) | t)
    return np.array(out, dtype="<u4")


def encode_t3(events, layout: str, version: int = 2) -> np.ndarray:
    """Encode sync-sorted ``(nsync, kind, value, dtime)`` events as T3 records."""
    wrap = T3_WRAP[layout]
    out, overflows = [], 0
    for nsync, kind, value, dtime in events:
        missing = int(nsync) // wrap - overflows
        if missing > 0:
            if layout == "picoharp":
                out += [0xF0000000] * missing
            elif version == 1:
                out += [(1 << 31) | (0x3F << 25)] * missing
            else:
                out.append((1 << 31) | (0x3F << 25) | missing)
            overflows += missing
        n = int(nsync) - overflows * wrap
        if layout == "picoharp":
            if kind == "photon":
                out.append((value << 28) | (dtime << 16) | n)
            else:
                out.append((0xF << 28) | (value << 16) | n)
        elif kind == "photon":
            out.append(((value - 1) << 25) | (dtime << 10) | n)
        else:
            out.append((1 << 31) | (value << 25) | n)
    return np.array(out, dtype="<u4")


def decay_events(rng, *, period=20000, n_pulses=40000, n_photons=30000, tau=600.0,
                 rise=2000, divider=1, first_pulse=0):
    """Laser pulses every ``period`` ticks and photons decaying with ``tau`` ticks.

    Every ``divider``-th pulse from ``first_pulse`` on is recorded as a sync
    event. Returns ``(events, photons)`` with ``photons`` the sorted array
    ``(tick, detector, delay after the pulse)``.
    """
    pulse = rng.integers(0, n_pulses, n_photons)
    delay = (rise + rng.exponential(tau, n_photons).astype(np.int64)) % period
    tick = pulse * period + delay
    detector = rng.integers(1, 3, n_photons)
    order = np.argsort(tick, kind="stable")
    photons = np.column_stack((tick[order], detector[order], delay[order]))
    sync = [(int(k) * period, "sync", 0) for k in range(first_pulse, n_pulses, divider)]
    events = sync + [(int(t), "photon", int(d)) for t, d, _ in photons]
    # sync events first at equal times, as the hardware would report them
    events.sort(key=lambda event: (event[0], event[1] != "sync"))
    return events, photons


def antibunching_events(rng, *, period=10000, n_pulses=200000, brightness=0.05,
                        single=True, tau=500.0, rise=1000, background=0.0, sync=True,
                        dark_pulses=None):
    """Pulsed light on a 50/50 beam splitter with two detectors (channels 1 and 2).

    Every laser pulse (every ``period`` ticks) yields photons ``tau`` ticks
    (exponential) after ``rise``: with ``single`` a single-photon emitter (at
    most one photon per pulse, with probability ``brightness``), otherwise
    Poisson light with mean ``brightness`` photons per pulse. Each photon goes
    to detector 1 or 2 at random. ``background`` adds uncorrelated counts per
    pulse and detector. Pulses in ``dark_pulses`` (a boolean mask, e.g. a
    blinking off state) emit nothing. With ``sync`` every pulse is recorded
    as a sync event. Returns ``(events, ticks)`` with ``ticks`` = ``{1: ..., 2: ...}``.
    """
    if single:
        n = (rng.random(n_pulses) < brightness).astype(np.int64)
    else:
        n = rng.poisson(brightness, n_pulses)
    if dark_pulses is not None:
        n[np.asarray(dark_pulses, dtype=bool)] = 0
    pulse = np.repeat(np.arange(n_pulses), n)
    tick = pulse * period + rise + rng.exponential(tau, pulse.size).astype(np.int64)
    detector = rng.integers(1, 3, pulse.size)
    if background:
        n_bg = rng.poisson(background * n_pulses * 2)
        tick = np.concatenate((tick, rng.integers(0, n_pulses * period, n_bg)))
        detector = np.concatenate((detector, rng.integers(1, 3, n_bg)))
    order = np.argsort(tick, kind="stable")
    tick, detector = tick[order], detector[order]
    # two photons cannot share a time tag on one detector (dead time)
    keep = np.ones(tick.size, dtype=bool)
    for d in (1, 2):
        idx = np.flatnonzero(detector == d)
        keep[idx[1:][np.diff(tick[idx]) == 0]] = False
    tick, detector = tick[keep], detector[keep]
    events = [(int(t), "photon", int(d)) for t, d in zip(tick, detector)]
    if sync:
        events += [(int(k) * period, "sync", 0) for k in range(n_pulses)]
        events.sort(key=lambda event: (event[0], event[1] != "sync"))
    return events, {d: tick[detector == d] for d in (1, 2)}


def cascade_events(rng, *, period=10000, n_pulses=400000, p_x=0.2, p_xx=0.5, tau_x=1500.0,
                   tau_xx=50.0, rise=1000, irf=10.0):
    """A quantum dot with a biexciton cascade on a 50/50 beam splitter (detectors 1, 2).

    A laser pulse (every ``period`` ticks) excites the dot with probability
    ``p_x``; of those, a share ``p_xx`` holds a biexciton that first emits a
    fast photon (``tau_xx`` ticks after ``rise``) and then the exciton photon
    (``tau_x`` later). Otherwise only the exciton emits (``tau_x`` after
    ``rise``). Photons arrive with a Gaussian jitter ``irf`` and go to either
    detector at random. Returns ``{1: ticks, 2: ticks}`` (sorted, one photon per
    tick and detector), e.g. for :func:`t3_photon_events`.
    """
    excited = np.flatnonzero(rng.random(n_pulses) < p_x)
    biexciton = rng.random(excited.size) < p_xx
    start = excited * period + rise
    xx = start[biexciton] + rng.exponential(tau_xx, int(biexciton.sum()))
    x = np.where(biexciton, 0.0, start.astype(float))
    x[biexciton] = xx
    x = x + rng.exponential(tau_x, excited.size)
    tick = np.concatenate((xx, x))
    tick = np.floor(tick + rng.normal(0.0, irf, tick.size)).astype(np.int64)
    detector = rng.integers(1, 3, tick.size)
    order = np.argsort(tick, kind="stable")
    tick, detector = tick[order], detector[order]
    ticks = {}
    for d in (1, 2):
        t = tick[detector == d]
        ticks[d] = t[np.concatenate(([True], np.diff(t) > 0))]
    return ticks


def t3_photon_events(ticks, period):
    """T3 events ``(nsync, "photon", detector, dtime)`` of photons given as time tags.

    ``ticks`` maps detector -> arrival times in units of the delay resolution
    (as returned by :func:`antibunching_events`); the laser pulses come every
    ``period`` of these units, so each photon is stored as its pulse number
    and its delay after that pulse, as a T3 measurement records it.
    """
    events = [(int(t) // period, "photon", int(d), int(t) % period)
              for d, times in ticks.items() for t in times]
    events.sort(key=lambda event: (event[0], event[3]))
    return events


def delayed_decays(rng, *, period=20000, n_pulses=400000, n_photons=80000, tau=4000.0,
                   rise=4000, irf=60.0, delays=None, background=0.2, share=None):
    """Decays seen by detectors 1 and 2 with a fixed delay each (cables, trigger edges).

    Every photon belongs to a random laser pulse (every ``period`` units)
    and arrives ``rise + delays[detector]`` units after it, plus a Gaussian
    jitter of width ``irf`` and an exponential delay ``tau``; a fraction
    ``background`` is uniform. A photon pushed past the end of the period
    belongs to the next pulse. ``irf`` may be a ``{detector: width}`` dict
    (detectors with different timing jitter), and ``share`` the probability
    of a photon going to detector 1 (default: 50/50). Returns sync-sorted T3 events
    ``(nsync, "photon", detector, dtime)`` and the array of photons
    ``(absolute time in units, detector)``.
    """
    delays = {1: 0, 2: 0} if delays is None else delays
    if share is None:
        detector = rng.integers(1, 3, n_photons)
    else:
        detector = np.where(rng.random(n_photons) < share, 1, 2)
    offset = np.array([delays.get(int(d), 0) for d in detector], dtype=float)
    if isinstance(irf, dict):
        jitter = np.array([irf[int(d)] for d in detector], dtype=float)
    else:
        jitter = irf
    n_bg = int(background * n_photons)
    t = (rng.integers(0, n_pulses, n_photons) * period + rise + offset
         + rng.normal(0.0, 1.0, n_photons) * jitter + rng.exponential(tau, n_photons))
    t[:n_bg] = rng.uniform(0, n_pulses * period, n_bg)
    t = np.floor(t).astype(np.int64)
    inside = t >= 0
    t, detector = t[inside], detector[inside]
    order = np.argsort(t, kind="stable")
    t, detector = t[order], detector[order]
    events = [(int(x) // period, "photon", int(d), int(x) % period) for x, d in zip(t, detector)]
    return events, np.column_stack((t, detector))


def bright_then_dark_t3(path: Path, rng, *, bright_s=6.0, total_s=20.0, rate=2000.0,
                        dark_rate=2.0, period=1e-7, resolution=1e-10,
                        markers=(1.0, 5.9)) -> Path:
    """PicoHarp 300 T3 file: emission for ``bright_s``, then dark counts only.

    Two detectors, markers (bits 4) at the ``markers`` times, the acquisition
    time and a "stop after" tag set to ``total_s``.
    """
    n_bright = rng.poisson(rate * bright_s)
    n_dark = rng.poisson(dark_rate * total_s)
    times = np.concatenate((rng.uniform(0, bright_s, n_bright),
                            rng.uniform(0, total_s, n_dark)))
    sync = np.sort((times / period).astype(np.int64))
    events = [(int(s), "photon", int(rng.integers(1, 3)), int(rng.integers(0, 900)))
              for s in sync]
    events += [(int(t / period), "marker", 4, 0) for t in markers]
    events.sort(key=lambda event: event[0])
    ms = int(round(total_s * 1e3))
    return write_ptu(path, encode_t3(events, "picoharp"), record_type=PICOHARP_T3,
                     global_resolution=period, resolution=resolution, acquisition_ms=ms,
                     int_tags={("TTResult_StopAfter", -1): ms})
