#!/usr/bin/env python3
"""Checks for our local changes. Build the extensions first, then: python3 test/modeac_test.py"""

import os
import random
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from mlat import clocktrack, constants, geodesy, solver  # noqa: E402

SITES = ((39.30518, 8.97632, 61), (39.236184, 9.187246, 65), (39.22495, 9.10997, 51))


def test_clock():
    """The clock pair follows a noisy 35 ppm clock, and recovers at once from a gap in which it moved 3 us."""
    rng = random.Random(1)

    def receiver():
        return SimpleNamespace(clock=clocktrack.make_clock('dump1090'), num_syncs=0, num_outliers=0, bad_syncs=0,
                               last_sync=0, focus=False, incrementJumps=lambda: None)

    pair = clocktrack.ClockPairing(receiver(), receiver(), 0)
    ac = SimpleNamespace(sync_dont_use=0, sync_good=0, sync_bad=0, last_adsb_time=0)
    step = 0

    def peer(t):
        return 12e6 * (t * (1 + 35e-6) + step)

    def sync(t):
        noise = rng.gauss(0, 80e-9), rng.gauss(0, 80e-9)
        pair.update(0, 12e6 * t, peer(t) + 12e6 * noise[0], 12e6, peer(t) - peer(t - 1) + 12e6 * noise[1], t, ac)

    def error(t):
        return abs(pair.predict_peer(12e6 * t) - peer(t)) / 12e6

    for i in range(120):
        sync(100 + i / 2)
        if i > 40:
            assert error(100 + i / 2 + 0.3) < 150e-9, (i, error(100 + i / 2 + 0.3))
    step = 3e-6
    for i in range(3):
        sync(180 + i / 2)
    assert error(181.3) < 300e-9, error(181.3)


class Receiver(SimpleNamespace):
    __hash__ = object.__hash__

    def __lt__(self, other):
        return self.uid < other.uid


def test_sigma():
    """The error estimate of a time difference is the real one: message noise counts once, for good and bad pairs."""
    rng = random.Random(1)
    noise = 50e-9, 50e-9, 100e-9
    rx = [Receiver(uid=i, user=str(i), clock=clocktrack.make_clock('dump1090'), num_syncs=0, num_outliers=0,
                   bad_syncs=0, last_sync=0, focus=False, incrementJumps=lambda: None) for i in range(3)]
    ac = SimpleNamespace(sync_dont_use=0, sync_good=0, sync_bad=0, last_adsb_time=0)
    pairs = {(rx[i], rx[j]): clocktrack.ClockPairing(rx[i], rx[j], 0) for i, j in ((0, 1), (0, 2), (1, 2))}
    now = time.time()
    for step in range(100):
        t = now - 50 + step / 2
        clock = [[12e6 * (x - now + 1000 + rng.gauss(0, s)) for x in (t - 1, t)] for s in noise]
        for (a, b), pair in pairs.items():
            (a0, a1), (b0, b1) = clock[a.uid], clock[b.uid]
            pair.update(0, a1, b1, a1 - a0, b1 - b0, now, ac)
    ratios = {}
    for _ in range(400):
        stamps = {r: [(12e6 * (1000 + rng.gauss(0, s)), now)] for r, s in zip(rx, noise)}
        (component,) = clocktrack.normalize2(SimpleNamespace(clock_pairs=pairs), stamps)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            (vi, ((ti, _),)), (vj, ((tj, _),)) = component[rx[i]], component[rx[j]]
            ratios.setdefault((i, j), []).append((ti - tj) / (vi + vj) ** 0.5)
    for k, r in ratios.items():
        rms = (sum(x * x for x in r) / len(r)) ** 0.5
        assert 0.75 < rms < 1.25, (k, rms)


def test_scan():
    """The scan starts near the aircraft, and finds the true place when the solver stopped at another one."""
    receivers = [SimpleNamespace(position=geodesy.llh2ecef(s)) for s in SITES]
    altitude = 6000
    aircraft = geodesy.llh2ecef((39.60, 9.30, altitude))
    cluster = sorted(((r, geodesy.ecef_distance(r.position, aircraft) / constants.Cair, 1e-14) for r in receivers),
                     key=lambda m: m[1])
    scan = solver.Scan(cluster, altitude)
    assert geodesy.ecef_distance(scan.best(), aircraft) < 8000
    position, _ = solver.solve(cluster, altitude, 76, scan.best())
    assert geodesy.ecef_distance(position, aircraft) < 100
    assert not scan.ambiguous(position, 1000)
    assert scan.ambiguous(geodesy.llh2ecef((38.5, 8.0, altitude)), 1000)


if __name__ == '__main__':
    test_clock()
    test_sigma()
    test_scan()
    print('ok')
