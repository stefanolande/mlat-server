#!/usr/bin/env python3
"""Checks for our local changes. Build the extensions first, then: python3 test/modeac_test.py"""

import os
import random
import sys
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


def test_modes_sync():
    """Without ADS-B positions at one receiver, other Mode S messages keep its clock pair in sync."""
    class Receiver(SimpleNamespace):
        __hash__ = object.__hash__

        def __lt__(self, other):
            return self.uid < other.uid

    a, b = [Receiver(uid=i, user=str(i), position=geodesy.llh2ecef(s), clock=clocktrack.make_clock('dump1090'),
                     num_syncs=0, num_outliers=0, bad_syncs=0, last_sync=0, focus=False, incrementJumps=lambda: None)
            for i, s in enumerate(SITES[:2])]
    ac = SimpleNamespace(icao=0x300000, sync_dont_use=0, sync_good=0, sync_bad=0, last_adsb_time=0, adsb_track={a: []})
    tracker = clocktrack.ClockTracker(SimpleNamespace(), SimpleNamespace(call_later=lambda *args: None))
    pair = tracker.clock_pairs[(a, b)] = clocktrack.ClockPairing(a, b, 0)

    def peer(t):    # the drift changes at 130 s
        return 12e6 * (t * (1 + 35e-6) + max(0, t - 130) * 2e-7)

    def arrivals(t):
        place = geodesy.llh2ecef((39.6 + (t - 100) * 2e-3, 9.3, 9000))
        return [geodesy.ecef_distance(r.position, place) / constants.Cair for r in (a, b)] + [place]

    for i in range(60):
        t = 100 + i / 2
        pair.update(0, 12e6 * t, peer(t), 12e6, peer(t) - peer(t - 1), t, ac)
    for i in range(300, 400):       # 20 s without a common position message
        t = 100 + i / 10
        da, db, place = arrivals(t)
        ac.adsb_track[a].append((12e6 * t, place))
        # two transmissions with the same bytes, 5 ms apart
        copies = [(r, clock(x + d), t) for x in (t, t + 5e-3) for r, clock, d in ((a, lambda v: 12e6 * v, da), (b, peer, db))]
        tracker.modes_sync(copies, ac, t + 0.9)
    assert abs(pair.predict_peer(12e6 * 140) - peer(140)) / 12e6 < 100e-9


if __name__ == '__main__':
    test_clock()
    test_modes_sync()
    test_scan()
    print('ok')
