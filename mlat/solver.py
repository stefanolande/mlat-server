# -*- mode: python; indent-tabs-mode: nil -*-

# Part of mlat-server: a Mode S multilateration server
# Copyright (C) 2015  Oliver Jowett <oliver@mutability.co.uk>

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""
The bit where all the magic happens: take a list of receive timestamps and
produce a position.
"""

import logging
import math

import numpy
import scipy.optimize

from mlat import geodesy, constants, profile
from mlat import config

# The core of it all. Not very big, is it?
# (Admittedly the entire least-squares solver is hidden within scipy..)

glogger = logging.getLogger("solver")


def _residuals(x_guess, pseudorange_data, altitude, altitude_error):
    """Return an array of residuals for a position guess at x_guess versus
    actual measurements pseudorange_data and altitude."""

    (*position_guess, offset) = x_guess

    res = []

    # compute pseudoranges at the current guess vs. measured pseudorange
    for receiver_position, pseudorange, error in pseudorange_data:
        pseudorange_guess = geodesy.ecef_distance(receiver_position, position_guess) - offset
        res.append((pseudorange - pseudorange_guess) / error)

    # compute altitude at the current guess vs. measured altitude
    if altitude is not None:
        _, _, altitude_guess = geodesy.ecef2llh(position_guess)
        res.append((altitude - altitude_guess) / altitude_error)

    return res


@profile.trackcpu
def solve(measurements, altitude, altitude_error, initial_guess):
    """Given a set of receive timestamps, multilaterate the position of the transmitter.

    measurements: a list of (receiver, timestamp, error) tuples. Should be sorted by timestamp.
      receiver.position should be the ECEF position of the receiver
      timestamp should be a reception time in seconds (with an arbitrary epoch)
      variance should be the estimated variance of timestamp
    altitude: the reported altitude of the transmitter in _meters_, or None
    altitude_error: the estimated error in altitude in meters, or None
    initial_guess: an ECEF position to start the solver from

    Returns None on failure, or (ecef, ecef_cov) on success, with:

    ecef: the multilaterated ECEF position of the transmitter
    ecef_cov: an estimate of the covariance matrix of ecef
    """

    if len(measurements) + (0 if altitude is None else 1) < 4:
        raise ValueError('Not enough measurements available')

    glat, glng, galt = geodesy.ecef2llh(initial_guess)
    if galt < config.MIN_ALT:
        galt = config.MIN_ALT
        initial_guess = geodesy.llh2ecef([glat, glng, galt])
    if galt > config.MAX_ALT:
        galt = config.MAX_ALT
        initial_guess = geodesy.llh2ecef([glat, glng, galt])

    base_timestamp = measurements[0][1]
    pseudorange_data = [(receiver.position,
                         (timestamp - base_timestamp) * constants.Cair,
                         math.sqrt(variance) * constants.Cair)
                        for receiver, timestamp, variance in measurements]
    x_guess = [initial_guess[0], initial_guess[1], initial_guess[2], 0.0]
    x_est, cov_x, infodict, mesg, ler = scipy.optimize.leastsq(
        _residuals,
        x_guess,
        args=(pseudorange_data, altitude, altitude_error),
        full_output=True,
        maxfev=config.SOLVER_MAXFEV)

    if ler in (1, 2, 3, 4):
        #glogger.info("solver success: {0} {1}".format(ler, mesg))

        # Solver found a result. Validate that it makes
        # some sort of physical sense.
        (*position_est, offset_est) = x_est

        if offset_est < 0 or offset_est > 500e3:
            #glogger.info("solver: bad offset: {0}".formaT(offset_est))
            # implausible range offset to closest receiver
            return None

        # disable this check for performance, shoudln't be necessary
        #for receiver, timestamp, variance in measurements:
        #    d = geodesy.ecef_distance(receiver.position, position_est)
        #    if d > 500e3:
        #        # too far from this receiver
        #        #glogger.info("solver: bad range: {0}".format(d))
        #        return None

        if cov_x is None:
            return position_est, None
        else:
            return position_est, cov_x[0:3, 0:3]

    else:
        # Solver failed
        #glogger.info("solver: failed: {0} {1}".format(ler, mesg))
        return None


class Scan:
    """Local patch: how well every place up to 450 km away, at the given altitude, fits the time
    differences. One scan gives the solver its start and finds a second solution."""

    def __init__(self, measurements, altitude):
        lat0, lon0, _ = geodesy.ecef2llh(measurements[0][0].position)
        bearing = numpy.radians(numpy.arange(0, 360, 0.5))[:, None]
        km = numpy.geomspace(1, 450, 90)[None, :]
        lat = numpy.radians(lat0 + km / 111.2 * numpy.cos(bearing))
        lon = numpy.radians(lon0 + km / 111.2 * numpy.sin(bearing) / numpy.cos(lat))
        e2 = 0.00669438     # WGS84
        n = 6378137 / numpy.sqrt(1 - e2 * numpy.sin(lat)**2)
        self.grid = ((n + altitude) * numpy.cos(lat) * numpy.cos(lon),
                     (n + altitude) * numpy.cos(lat) * numpy.sin(lon),
                     (n * (1 - e2) + altitude) * numpy.sin(lat))
        first = self._distance(measurements[0][0].position)
        self.misfit = numpy.zeros(first.shape)      # in sigmas of the time difference, the worst receiver
        for receiver, timestamp, variance in measurements[1:]:
            delta = (timestamp - measurements[0][1]) * constants.Cair
            off = abs(self._distance(receiver.position) - first - delta)
            sigma = math.sqrt(variance + measurements[0][2]) * constants.Cair
            self.misfit = numpy.maximum(self.misfit, off / sigma)

    def _distance(self, point):
        return numpy.sqrt(sum((g - x)**2 for g, x in zip(self.grid, point)))

    def best(self):
        """The place that fits best: where the solver starts. From a receiver it often stops at the wrong
        solution, or misses the true place of a distant aircraft."""
        i = numpy.argmin(self.misfit)
        return [float(g.flat[i]) for g in self.grid]

    def ambiguous(self, position, error):
        """True if a place more than 8 km and more than 4 times the error estimate from position also fits
        within 2.5 sigma: about 70 m with fresh clocks, kilometres without. Nearer places are the same long
        error zone, not a second solution."""
        far = self._distance(position) > max(8000, 4 * error)
        return bool((far & (self.misfit < 2.5)).any())
