"""Precision schedules contain no device, operator, or backend knowledge."""

from .models import PRECISIONS


def _precision(value):
    if not isinstance(value, str) or value not in PRECISIONS:
        raise ValueError(f"unknown precision: {value!r}")
    return value


def _iteration(value, *, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        domain = "positive" if positive else "nonnegative"
        raise ValueError(f"iterations must be a {domain} integer")
    return value


class FixedPolicy:
    """Use one mode for every formal iteration."""

    def __init__(self, precision):
        self._initial = _precision(precision)

    @property
    def initial_precision(self):
        return self._initial

    @property
    def required_precisions(self):
        return (self._initial,)

    def precision_after(self, iterations):
        _iteration(iterations)
        return self._initial


class FixedSwitchPolicy:
    """A switch after k completed steps first affects step k + 1.

    Copy the validated schedule so later edits to a configuration dictionary
    cannot silently change an experiment already in progress.
    """

    def __init__(self, start_precision, switches):
        self._initial = _precision(start_precision)
        if not isinstance(switches, list):
            raise ValueError("switches must be a list of dictionaries")
        schedule = []
        previous_iteration, previous_precision = 0, self._initial
        for switch in switches:
            if not isinstance(switch, dict) or set(switch) != {
                "after_iterations", "precision"
            }:
                raise ValueError("each switch requires only after_iterations and precision")
            iteration = _iteration(switch["after_iterations"], positive=True)
            precision = _precision(switch["precision"])
            if iteration <= previous_iteration:
                raise ValueError("switch iterations must be strictly increasing")
            if precision == previous_precision:
                raise ValueError("a switch must change precision")
            schedule.append((iteration, precision))
            previous_iteration, previous_precision = iteration, precision
        self._schedule = tuple(schedule)

    @property
    def initial_precision(self):
        return self._initial

    @property
    def required_precisions(self):
        return tuple(dict.fromkeys((self._initial, *(p for _, p in self._schedule))))

    def precision_after(self, iterations):
        _iteration(iterations)
        precision = self._initial
        for boundary, candidate in self._schedule:
            if iterations < boundary:
                break
            precision = candidate
        return precision
