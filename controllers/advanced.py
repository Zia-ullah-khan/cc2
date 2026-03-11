from . import BaseController
import numpy as np
import json
from pathlib import Path

DEFAULT_PARAMS = [    -0.00283291,
    0.08518133,
    0.16388813,
    4.76463966,
    -0.00699116,
    0.38758419,
    0.14099076,
    -0.06069857,
    0.13559329,
    -0.05283595,
    0.01413276,
    -0.09152191,
    0.46660978,
    -0.39943069,
    0.02399651,
    -0.17976692,
    0.09290254,
    -0.11977215,
    0.15118894,
    -0.00576695,
    -0.09485225,
    -0.02147841,
    -0.00988306,
    -0.08761722]

class Controller(BaseController):
    def __init__(self, params=None):
        self._p = list(params) if params is not None else self._loadParamsOrDefault()
        self._error_integral = 0.0
        self._prev_error = 0.0
        self._prev_prev_error = 0.0
        self._prev_action = 0.0

    def _loadParamsOrDefault(self):
        paramsPath = Path(__file__).resolve().parent.parent / "advanced_params.json"
        if not paramsPath.exists():
            return list(DEFAULT_PARAMS)

        try:
            data = json.loads(paramsPath.read_text(encoding="utf-8"))
            params = data.get("params")
            if not isinstance(params, list):
                return list(DEFAULT_PARAMS)

            if len(params) != len(DEFAULT_PARAMS):
                return list(DEFAULT_PARAMS)

            return [float(x) for x in params]
        except Exception:
            return list(DEFAULT_PARAMS)

    def update(self, target_lataccel, current_lataccel, state, future_plan):
        p = self._p
        error = target_lataccel - current_lataccel

        decay = np.clip(1.0 - abs(p[19]), 0.9, 1.0)
        self._error_integral = self._error_integral * decay + error
        self._error_integral = np.clip(self._error_integral, -abs(p[3]), abs(p[3]))

        error_deriv = error - self._prev_error
        error_deriv2 = error_deriv - (self._prev_error - self._prev_prev_error)
        self._prev_prev_error = self._prev_error
        self._prev_error = error

        action = p[0] * error + p[1] * self._error_integral + p[2] * error_deriv + p[4] * error_deriv2
        action += p[5] * target_lataccel

        if future_plan is not None and len(future_plan.lataccel) > 0:
            fl = future_plan.lataccel
            if len(fl) >= 1:
                action += p[6] * (fl[0] - current_lataccel)
            if len(fl) >= 5:
                action += p[7] * (np.mean(fl[:5]) - current_lataccel)
            if len(fl) >= 10:
                action += p[8] * (np.mean(fl[5:10]) - current_lataccel)
            if len(fl) >= 20:
                action += p[9] * (np.mean(fl[10:20]) - current_lataccel)
            if len(fl) >= 50:
                action += p[10] * (np.mean(fl[20:50]) - current_lataccel)
            if len(fl) >= 1:
                action += p[11] * (fl[0] - target_lataccel)
            if len(fl) >= 5:
                action += p[12] * (np.mean(fl[:5]) - target_lataccel)

        action += p[13] * state.roll_lataccel
        action += p[14] * (state.v_ego / 30.0 - 1.0) * error
        action *= (1.0 + p[15] * (state.v_ego / 30.0 - 1.0))
        action += p[16] * error ** 3

        if abs(error) > 0.5:
            action += p[17] * error

        action = action * (1.0 - abs(p[18])) + self._prev_action * abs(p[18])
        self._prev_action = action
        return action
