"""Decode Unity generic AnimationClips (streamed + dense + constant curves)."""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np


def _u32_bytes(values: List[int]) -> bytes:
    return struct.pack("<" + "I" * len(values), *[(v & 0xFFFFFFFF) for v in values])


def read_streamed_frames(data: List[int]) -> List[Tuple[float, List[Tuple[int, Tuple[float, float, float, float]]]]]:
    if not data:
        return []
    raw = _u32_bytes(data)
    off = 0
    n = len(raw)
    frames = []
    while off + 8 <= n:
        time = struct.unpack_from("<f", raw, off)[0]
        num = struct.unpack_from("<i", raw, off + 4)[0]
        off += 8
        if num < 0 or num > 100000 or off + num * 20 > n:
            break
        keys = []
        for _ in range(num):
            index = struct.unpack_from("<i", raw, off)[0]
            coeff = struct.unpack_from("<4f", raw, off + 4)
            off += 20
            keys.append((index, coeff))
        frames.append((time, keys))
    return frames


def _sentinel(time: float) -> bool:
    return math.isnan(time) or math.isinf(time) or abs(time) > 1e8


def _next_in_slope(coeff, value, dx: float, rhs_value: float) -> float:
    # AssetStudio StreamedCurveKey.CalculateNextInSlope
    if coeff[0] == 0.0 and coeff[1] == 0.0 and coeff[2] == 0.0:
        return math.inf
    dx = max(dx, 0.0001)
    dy = rhs_value - value
    length = 1.0 / (dx * dx)
    d1 = coeff[2] * dx
    d2 = dy + dy + dy - d1 - d1 - coeff[1] / length
    return d2 / dx


def curves_from_streamed(frames) -> Dict[int, List[Tuple[float, float, float, float]]]:
    """index -> list of (time, value, out_slope, in_slope) for real frames only."""
    real = [(t, keys) for t, keys in frames if not _sentinel(t)]
    by_index: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for t, keys in real:
        for index, coeff in keys:
            value = coeff[3]
            out_slope = coeff[2]
            by_index.setdefault(index, []).append((t, value, out_slope, 0.0))
    for keys in by_index.values():
        keys.sort(key=lambda item: item[0])
        for i in range(1, len(keys)):
            prev = keys[i - 1]
            cur = keys[i]
            dx = cur[0] - prev[0]
            # recover coeff from stored slopes; in-slope uses out slope of previous as coeff[2]
            coeff = (0.0, 0.0, prev[2], prev[1])
            in_slope = _next_in_slope(coeff, prev[1], dx, cur[1])
            if math.isinf(in_slope):
                in_slope = 0.0
            keys[i] = (cur[0], cur[1], cur[2], in_slope)
    return by_index


def _hermite(t0, v0, out_slope, t1, v1, in_slope, t) -> float:
    dx = t1 - t0
    if dx < 1e-8:
        return v0
    u = (t - t0) / dx
    u2 = u * u
    u3 = u2 * u
    return (
        (2 * u3 - 3 * u2 + 1) * v0
        + (u3 - 2 * u2 + u) * out_slope * dx
        + (-2 * u3 + 3 * u2) * v1
        + (u3 - u2) * in_slope * dx
    )


def eval_streamed(keys: List[Tuple[float, float, float, float]], t: float) -> float:
    if not keys:
        return 0.0
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    for i in range(1, len(keys)):
        if keys[i][0] >= t:
            a = keys[i - 1]
            b = keys[i]
            return _hermite(a[0], a[1], a[2], b[0], b[1], b[3], t)
    return keys[-1][1]


def eval_dense(sample: List[float], curve_count: int, frame_count: int, sample_rate: float, begin: float, curve: int, t: float) -> float:
    if curve_count <= 0 or frame_count <= 0:
        return 0.0
    x = (t - begin) * sample_rate
    if x <= 0:
        i = 0
        f = 0.0
    elif x >= frame_count - 1:
        i = frame_count - 1
        f = 0.0
    else:
        i = int(math.floor(x))
        f = x - i
    i0 = i * curve_count + curve
    v0 = sample[i0]
    if f <= 0 or i + 1 >= frame_count:
        return v0
    v1 = sample[(i + 1) * curve_count + curve]
    return v0 * (1 - f) + v1 * f


def binding_dimension(binding: dict) -> int:
    if binding.get("isPPtrCurve") or binding.get("isIntCurve"):
        return 0
    if binding.get("typeID") == 4:
        attr = binding.get("attribute")
        if attr == 2:
            return 4
        if attr in (1, 3, 4):
            return 3
        return 0
    return 0


class ClipCurves:
    def __init__(self, tree: dict):
        muscle = tree["m_MuscleClip"]
        clip = muscle["m_Clip"]["data"]
        streamed = clip["m_StreamedClip"]
        dense = clip["m_DenseClip"]
        constant = clip["m_ConstantClip"]["data"]
        self.start = float(muscle.get("m_StartTime") or 0.0)
        self.stop = float(muscle.get("m_StopTime") or 0.0)
        self.sample_rate = float(tree.get("m_SampleRate") or 30.0)
        self.stream_count = int(streamed.get("curveCount") or 0)
        self.dense_count = int(dense.get("m_CurveCount") or 0)
        self.constant = constant or []
        self.dense_sample = dense.get("m_SampleArray") or []
        self.dense_frames = int(dense.get("m_FrameCount") or 0)
        self.dense_rate = float(dense.get("m_SampleRate") or self.sample_rate)
        self.dense_begin = float(dense.get("m_BeginTime") or 0.0)
        frames = read_streamed_frames(streamed.get("data") or [])
        self.streamed = curves_from_streamed(frames)
        self.bindings = tree["m_ClipBindingConstant"]["genericBindings"]
        self.targets = self._targets()

    def _targets(self):
        targets = []
        cursor = 0
        for binding in self.bindings:
            dim = binding_dimension(binding)
            if dim == 0:
                continue
            targets.append(
                {
                    "path": binding["path"] & 0xFFFFFFFF,
                    "attribute": binding["attribute"],
                    "start": cursor,
                    "dim": dim,
                }
            )
            cursor += dim
        self.curve_count = cursor
        return targets

    def value(self, index: int, t: float) -> float:
        if index < self.stream_count:
            return eval_streamed(self.streamed.get(index, []), t)
        index -= self.stream_count
        if index < self.dense_count:
            return eval_dense(
                self.dense_sample,
                self.dense_count,
                self.dense_frames,
                self.dense_rate,
                self.dense_begin,
                index,
                t,
            )
        index -= self.dense_count
        if 0 <= index < len(self.constant):
            return float(self.constant[index])
        return 0.0

    def pose_at(self, t: float) -> Dict[int, dict]:
        """path hash -> partial TRS overrides. Rotation is xyzw."""
        pose: Dict[int, dict] = {}
        for target in self.targets:
            vals = [self.value(target["start"] + i, t) for i in range(target["dim"])]
            slot = pose.setdefault(target["path"], {})
            attr = target["attribute"]
            if attr == 1:
                slot["pos"] = vals
            elif attr == 2:
                slot["rot"] = vals
            elif attr == 3:
                slot["scale"] = vals
            elif attr == 4:
                slot["euler"] = vals
        return pose


def sample_times(clip: ClipCurves, max_frames: int = 240) -> np.ndarray:
    duration = max(0.0, clip.stop - clip.start)
    if duration < 1e-4:
        return np.array([clip.start], dtype=np.float32)
    step = 1.0 / max(clip.sample_rate, 1.0)
    count = int(math.floor(duration / step)) + 1
    if count > max_frames:
        step = duration / (max_frames - 1)
        count = max_frames
    times = clip.start + np.arange(count, dtype=np.float64) * step
    if times[-1] < clip.stop - 1e-4:
        times = np.append(times, clip.stop)
    return times.astype(np.float32)
