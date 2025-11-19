import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class TraceSample:
    events: np.ndarray  # shape (T, 5) => dx, dy, dt, dist, target_state
    label: str          # "human" | "aimbot" | "macro"


def _human_trace(T=120, jitter=0.6, base_speed=1.5, lag_mean=45, lag_std=15) -> np.ndarray:
    events = []
    pos_x = pos_y = 0.0
    target_dist = random.uniform(10, 80)
    for _ in range(T):
        # Human-like micro-movements with noise and occasional overshoot/undershoot
        angle = random.uniform(-math.pi, math.pi)
        speed = abs(random.gauss(base_speed, 0.5))
        dx = math.cos(angle) * speed + random.gauss(0, jitter)
        dy = math.sin(angle) * speed + random.gauss(0, jitter)
        dt = max(10, random.gauss(lag_mean, lag_std))
        pos_x += dx
        pos_y += dy
        target_dist = max(0.1, target_dist + random.gauss(0, 2))
        target_state = 1 if random.random() > 0.2 else 0  # occasionally no target
        events.append([dx, dy, dt, target_dist, target_state])
    return np.array(events, dtype=np.float32)


def _aimbot_trace(T=120, snap_prob=0.4, snap_speed=8.0, jitter=0.05) -> np.ndarray:
    events = []
    pos_x = pos_y = 0.0
    target_dist = random.uniform(10, 80)
    for t in range(T):
        if random.random() < snap_prob:
            # Snap toward target with high speed and low jitter
            angle = random.uniform(-math.pi, math.pi)
            speed = snap_speed + random.gauss(0, 0.2)
            dx = math.cos(angle) * speed + random.gauss(0, jitter)
            dy = math.sin(angle) * speed + random.gauss(0, jitter)
            dt = max(5, random.gauss(18, 5))  # very low latency
        else:
            angle = random.uniform(-math.pi, math.pi)
            speed = abs(random.gauss(1.0, 0.2))
            dx = math.cos(angle) * speed + random.gauss(0, jitter)
            dy = math.sin(angle) * speed + random.gauss(0, jitter)
            dt = max(8, random.gauss(20, 6))
        pos_x += dx
        pos_y += dy
        target_dist = max(0.1, target_dist + random.gauss(-1.5, 1.0))  # tends to close quickly
        target_state = 1
        events.append([dx, dy, dt, target_dist, target_state])
    return np.array(events, dtype=np.float32)


def _macro_trace(T=120, period=20, amplitude=2.0, jitter=0.1) -> np.ndarray:
    events = []
    target_dist = random.uniform(10, 80)
    for t in range(T):
        # Periodic strafe-like pattern
        dx = amplitude * math.sin(2 * math.pi * (t / period)) + random.gauss(0, jitter)
        dy = amplitude * math.cos(2 * math.pi * (t / period)) + random.gauss(0, jitter)
        dt = max(12, random.gauss(30, 5))
        target_dist = max(0.1, target_dist + random.gauss(0, 1.5))
        target_state = 1
        events.append([dx, dy, dt, target_dist, target_state])
    return np.array(events, dtype=np.float32)


def generate_dataset(
    n_human: int = 400,
    n_aimbot: int = 400,
    n_macro: int = 200,
    T: int = 120,
) -> List[TraceSample]:
    samples: List[TraceSample] = []
    for _ in range(n_human):
        samples.append(TraceSample(events=_human_trace(T=T), label="human"))
    for _ in range(n_aimbot):
        samples.append(TraceSample(events=_aimbot_trace(T=T), label="aimbot"))
    for _ in range(n_macro):
        samples.append(TraceSample(events=_macro_trace(T=T), label="macro"))
    random.shuffle(samples)
    return samples

