# AI-assisted (Assignment 2): parse /clock samples and format tour sim_rtf cells
"""ROS-free helpers for gazebo_tours sim_rtf (Δsim / Δwall).

parse_clock_echo() accepts recorded `ros2 topic echo /clock --once` text (or a
plain float). format_sim_rtf() builds the CSV cell "sim_elapsed/wall_elapsed".
"""
from __future__ import annotations

import re


def parse_clock_echo(text: str):
    """Return sim seconds from echo/stdout text, or None when unparseable.

    Accepts:
      - a bare float / int string
      - ros2 topic echo /clock --once YAML with sec + nanosec
    Log lines and other noise are ignored; the last complete sample wins.
    """
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    # Bare number (what read_sim_time prints after parsing).
    try:
        return float(raw.splitlines()[-1].strip())
    except ValueError:
        pass
    sec = None
    nano = None
    last = None
    for line in raw.splitlines():
        s = line.strip()
        m_sec = re.match(r"sec:\s*(-?\d+)\s*$", s)
        if m_sec:
            sec = int(m_sec.group(1))
            continue
        m_nano = re.match(r"nanosec:\s*(\d+)\s*$", s)
        if m_nano and sec is not None:
            nano = int(m_nano.group(1))
            last = sec + nano * 1e-9
            sec = None
            nano = None
    return last


def format_sim_rtf(sim0, sim1, wall_elapsed) -> str:
    """Return 'Δsim/Δwall' to one decimal, or '' when not measurable."""
    try:
        s0 = float(sim0)
        s1 = float(sim1)
        wall = float(wall_elapsed)
    except (TypeError, ValueError):
        return ""
    if wall <= 0 or s1 < s0:
        return ""
    return f"{(s1 - s0):.1f}/{wall:.1f}"


def sim_rtf_ratio(cell):
    """Parse a sim_rtf cell (ratio float or 'sim/wall') to a float ratio."""
    if cell is None:
        return None
    s = str(cell).strip()
    if not s:
        return None
    if "/" in s:
        left, right = s.split("/", 1)
        try:
            sim_e, wall_e = float(left), float(right)
        except ValueError:
            return None
        if wall_e <= 0:
            return None
        return sim_e / wall_e
    try:
        return float(s)
    except ValueError:
        return None
