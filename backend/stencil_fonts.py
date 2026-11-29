"""
Tipografías Stencil (100% Curvas Tangenciales G1/C1) para Corte en Cricut Maker.
Basadas en TUBULAR-TECH SOBRIA y TUBULAR-RETRO FUTURA.

Incluye 4 versiones listas para corte (Basic Cut, contornos cerrados M...Z) a escala 1:1 (72 DPI):
  - tech_continua:      1A. TUBULAR-TECH SOBRIA · Corte Continuo (1 puente reforzado por isla)
  - tech_doble_puente:  1B. TUBULAR-TECH SOBRIA · Doble Puente Industrial (máxima rigidez spray)
  - retro_continua:     2A. TUBULAR-RETRO FUTURA · Corte Continuo (1 puente reforzado por isla)
  - retro_doble_puente: 2B. TUBULAR-RETRO FUTURA · Doble Puente Espacial (máxima rigidez spray)
"""

import math
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

from backend.cricut_svg import COLOR_CORTE, COLOR_PLUMON, rect_to_subpath_pt
from backend.hershey_font import PT_PER_MM, text_to_path_d_list

ASPECT_RATIO = 0.6667
ISLAND_GLYPHS = ("A", "B", "D", "O", "P", "Q", "R", "0", "6", "8", "9")
SUPPORTED_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-./:+"

STENCIL_FONT_CATALOG = [
    {
        "id": "tech_continua",
        "code": "1A",
        "name": "Tech Sobria · Corte Continuo",
        "base": "TUBULAR-TECH SOBRIA",
        "style": "tech",
        "bridge_mode": "continua",
        "description": "1 puente reforzado por isla. 1 solo corte cerrado continuo (M...Z) por glifo.",
    },
    {
        "id": "tech_doble_puente",
        "code": "1B",
        "name": "Tech Sobria · Doble Puente",
        "base": "TUBULAR-TECH SOBRIA",
        "style": "tech",
        "bridge_mode": "doble_puente",
        "description": "Islas doblemente ancladas (arriba/abajo o diagonal en 0). Máxima rigidez para spray.",
    },
    {
        "id": "retro_continua",
        "code": "2A",
        "name": "Retro Futura · Corte Continuo",
        "base": "TUBULAR-RETRO FUTURA",
        "style": "retro",
        "bridge_mode": "continua",
        "description": "Silueta cápsula aeroespacial. 1 puente reforzado y 1 solo corte fluido por glifo.",
    },
    {
        "id": "retro_doble_puente",
        "code": "2B",
        "name": "Retro Futura · Doble Puente",
        "base": "TUBULAR-RETRO FUTURA",
        "style": "retro",
        "bridge_mode": "doble_puente",
        "description": "Cápsula retrofuturista con doble puente simétrico (A píldora, 0 diagonal, 8 central).",
    },
]

_FONT_META_BY_ID = {item["id"]: item for item in STENCIL_FONT_CATALOG}


def build_smooth_path(pts: List[Tuple[float, float, float]], closed: bool = True, aspect: float = ASPECT_RATIO) -> str:
    """
    Convierte una secuencia de puntos [(x, y, r), ...] normalizados [0,1]x[0,1]
    en un único sub-path SVG continuo G1/C1 (M, L, C y cierre Z si closed=True).
    """
    P = [(x * aspect, y, max(0.02, r) * aspect) for (x, y, r) in pts]
    n = len(P)
    if n < 2:
        return ""

    d = [0.0] * n
    thetas = [math.pi] * n
    u_vecs = [(0.0, 0.0)] * n
    v_vecs = [(0.0, 0.0)] * n

    indices = range(n) if closed else range(1, n - 1)
    for i in indices:
        p_prev = P[(i - 1) % n]
        p_curr = P[i]
        p_next = P[(i + 1) % n]
        ux, uy = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        vx, vy = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        lu = math.hypot(ux, uy)
        lv = math.hypot(vx, vy)
        if lu < 1e-6 or lv < 1e-6:
            continue
        ux, uy = ux / lu, uy / lu
        vx, vy = vx / lv, vy / lv
        u_vecs[i] = (ux, uy)
        v_vecs[i] = (vx, vy)
        dot = max(-1.0, min(1.0, ux * vx + uy * vy))
        theta = math.acos(dot)
        thetas[i] = theta
        r = p_curr[2]
        if theta < math.pi - 1e-4:
            if theta < 1e-3:
                d[i] = min(lu, lv) * 0.48
            else:
                d[i] = r / max(1e-4, math.tan(theta / 2.0))
            d[i] = min(d[i], lu * 0.94, lv * 0.94)

    num_segs = n if closed else n - 1
    for _ in range(6):
        for s in range(num_segs):
            i = s
            j = (s + 1) % n
            seg_len = math.hypot(P[j][0] - P[i][0], P[j][1] - P[i][1]) * 0.998
            if d[i] + d[j] > seg_len and seg_len > 1e-6:
                half = seg_len * 0.5
                if d[i] <= half:
                    d[j] = seg_len - d[i]
                elif d[j] <= half:
                    d[i] = seg_len - d[j]
                else:
                    scale = seg_len / (d[i] + d[j])
                    d[i] *= scale
                    d[j] *= scale

    def to_norm(X: float, Y: float) -> str:
        return f"{X / aspect:.4f},{Y:.4f}"

    def emit_corner(cmds: List[str], curr_x: float, curr_y: float, i: int) -> Tuple[float, float]:
        di = d[i]
        theta = thetas[i]
        if di < 1e-5 or theta >= math.pi - 1e-4:
            if math.hypot(P[i][0] - curr_x, P[i][1] - curr_y) > 1e-4:
                cmds.append(f"L {to_norm(P[i][0], P[i][1])}")
            return P[i][0], P[i][1]
        ux, uy = u_vecs[i]
        vx, vy = v_vecs[i]
        tin_x, tin_y = P[i][0] + di * ux, P[i][1] + di * uy
        tout_x, tout_y = P[i][0] + di * vx, P[i][1] + di * vy
        if math.hypot(tin_x - curr_x, tin_y - curr_y) > 1e-4:
            cmds.append(f"L {to_norm(tin_x, tin_y)}")
        alpha = math.pi - theta
        R = di * math.tan(theta / 2.0)
        kappa = (4.0 / 3.0) * math.tan(alpha / 4.0) * R
        cp1_x, cp1_y = tin_x - kappa * ux, tin_y - kappa * uy
        cp2_x, cp2_y = tout_x - kappa * vx, tout_y - kappa * vy
        cmds.append(f"C {to_norm(cp1_x, cp1_y)} {to_norm(cp2_x, cp2_y)} {to_norm(tout_x, tout_y)}")
        return tout_x, tout_y

    cmds: List[str] = []
    if not closed:
        cmds.append(f"M {to_norm(P[0][0], P[0][1])}")
        curr_x, curr_y = P[0][0], P[0][1]
        for i in range(1, n - 1):
            curr_x, curr_y = emit_corner(cmds, curr_x, curr_y, i)
        if math.hypot(P[-1][0] - curr_x, P[-1][1] - curr_y) > 1e-4:
            cmds.append(f"L {to_norm(P[-1][0], P[-1][1])}")
    else:
        d0 = d[0]
        if d0 > 1e-5 and thetas[0] < math.pi - 1e-4:
            vx, vy = v_vecs[0]
            start_x, start_y = P[0][0] + d0 * vx, P[0][1] + d0 * vy
        else:
            start_x, start_y = P[0][0], P[0][1]
        cmds.append(f"M {to_norm(start_x, start_y)}")
        curr_x, curr_y = start_x, start_y
        for step in range(1, n + 1):
            i = step % n
            curr_x, curr_y = emit_corner(cmds, curr_x, curr_y, i)
        cmds.append("Z")

    return " ".join(cmds)


def _mirror_x(pts: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    return [(1.0 - x, y, r) for (x, y, r) in reversed(pts)]


def _rotate_180(pts: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    return [(1.0 - x, 1.0 - y, r) for (x, y, r) in pts]


def make_stencil_font(
    style: str = "tech",
    bridge_mode: str = "continua",
    bwx: float = 0.15,
) -> Dict[str, List[str]]:
    """
    Construye el diccionario de glifos (char -> lista de sub-paths SVG normalizados cerrados con Z).
    bwx = 0.15 equivale a un puente físico de 10% de la altura H (2.0 mm a H=20 mm).
    """
    is_retro = style == "retro"
    is_dual = bridge_mode == "doble_puente"
    bwx = max(0.10, min(0.22, float(bwx)))
    bwy = bwx * 0.70

    tx = 0.18 if not is_retro else 0.19
    ty = 0.12 if not is_retro else 0.125
    ro = 0.38 if is_retro else 0.18
    rb = 0.48 if is_retro else 0.30
    ri = 0.16 if is_retro else 0.08
    ru = 0.35

    bx = tx + bwx
    c_left = 0.50 - bwx * 0.5
    c_right = 0.50 + bwx * 0.5

    raw_loops: Dict[str, List[List[Tuple[float, float, float]]]] = {}

    # A
    if not is_dual:
        if not is_retro:
            a_cut = min(0.50, 0.29 + bwx)
            raw_loops["A"] = [[
                (0.19, 1.0, ru), (0.0, 1.0, ru), (0.42, 0.0, 0.16), (0.58, 0.0, 0.16),
                (1.0, 1.0, ru), (0.81, 1.0, ru), (0.71, 0.72, ri), (a_cut, 0.72, ru),
                (a_cut, 0.60, ru), (0.66, 0.60, ri), (0.50, 0.20, 0.10),
            ]]
        else:
            raw_loops["A"] = [[
                (tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, 0.48), (1.0, 0.0, 0.48),
                (1.0, 1.0, ru), (1.0 - tx, 1.0, ru),
                (1.0 - tx, 0.70, ri), (bx, 0.70, ru), (bx, 0.575, ru),
                (1.0 - tx, 0.575, ri), (1.0 - tx, ty, 0.30), (tx, ty, 0.30),
            ]]
    else:
        if not is_retro:
            raw_loops["A"] = [
                [(0.0, 1.0, ru), (0.25, 0.0, 0.14), (c_left, 0.0, 0.14), (0.19, 1.0, ru)],
                [(c_right, 0.0, 0.14), (0.75, 0.0, 0.14), (1.0, 1.0, ru), (0.81, 1.0, ru),
                 (0.71, 0.72, ri), (c_left, 0.72, ru), (c_left, 0.60, ru), (0.67, 0.60, ri)],
            ]
        else:
            raw_loops["A"] = [
                [(tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, 0.48), (1.0, 0.0, 0.48),
                 (1.0, 1.0, ru), (1.0 - tx, 1.0, ru), (1.0 - tx, ty, 0.30), (tx, ty, 0.30)],
                [(bx, 0.575, ru), (1.0 - bx, 0.575, ru), (1.0 - bx, 0.70, ru), (bx, 0.70, ru)],
            ]

    # B
    if not is_dual:
        raw_loops["B"] = [[
            (tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, ro), (0.94, 0.0, rb),
            (0.94, 0.45, rb), (0.74, 0.49, ri), (1.0, 0.53, rb), (1.0, 1.0, rb),
            (bx, 1.0, ru), (bx, 1.0 - ty, ru), (1.0 - tx, 1.0 - ty, ri * 1.5),
            (1.0 - tx, 0.55, ri * 1.5), (bx, 0.55, ru), (bx, 0.43, ru),
            (0.94 - tx, 0.43, ri * 1.5), (0.94 - tx, ty, ri * 1.5), (tx, ty, ri),
        ]]
    else:
        raw_loops["B"] = [
            [(0.0, 0.0, ru), (tx, 0.0, ru), (tx, 1.0, ru), (0.0, 1.0, ru)],
            [(bx, 0.0, ru), (0.94, 0.0, rb), (0.94, 0.45, rb), (0.74, 0.49, ri),
             (1.0, 0.53, rb), (1.0, 1.0, rb), (bx, 1.0, ru), (bx, 1.0 - ty, ru),
             (1.0 - tx, 1.0 - ty, ri * 1.5), (1.0 - tx, 0.55, ri * 1.5),
             (bx, 0.55, ru), (bx, 0.43, ru), (0.94 - tx, 0.43, ri * 1.5),
             (0.94 - tx, ty, ri * 1.5), (bx, ty, ru)],
        ]

    # C
    raw_loops["C"] = [[
        (1.0, 0.26, ru), (1.0 - tx, 0.26, ru), (1.0 - tx, ty, ri * 1.8),
        (tx, ty, ri * 1.8), (tx, 1.0 - ty, ri * 1.8), (1.0 - tx, 1.0 - ty, ri * 1.8),
        (1.0 - tx, 0.74, ru), (1.0, 0.74, ru), (1.0, 1.0, rb),
        (0.0, 1.0, rb), (0.0, 0.0, rb), (1.0, 0.0, rb),
    ]]

    # D
    if not is_dual:
        raw_loops["D"] = [[
            (tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, ro), (1.0, 0.0, rb * 1.25),
            (1.0, 1.0, rb * 1.25), (bx, 1.0, ru), (bx, 1.0 - ty, ru),
            (1.0 - tx, 1.0 - ty, rb * 0.85), (1.0 - tx, ty, rb * 0.85), (tx, ty, ri),
        ]]
    else:
        raw_loops["D"] = [
            [(0.0, 0.0, ru), (tx, 0.0, ru), (tx, 1.0, ru), (0.0, 1.0, ru)],
            [(bx, 0.0, ru), (1.0, 0.0, rb * 1.25), (1.0, 1.0, rb * 1.25),
             (bx, 1.0, ru), (bx, 1.0 - ty, ru), (1.0 - tx, 1.0 - ty, rb * 0.85),
             (1.0 - tx, ty, rb * 0.85), (bx, ty, ru)],
        ]

    # E - N
    raw_loops["E"] = [[
        (0.0, 1.0, ro), (0.0, 0.0, ro), (0.98, 0.0, ru), (0.98, ty, ru),
        (tx, ty, ri), (tx, 0.44, ri), (0.82, 0.44, ru), (0.82, 0.56, ru),
        (tx, 0.56, ri), (tx, 1.0 - ty, ri), (0.98, 1.0 - ty, ru), (0.98, 1.0, ru),
    ]]
    raw_loops["F"] = [[
        (tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, ro), (0.98, 0.0, ru),
        (0.98, ty, ru), (tx, ty, ri), (tx, 0.44, ri), (0.82, 0.44, ru),
        (0.82, 0.56, ru), (tx, 0.56, ri),
    ]]
    raw_loops["G"] = [[
        (0.98, 0.24, ru), (0.98 - tx, 0.24, ru), (0.98 - tx, ty, ri * 1.6),
        (tx, ty, ri * 1.6), (tx, 1.0 - ty, ri * 1.6), (1.0 - tx, 1.0 - ty, ri * 1.4),
        (1.0 - tx, 0.60, ri), (0.50, 0.60, ru), (0.50, 0.48, ru),
        (1.0, 0.48, ro), (1.0, 1.0, rb), (0.0, 1.0, rb), (0.0, 0.0, rb), (0.98, 0.0, rb),
    ]]
    raw_loops["H"] = [[
        (0.0, 0.0, ru), (tx, 0.0, ru), (tx, 0.44, ri), (1.0 - tx, 0.44, ri),
        (1.0 - tx, 0.0, ru), (1.0, 0.0, ru), (1.0, 1.0, ru), (1.0 - tx, 1.0, ru),
        (1.0 - tx, 0.56, ri), (tx, 0.56, ri), (tx, 1.0, ru), (0.0, 1.0, ru),
    ]]
    if not is_retro:
        raw_loops["I"] = [[
            (0.50 - tx * 0.55, 0.0, ru), (0.50 + tx * 0.55, 0.0, ru),
            (0.50 + tx * 0.55, 1.0, ru), (0.50 - tx * 0.55, 1.0, ru),
        ]]
    else:
        raw_loops["I"] = [[
            (0.20, 0.0, ru), (0.80, 0.0, ru), (0.80, ty, ru),
            (0.50 + tx * 0.5, ty, ri), (0.50 + tx * 0.5, 1.0 - ty, ri),
            (0.80, 1.0 - ty, ru), (0.80, 1.0, ru), (0.20, 1.0, ru),
            (0.20, 1.0 - ty, ru), (0.50 - tx * 0.5, 1.0 - ty, ri),
            (0.50 - tx * 0.5, ty, ri), (0.20, ty, ru),
        ]]
    raw_loops["J"] = [[
        (1.0 - tx, 0.0, ru), (1.0, 0.0, ru), (1.0, 1.0, rb),
        (0.0, 1.0, rb), (0.0, 0.66, ru), (tx, 0.66, ru),
        (tx, 1.0 - ty, ri * 1.6), (1.0 - tx, 1.0 - ty, ri * 1.6),
    ]]
    raw_loops["K"] = [[
        (0.0, 0.0, ru), (tx, 0.0, ru), (tx, 0.44, 0.06), (0.78, 0.0, ru),
        (0.98, 0.0, ru), (0.98, 0.08, 0.10), (0.42, 0.48, ri),
        (1.0, 0.92, 0.10), (1.0, 1.0, ru), (0.78, 1.0, ru),
        (tx, 0.56, 0.06), (tx, 1.0, ru), (0.0, 1.0, ru),
    ]]
    raw_loops["L"] = [[
        (0.0, 0.0, ru), (tx, 0.0, ru), (tx, 1.0 - ty, ri),
        (0.98, 1.0 - ty, ru), (0.98, 1.0, ru), (0.0, 1.0, ro),
    ]]
    if not is_retro:
        raw_loops["M"] = [[
            (0.0, 1.0, ru), (0.0, 0.0, 0.16), (0.22, 0.0, 0.12), (0.50, 0.44, 0.08),
            (0.78, 0.0, 0.12), (1.0, 0.0, 0.16), (1.0, 1.0, ru), (1.0 - tx, 1.0, ru),
            (1.0 - tx, 0.28, 0.06), (0.58, 0.66, 0.12), (0.42, 0.66, 0.12),
            (tx, 0.28, 0.06), (tx, 1.0, ru),
        ]]
        raw_loops["N"] = [[
            (0.0, 1.0, ru), (0.0, 0.0, 0.16), (0.22, 0.0, 0.12),
            (1.0 - tx, 0.68, 0.06), (1.0 - tx, 0.0, ru), (1.0, 0.0, ru),
            (1.0, 1.0, 0.16), (0.78, 1.0, 0.12), (tx, 0.32, 0.06), (tx, 1.0, ru),
        ]]
    else:
        raw_loops["M"] = [[
            (0.0, 1.0, ru), (0.0, 0.0, 0.35), (0.28, 0.0, 0.25), (0.50, 0.42, 0.12),
            (0.72, 0.0, 0.25), (1.0, 0.0, 0.35), (1.0, 1.0, ru), (1.0 - tx, 1.0, ru),
            (1.0 - tx, 0.24, 0.10), (0.58, 0.64, 0.16), (0.42, 0.64, 0.16),
            (tx, 0.24, 0.10), (tx, 1.0, ru),
        ]]
        raw_loops["N"] = [[
            (0.0, 1.0, ru), (0.0, 0.0, 0.35), (0.26, 0.0, 0.22),
            (1.0 - tx, 0.68, 0.08), (1.0 - tx, 0.0, ru), (1.0, 0.0, ru),
            (1.0, 1.0, 0.35), (0.74, 1.0, 0.22), (tx, 0.32, 0.08), (tx, 1.0, ru),
        ]]

    # O
    if not is_dual:
        raw_loops["O"] = [[
            (c_left, 1.0, ru), (0.0, 1.0, rb * 1.15), (0.0, 0.0, rb * 1.15),
            (1.0, 0.0, rb * 1.15), (1.0, 1.0, rb * 1.15), (c_right, 1.0, ru),
            (c_right, 1.0 - ty, ru), (1.0 - tx, 1.0 - ty, rb * 0.75),
            (1.0 - tx, ty, rb * 0.75), (tx, ty, rb * 0.75),
            (tx, 1.0 - ty, rb * 0.75), (c_left, 1.0 - ty, ru),
        ]]
    else:
        o_left = [
            (c_left, 0.0, ru), (c_left, ty, ru), (tx, ty, rb * 0.75),
            (tx, 1.0 - ty, rb * 0.75), (c_left, 1.0 - ty, ru), (c_left, 1.0, ru),
            (0.0, 1.0, rb * 1.15), (0.0, 0.0, rb * 1.15),
        ]
        raw_loops["O"] = [o_left, _mirror_x(o_left)]

    # P
    if not is_dual:
        raw_loops["P"] = [[
            (tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, ro), (1.0, 0.0, rb),
            (1.0, 0.56, rb), (bx, 0.56, ru), (bx, 0.44, ru),
            (1.0 - tx, 0.44, ri * 1.5), (1.0 - tx, ty, ri * 1.5), (tx, ty, ri),
        ]]
    else:
        raw_loops["P"] = [
            [(0.0, 0.0, ru), (tx, 0.0, ru), (tx, 1.0, ru), (0.0, 1.0, ru)],
            [(bx, 0.0, ru), (1.0, 0.0, rb), (1.0, 0.56, rb), (bx, 0.56, ru),
             (bx, 0.44, ru), (1.0 - tx, 0.44, ri * 1.5), (1.0 - tx, ty, ri * 1.5), (bx, ty, ru)],
        ]

    # Q
    if not is_dual:
        raw_loops["Q"] = [[
            (tx, 1.0, ru), (0.0, 1.0, rb), (0.0, 0.0, rb * 1.15),
            (1.0, 0.0, rb * 1.15), (1.0, 0.78, rb), (0.90, 0.86, ri),
            (1.02, 0.96, ru), (0.90, 1.04, ru), (0.74, 0.94, ri),
            (0.62, 1.0, ri), (bx, 1.0, ru), (bx, 1.0 - ty, ru),
            (1.0 - tx, 1.0 - ty, rb * 0.8), (1.0 - tx, ty, rb * 0.8), (tx, ty, rb * 0.8),
        ]]
    else:
        q_left = [
            (c_left, 0.0, ru), (c_left, ty, ru), (tx, ty, rb * 0.75),
            (tx, 1.0 - ty, rb * 0.75), (c_left, 1.0 - ty, ru), (c_left, 1.0, ru),
            (0.0, 1.0, rb * 1.15), (0.0, 0.0, rb * 1.15),
        ]
        q_right = [
            (c_right, 0.0, ru), (1.0, 0.0, rb * 1.15), (1.0, 0.78, rb), (0.90, 0.86, ri),
            (1.02, 0.96, ru), (0.90, 1.04, ru), (0.74, 0.94, ri), (0.62, 1.0, ri),
            (c_right, 1.0, ru), (c_right, 1.0 - ty, ru),
            (1.0 - tx, 1.0 - ty, rb * 0.75), (1.0 - tx, ty, rb * 0.75), (c_right, ty, ru),
        ]
        raw_loops["Q"] = [q_left, q_right]

    # R
    if not is_dual:
        raw_loops["R"] = [[
            (tx, 1.0, ru), (0.0, 1.0, ru), (0.0, 0.0, ro), (1.0, 0.0, rb),
            (1.0, 0.48, rb), (0.72, 0.52, ri), (1.0, 0.92, 0.10), (1.0, 1.0, ru),
            (0.80, 1.0, ru), (0.56, 0.56, ri), (bx, 0.56, ru),
            (bx, 0.44, ru), (1.0 - tx, 0.44, ri * 1.5), (1.0 - tx, ty, ri * 1.5),
            (tx, ty, ri),
        ]]
    else:
        raw_loops["R"] = [
            [(0.0, 0.0, ru), (tx, 0.0, ru), (tx, 1.0, ru), (0.0, 1.0, ru)],
            [(bx, 0.0, ru), (1.0, 0.0, rb), (1.0, 0.48, rb), (0.72, 0.52, ri),
             (1.0, 0.92, 0.10), (1.0, 1.0, ru), (0.80, 1.0, ru), (0.56, 0.56, ri),
             (bx, 0.56, ru), (bx, 0.44, ru), (1.0 - tx, 0.44, ri * 1.5),
             (1.0 - tx, ty, ri * 1.5), (bx, ty, ru)],
        ]

    # S - Z
    raw_loops["S"] = [[
        (0.98, 0.24, ru), (0.98 - tx, 0.24, ru), (0.98 - tx, ty, ri * 1.4),
        (tx, ty, ri * 1.4), (tx, 0.43, ri * 1.2), (1.0, 0.46, rb),
        (1.0, 1.0, rb), (0.0, 1.0, rb), (0.0, 0.76, ru), (tx, 0.76, ru),
        (tx, 1.0 - ty, ri * 1.4), (1.0 - tx, 1.0 - ty, ri * 1.4),
        (1.0 - tx, 0.57, ri * 1.2), (0.0, 0.54, rb), (0.0, 0.0, rb), (0.98, 0.0, rb),
    ]]
    raw_loops["T"] = [[
        (0.0, 0.0, ru), (1.0, 0.0, ru), (1.0, ty, ru),
        (0.50 + tx * 0.55, ty, ri), (0.50 + tx * 0.55, 1.0, ru),
        (0.50 - tx * 0.55, 1.0, ru), (0.50 - tx * 0.55, ty, ri), (0.0, ty, ru),
    ]]
    raw_loops["U"] = [[
        (0.0, 0.0, ru), (tx, 0.0, ru), (tx, 1.0 - ty, rb * 0.8),
        (1.0 - tx, 1.0 - ty, rb * 0.8), (1.0 - tx, 0.0, ru), (1.0, 0.0, ru),
        (1.0, 1.0, rb * 1.15), (0.0, 1.0, rb * 1.15),
    ]]
    raw_loops["V"] = [[
        (0.0, 0.0, ru), (tx, 0.0, ru), (0.50, 0.76, 0.12 if is_retro else 0.06),
        (1.0 - tx, 0.0, ru), (1.0, 0.0, ru),
        (0.62, 1.0, 0.22 if is_retro else 0.12), (0.38, 1.0, 0.22 if is_retro else 0.12),
    ]]
    raw_loops["W"] = [[
        (0.0, 0.0, ru), (tx * 0.9, 0.0, ru), (0.26, 0.72, 0.05),
        (0.42, 0.24, 0.10), (0.58, 0.24, 0.10), (0.74, 0.72, 0.05),
        (1.0 - tx * 0.9, 0.0, ru), (1.0, 0.0, ru), (0.82, 1.0, 0.12),
        (0.66, 1.0, 0.12), (0.50, 0.52, 0.06), (0.34, 1.0, 0.12), (0.18, 1.0, 0.12),
    ]]
    raw_loops["X"] = [[
        (0.0, 0.0, ru), (0.22, 0.0, 0.10), (0.50, 0.36, 0.08),
        (0.78, 0.0, 0.10), (1.0, 0.0, ru), (0.64, 0.50, 0.08),
        (1.0, 1.0, ru), (0.78, 1.0, 0.10), (0.50, 0.64, 0.08),
        (0.22, 1.0, 0.10), (0.0, 1.0, ru), (0.36, 0.50, 0.08),
    ]]
    raw_loops["Y"] = [[
        (0.0, 0.0, ru), (0.22, 0.0, 0.10), (0.50, 0.40, 0.08),
        (0.78, 0.0, 0.10), (1.0, 0.0, ru), (0.50 + tx * 0.55, 0.56, 0.10),
        (0.50 + tx * 0.55, 1.0, ru), (0.50 - tx * 0.55, 1.0, ru),
        (0.50 - tx * 0.55, 0.56, 0.10),
    ]]
    raw_loops["Z"] = [[
        (0.0, 0.0, ru), (1.0, 0.0, 0.12), (1.0, 0.14, 0.12),
        (0.26, 1.0 - ty, 0.06), (1.0, 1.0 - ty, ru), (1.0, 1.0, ru),
        (0.0, 1.0, 0.12), (0.0, 0.86, 0.12), (0.74, ty, 0.06), (0.0, ty, ru),
    ]]

    # 0
    if not is_dual:
        if not is_retro:
            raw_loops["0"] = [[
                (0.0, 0.55, ru), (0.0, 0.0, rb * 1.15), (1.0, 0.0, rb * 1.15),
                (1.0, 1.0, rb * 1.15), (0.0, 1.0, rb * 1.15), (0.0, 0.55 + bwy, ru),
                (tx, 0.55 + bwy, ru), (tx, 1.0 - ty, rb * 0.55),
                (1.0 - tx, 1.0 - ty, rb * 0.55), (1.0 - tx, 0.30, 0.06),
                (0.41, 0.77, ru), (0.31, 0.67, ru),
                (0.70, ty, 0.08), (tx, ty, rb * 0.55), (tx, 0.55, ru),
            ]]
        else:
            raw_loops["0"] = [[
                (c_left, 1.0, ru), (0.0, 1.0, rb * 1.15), (0.0, 0.0, rb * 1.15),
                (1.0, 0.0, rb * 1.15), (1.0, 1.0, rb * 1.15), (c_right, 1.0, ru),
                (c_right, 1.0 - ty, ru), (1.0 - tx, 1.0 - ty, rb * 0.65),
                (1.0 - tx, 0.30, 0.06), (0.41, 0.77, ru), (0.31, 0.67, ru),
                (0.70, ty, 0.08), (tx, ty, rb * 0.65), (tx, 1.0 - ty, rb * 0.65),
                (c_left, 1.0 - ty, ru),
            ]]
    else:
        z_cut = max(0.76, min(0.89, 1.01 - bwx))
        z_top_left = [
            (z_cut, 0.0, ru), (z_cut - 0.06, ty, ru), (tx, ty, rb * 0.72),
            (tx, z_cut - 0.08, ru), (0.0, z_cut - 0.02, ru), (0.0, 0.0, rb * 1.15),
        ]
        raw_loops["0"] = [z_top_left, _rotate_180(z_top_left)]

    # 1 - 5
    raw_loops["1"] = [[
        (0.14, 0.22, ru), (0.50, 0.0, 0.14), (0.68, 0.0, ro),
        (0.68, 1.0, ru), (0.68 - tx, 1.0, ru), (0.68 - tx, 0.20, 0.06),
        (0.22, 0.34, ru),
    ]]
    if not is_retro:
        raw_loops["2"] = [[
            (0.0, 0.26, ru), (tx, 0.26, ru), (tx, ty, ri * 1.5),
            (1.0 - tx, ty, ri * 1.5), (1.0 - tx, 0.42, ri * 1.5),
            (0.0, 0.84, 0.16), (0.0, 1.0, ro), (1.0, 1.0, ru),
            (1.0, 1.0 - ty, ru), (0.26, 1.0 - ty, 0.08),
            (1.0, 0.48, rb), (1.0, 0.0, rb), (0.0, 0.0, rb),
        ]]
    else:
        raw_loops["2"] = [[
            (0.0, 0.24, ru), (tx, 0.24, ru), (tx, ty, ri * 1.5),
            (1.0 - tx, ty, ri * 1.5), (1.0 - tx, 0.44, ri * 1.4),
            (0.0, 0.46, rb), (0.0, 1.0, ro), (1.0, 1.0, ru),
            (1.0, 1.0 - ty, ru), (tx, 1.0 - ty, ri), (tx, 0.56, ri * 1.4),
            (1.0, 0.54, rb), (1.0, 0.0, rb), (0.0, 0.0, rb),
        ]]
    raw_loops["3"] = [[
        (0.02, 0.22, ru), (0.02 + tx, 0.22, ru), (0.02 + tx, ty, ri * 1.4),
        (1.0 - tx, ty, ri * 1.4), (1.0 - tx, 0.43, ri * 1.2),
        (0.36, 0.43, ru), (0.36, 0.55, ru), (1.0 - tx, 0.55, ri * 1.2),
        (1.0 - tx, 1.0 - ty, ri * 1.4), (0.02 + tx, 1.0 - ty, ri * 1.4),
        (0.02 + tx, 0.78, ru), (0.02, 0.78, ru), (0.02, 1.0, rb),
        (1.0, 1.0, rb), (1.0, 0.53, rb), (0.76, 0.49, ri),
        (1.0, 0.45, rb), (1.0, 0.0, rb), (0.02, 0.0, rb),
    ]]
    raw_loops["4"] = [[
        (0.0, 0.0, ru), (tx, 0.0, ru), (tx, 0.52, ri),
        (1.0 - tx, 0.52, ri), (1.0 - tx, 0.0, ru), (1.0, 0.0, ru),
        (1.0, 1.0, ru), (1.0 - tx, 1.0, ru), (1.0 - tx, 0.64, ri),
        (0.0, 0.64, ro),
    ]]
    raw_loops["5"] = [[
        (0.98, 0.0, ru), (0.98, ty, ru), (tx, ty, ri),
        (tx, 0.42, ri), (1.0, 0.42, rb), (1.0, 1.0, rb),
        (0.0, 1.0, rb), (0.0, 0.76, ru), (tx, 0.76, ru),
        (tx, 1.0 - ty, ri * 1.4), (1.0 - tx, 1.0 - ty, ri * 1.4),
        (1.0 - tx, 0.54, ri * 1.4), (0.0, 0.54, ro), (0.0, 0.0, ro),
    ]]

    # 6
    if not is_dual:
        raw_loops["6"] = [[
            (0.96, 0.22, ru), (0.96 - tx, 0.22, ru), (0.96 - tx, ty, ri * 1.5),
            (tx, ty, ri * 1.5), (tx, 1.0 - ty, ri * 1.5), (1.0 - tx, 1.0 - ty, ri * 1.5),
            (1.0 - tx, 0.56, ri * 1.4), (bx, 0.56, ru), (bx, 0.44, ru),
            (1.0, 0.44, rb), (1.0, 1.0, rb), (0.0, 1.0, rb * 1.1),
            (0.0, 0.0, rb * 1.1), (0.96, 0.0, rb),
        ]]
    else:
        six_spine = [
            (0.96, 0.22, ru), (0.96 - tx, 0.22, ru), (0.96 - tx, ty, ri * 1.5),
            (tx, ty, ri * 1.5), (tx, 1.0 - ty, ri * 1.5), (c_left, 1.0 - ty, ru),
            (c_left, 1.0, ru), (0.0, 1.0, rb * 1.1), (0.0, 0.0, rb * 1.1), (0.96, 0.0, rb),
        ]
        six_bowl = [
            (bx, 0.44, ru), (1.0, 0.44, rb), (1.0, 1.0, rb), (c_right, 1.0, ru),
            (c_right, 1.0 - ty, ru), (1.0 - tx, 1.0 - ty, ri * 1.5),
            (1.0 - tx, 0.56, ri * 1.4), (bx, 0.56, ru),
        ]
        raw_loops["6"] = [six_spine, six_bowl]

    # 7
    raw_loops["7"] = [[
        (0.0, 0.0, ru), (1.0, 0.0, ro), (1.0, 0.14, 0.12),
        (0.46, 1.0, ru), (0.26, 1.0, ru), (0.78, ty, 0.06), (0.0, ty, ru),
    ]]

    # 8
    if not is_dual:
        if not is_retro:
            raw_loops["8"] = [[
                (0.0, 0.62, ru), (0.0, 0.54, 0.14), (0.16, 0.49, 0.07),
                (0.02, 0.44, rb), (0.02, 0.0, rb), (0.98, 0.0, rb), (0.98, 0.44, rb),
                (0.84, 0.49, 0.07), (1.0, 0.54, rb), (1.0, 1.0, rb),
                (0.0, 1.0, rb), (0.0, 0.62 + bwy, ru),
                (tx, 0.62 + bwy, ru), (tx, 1.0 - ty, ri * 1.5),
                (1.0 - tx, 1.0 - ty, ri * 1.5), (1.0 - tx, 0.55, ri * 1.5),
                (c_right, 0.55, ru), (c_right, 0.43, ru),
                (0.98 - tx, 0.43, ri * 1.5), (0.98 - tx, ty, ri * 1.5),
                (tx + 0.02, ty, ri * 1.5), (tx + 0.02, 0.43, ri * 1.5),
                (c_left, 0.43, ru), (c_left, 0.55, ru),
                (tx, 0.55, ri), (tx, 0.62, ru),
            ]]
        else:
            raw_loops["8"] = [[
                (c_left, 1.0, ru), (0.0, 1.0, rb), (0.0, 0.54, rb), (0.20, 0.49, 0.08),
                (0.02, 0.44, rb), (0.02, 0.0, rb), (0.98, 0.0, rb), (0.98, 0.44, rb),
                (0.80, 0.49, 0.08), (1.0, 0.54, rb), (1.0, 1.0, rb),
                (c_right, 1.0, ru), (c_right, 1.0 - ty, ru), (1.0 - tx, 1.0 - ty, ri * 1.4),
                (1.0 - tx, 0.55, ri * 1.4), (c_right, 0.55, ru), (c_right, 0.43, ru),
                (0.98 - tx, 0.43, ri * 1.4), (0.98 - tx, ty, ri * 1.4),
                (tx + 0.02, ty, ri * 1.4), (tx + 0.02, 0.43, ri * 1.4), (c_left, 0.43, ru),
                (c_left, 0.55, ru), (tx, 0.55, ri * 1.4), (tx, 1.0 - ty, ri * 1.4),
                (c_left, 1.0 - ty, ru),
            ]]
    else:
        eight_left = [
            (c_left, 0.0, ru), (c_left, ty, ru), (tx + 0.02, ty, ri * 1.4),
            (tx + 0.02, 0.43, ri * 1.4), (c_left, 0.43, ru), (c_left, 0.55, ru),
            (tx, 0.55, ri * 1.4), (tx, 1.0 - ty, ri * 1.4), (c_left, 1.0 - ty, ru),
            (c_left, 1.0, ru), (0.0, 1.0, rb), (0.0, 0.54, rb), (0.20, 0.49, 0.08),
            (0.02, 0.44, rb), (0.02, 0.0, rb),
        ]
        raw_loops["8"] = [eight_left, _mirror_x(eight_left)]

    # 9
    raw_loops["9"] = [_rotate_180(loop) for loop in raw_loops["6"]]

    # Símbolos
    raw_loops["-"] = [[(0.15, 0.44, ru), (0.85, 0.44, ru), (0.85, 0.56, ru), (0.15, 0.56, ru)]]
    raw_loops["."] = [[(0.38, 0.84, ru), (0.62, 0.84, ru), (0.62, 1.0, ru), (0.38, 1.0, ru)]]
    raw_loops["/"] = [[(0.08, 1.0, ru), (0.76, 0.0, ru), (0.92, 0.0, ru), (0.24, 1.0, ru)]]
    raw_loops["+"] = [[
        (0.42, 0.18, ru), (0.58, 0.18, ru), (0.58, 0.44, ri), (0.85, 0.44, ru),
        (0.85, 0.56, ru), (0.58, 0.56, ri), (0.58, 0.82, ru), (0.42, 0.82, ru),
        (0.42, 0.56, ri), (0.15, 0.56, ru), (0.15, 0.44, ru), (0.42, 0.44, ri),
    ]]
    raw_loops[":"] = [
        [(0.36, 0.20, 0.14), (0.64, 0.20, 0.14), (0.64, 0.38, 0.14), (0.36, 0.38, 0.14)],
        [(0.36, 0.66, 0.14), (0.64, 0.66, 0.14), (0.64, 0.84, 0.14), (0.36, 0.84, 0.14)],
    ]

    return {ch: [build_smooth_path(pts, closed=True) for pts in loops] for ch, loops in raw_loops.items()}


def _circle_subpath_pt(cx_mm: float, cy_mm: float, r_mm: float) -> str:
    cx, cy, r = [v * PT_PER_MM for v in (cx_mm, cy_mm, r_mm)]
    return (
        f"M {cx - r:.4f},{cy:.4f} "
        f"A {r:.4f},{r:.4f} 0 1 0 {cx + r:.4f},{cy:.4f} "
        f"A {r:.4f},{r:.4f} 0 1 0 {cx - r:.4f},{cy:.4f} Z"
    )


def _scale_subpath_pt(subpath_norm: str, x_mm: float, y_mm: float, char_w_mm: float, char_h_mm: float) -> str:
    d_out: List[str] = []
    for tok in subpath_norm.split():
        if tok in ("M", "L", "C", "Z"):
            d_out.append(tok)
        else:
            nx, ny = map(float, tok.split(","))
            px = (x_mm + nx * char_w_mm) * PT_PER_MM
            py = (y_mm + ny * char_h_mm) * PT_PER_MM
            d_out.append(f"{px:.4f},{py:.4f}")
    return " ".join(d_out)


def build_text_stencil_svg(
    text: str,
    font_id: str = "tech_continua",
    height_mm: float = 24.0,
    bwx: float = 0.15,
    tracking: float = 0.24,
    line_spacing: float = 0.45,
    margin_x_mm: float = 16.0,
    margin_y_mm: float = 11.8,
    include_frame: bool = True,
    include_holes: bool = True,
    include_pen_label: bool = False,
) -> dict:
    """
    Genera un SVG 100% compatible 1:1 con Cricut Design Space (72 DPI) para texto Stencil
    (soporta múltiples líneas).
    """
    if font_id not in _FONT_META_BY_ID:
        raise ValueError(f"Tipografía stencil desconocida: {font_id}")

    meta = _FONT_META_BY_ID[font_id]
    font = make_stencil_font(style=meta["style"], bridge_mode=meta["bridge_mode"], bwx=bwx)

    lines = [ln.strip().upper() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
    if not lines:
        lines = ["STENCIL-08"]

    h_mm = max(10.0, min(120.0, float(height_mm)))
    char_w = h_mm * ASPECT_RATIO
    gap_x = h_mm * max(0.08, min(0.60, float(tracking)))
    gap_y = h_mm * max(0.15, min(1.00, float(line_spacing)))

    line_widths = [
        max(char_w, len(ln) * char_w + max(0, len(ln) - 1) * gap_x)
        for ln in lines
    ]
    max_line_w = max(line_widths)
    text_block_h = len(lines) * h_mm + max(0, len(lines) - 1) * gap_y

    eff_mx = max(0.0, float(margin_x_mm)) if include_frame else 2.0
    eff_my = max(0.0, float(margin_y_mm)) if include_frame else 2.0
    if include_pen_label and include_frame:
        eff_my = max(eff_my, 8.0)

    total_w_mm = max_line_w + 2.0 * eff_mx
    total_h_mm = text_block_h + 2.0 * eff_my

    w_pt = total_w_mm * PT_PER_MM
    h_pt = total_h_mm * PT_PER_MM
    sw_pt = 0.25 * PT_PER_MM

    svg = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": f"{w_pt:.4f}",
        "height": f"{h_pt:.4f}",
        "viewBox": f"0 0 {w_pt:.4f} {h_pt:.4f}",
    })

    g_corte = ET.SubElement(svg, "g", {"id": "capa_corte_stencil_texto"})
    cut_paths = 0

    if include_frame:
        ET.SubElement(g_corte, "path", {
            "d": rect_to_subpath_pt(0.0, 0.0, total_w_mm, total_h_mm, r_mm=min(4.0, total_h_mm * 0.15)),
            "fill": COLOR_CORTE,
            "fill-opacity": "0.08",
            "stroke": COLOR_CORTE,
            "stroke-width": f"{sw_pt:.4f}",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        })
        cut_paths += 1
        if include_holes and eff_mx >= 10.0:
            hole_x = min(7.0, eff_mx * 0.45)
            for cx_hole in (hole_x, total_w_mm - hole_x):
                ET.SubElement(g_corte, "path", {
                    "d": _circle_subpath_pt(cx_hole, total_h_mm / 2.0, 2.0),
                    "fill": COLOR_CORTE,
                    "fill-opacity": "0.14",
                    "stroke": COLOR_CORTE,
                    "stroke-width": f"{sw_pt:.4f}",
                })
                cut_paths += 1

    for idx, (ln, lw) in enumerate(zip(lines, line_widths)):
        x_cur = (total_w_mm - lw) / 2.0
        y_cur = eff_my + idx * (h_mm + gap_y)
        for ch in ln:
            if ch in font:
                for sp in font[ch]:
                    ET.SubElement(g_corte, "path", {
                        "d": _scale_subpath_pt(sp, x_cur, y_cur, char_w, h_mm),
                        "fill": COLOR_CORTE,
                        "fill-opacity": "0.22",
                        "stroke": COLOR_CORTE,
                        "stroke-width": f"{sw_pt:.4f}",
                        "stroke-linecap": "round",
                        "stroke-linejoin": "round",
                    })
                    cut_paths += 1
            x_cur += char_w + gap_x

    if include_pen_label:
        g_pen = ET.SubElement(svg, "g", {"id": "capa_plumon_etiqueta"})
        label_text = f"{meta['code']} {meta['base']} H:{h_mm:.0f}MM"
        pen_paths = text_to_path_d_list(
            label_text,
            x_mm=max(4.0, eff_mx * 0.6),
            y_top_mm=2.2,
            height_mm=3.6,
        )
        for d_pen in pen_paths:
            ET.SubElement(g_pen, "path", {
                "d": d_pen,
                "fill": COLOR_PLUMON,
                "fill-opacity": "0.03",
                "stroke": COLOR_PLUMON,
                "stroke-width": f"{0.35 * PT_PER_MM:.4f}",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            })

    ET.indent(svg, space="  ")
    svg_str = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(svg, encoding="unicode")

    return {
        "svg": svg_str,
        "font_id": font_id,
        "font_name": meta["name"],
        "total_w_mm": round(total_w_mm, 2),
        "total_h_mm": round(total_h_mm, 2),
        "bridge_width_mm": round(bwx * ASPECT_RATIO * h_mm, 2),
        "cut_paths": cut_paths,
        "filename": f"stencil_{font_id}_{int(round(h_mm))}mm_cricut.svg",
    }
