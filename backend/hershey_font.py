"""
Motor de tipografía de un solo trazo continuo (G1/C1) para capa Plumón (#2980B9)
en Cricut Design Space, basado en MONO_TECH_SOBRIA.
"""

import math
from typing import List, Tuple

PT_PER_MM = 72.0 / 25.4


def build_smooth_path(
    pts: List[Tuple[float, float, float]],
    closed: bool = False,
    aspect: float = 0.6667,
) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """
    Convierte una secuencia de puntos de control [(x, y, r), ...] en coordenadas
    normalizadas [0, 1] x [0, 1] a una lista de comandos absolutos normalizados
    [('M', [(x, y)]), ('L', [(x, y)]), ('C', [(x1, y1), (x2, y2), (x, y)]), ('Z', [])].
    """
    P = [(x * aspect, y, max(0.02, r) * aspect) for (x, y, r) in pts]
    n = len(P)
    if n < 2:
        return []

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

    def norm_pt(X: float, Y: float) -> Tuple[float, float]:
        return (X / aspect, Y)

    def emit_corner(cmds, curr_x, curr_y, i):
        di = d[i]
        theta = thetas[i]
        if di < 1e-5 or theta >= math.pi - 1e-4:
            if math.hypot(P[i][0] - curr_x, P[i][1] - curr_y) > 1e-4:
                cmds.append(("L", [norm_pt(P[i][0], P[i][1])]))
            return P[i][0], P[i][1]
        ux, uy = u_vecs[i]
        vx, vy = v_vecs[i]
        tin_x, tin_y = P[i][0] + di * ux, P[i][1] + di * uy
        tout_x, tout_y = P[i][0] + di * vx, P[i][1] + di * vy
        if math.hypot(tin_x - curr_x, tin_y - curr_y) > 1e-4:
            cmds.append(("L", [norm_pt(tin_x, tin_y)]))
        alpha = math.pi - theta
        R = di * math.tan(theta / 2.0)
        kappa = (4.0 / 3.0) * math.tan(alpha / 4.0) * R
        cp1_x, cp1_y = tin_x - kappa * ux, tin_y - kappa * uy
        cp2_x, cp2_y = tout_x - kappa * vx, tout_y - kappa * vy
        cmds.append(("C", [norm_pt(cp1_x, cp1_y), norm_pt(cp2_x, cp2_y), norm_pt(tout_x, tout_y)]))
        return tout_x, tout_y

    cmds = []
    if not closed:
        cmds.append(("M", [norm_pt(P[0][0], P[0][1])]))
        curr_x, curr_y = P[0][0], P[0][1]
        for i in range(1, n - 1):
            curr_x, curr_y = emit_corner(cmds, curr_x, curr_y, i)
        if math.hypot(P[-1][0] - curr_x, P[-1][1] - curr_y) > 1e-4:
            cmds.append(("L", [norm_pt(P[-1][0], P[-1][1])]))
    else:
        d0 = d[0]
        if d0 > 1e-5 and thetas[0] < math.pi - 1e-4:
            vx, vy = v_vecs[0]
            start_x, start_y = P[0][0] + d0 * vx, P[0][1] + d0 * vy
        else:
            start_x, start_y = P[0][0], P[0][1]
        cmds.append(("M", [norm_pt(start_x, start_y)]))
        curr_x, curr_y = start_x, start_y
        for step in range(1, n + 1):
            i = step % n
            curr_x, curr_y = emit_corner(cmds, curr_x, curr_y, i)
        cmds.append(("Z", []))

    return cmds


def _build_font_glyphs():
    rc = 0.16
    rb = 0.28
    ru = 0.12

    raw = {
        'A': ([(0.0, 1.0, 0), (0.45, 0.0, 0.12), (0.55, 0.0, 0.12),
               (0.76, 0.58, ru), (0.24, 0.58, ru), (0.24, 0.63, ru),
               (0.78, 0.63, ru), (1.0, 1.0, 0)], False),
        'B': ([(0.0, 1.0, 0), (0.0, 0.0, rc), (0.92, 0.0, rb), (0.92, 0.46, rb),
               (0.16, 0.46, ru), (0.16, 0.51, ru), (1.0, 0.51, rb), (1.0, 1.0, rb),
               (0.0, 1.0, 0)], False),
        'C': ([(0.96, 0.22, 0), (0.96, 0.0, rb), (0.0, 0.0, rb),
               (0.0, 1.0, rb), (0.96, 1.0, rb), (0.96, 0.78, 0)], False),
        'D': ([(0.0, 1.0, 0), (0.0, 0.0, rc), (1.0, 0.0, rb * 1.2),
               (1.0, 1.0, rb * 1.2), (0.0, 1.0, 0)], False),
        'E': ([(0.96, 0.0, 0), (0.0, 0.0, rc), (0.0, 0.45, ru),
               (0.76, 0.45, ru), (0.76, 0.55, ru), (0.0, 0.55, ru),
               (0.0, 1.0, rc), (0.98, 1.0, 0)], False),
        'F': ([(0.0, 1.0, 0), (0.0, 0.55, ru), (0.76, 0.55, ru),
               (0.76, 0.45, ru), (0.0, 0.45, ru), (0.0, 0.0, rc),
               (0.98, 0.0, 0)], False),
        'G': ([(0.96, 0.20, 0), (0.96, 0.0, rb), (0.0, 0.0, rb),
               (0.0, 1.0, rb), (1.0, 1.0, rb), (1.0, 0.52, rc),
               (0.46, 0.52, 0)], False),
        'H': ([(0.0, 0.0, 0), (0.0, 1.0, ru), (0.10, 1.0, ru),
               (0.10, 0.50, 0.10), (0.90, 0.50, 0.10), (0.90, 1.0, ru),
               (1.0, 1.0, ru), (1.0, 0.0, 0)], False),
        'I': ([(0.50, 0.0, 0), (0.50, 1.0, 0)], False),
        'J': ([(0.04, 0.70, 0), (0.04, 1.0, rb), (0.92, 1.0, rb), (0.92, 0.0, 0)], False),
        'K': ([(0.0, 0.0, 0), (0.0, 1.0, ru), (0.10, 1.0, ru),
               (0.10, 0.52, 0.10), (0.92, 0.0, ru), (0.98, 0.05, ru),
               (0.28, 0.50, 0.12), (0.98, 1.0, 0)], False),
        'L': ([(0.0, 0.0, 0), (0.0, 1.0, rc * 1.2), (0.96, 1.0, 0)], False),
        'M': ([(0.0, 1.0, 0), (0.0, 0.0, 0.12), (0.50, 0.62, 0.12),
               (1.0, 0.0, 0.12), (1.0, 1.0, 0)], False),
        'N': ([(0.0, 1.0, 0), (0.0, 0.0, 0.12), (1.0, 1.0, 0.12), (1.0, 0.0, 0)], False),
        'O': ([(0.0, 0.0, rb * 1.15), (1.0, 0.0, rb * 1.15),
               (1.0, 1.0, rb * 1.15), (0.0, 1.0, rb * 1.15)], True),
        'P': ([(0.0, 1.0, 0), (0.0, 0.0, rc), (1.0, 0.0, rb),
               (1.0, 0.54, rb), (0.0, 0.54, 0)], False),
        'Q': ([(0.58, 0.72, 0), (1.0, 1.02, 0.08), (0.88, 1.02, 0.12),
               (0.76, 0.98, 0.22), (0.0, 1.0, rb * 1.1), (0.0, 0.0, rb * 1.1),
               (1.0, 0.0, rb * 1.1), (1.0, 0.88, rb * 0.9), (0.84, 0.96, 0)], False),
        'R': ([(0.0, 1.0, 0), (0.0, 0.0, rc), (1.0, 0.0, rb),
               (1.0, 0.50, rb), (0.16, 0.50, 0.12), (0.54, 0.53, 0.16),
               (1.0, 1.0, 0)], False),
        'S': ([(0.96, 0.20, 0), (0.96, 0.0, rb), (0.0, 0.0, rb),
               (0.0, 0.48, rb), (1.0, 0.52, rb), (1.0, 1.0, rb),
               (0.0, 1.0, rb), (0.0, 0.80, 0)], False),
        'T': ([(0.0, 0.0, 0), (1.0, 0.0, ru), (1.0, 0.06, ru),
               (0.50, 0.06, 0.10), (0.50, 1.0, 0)], False),
        'U': ([(0.0, 0.0, 0), (0.0, 1.0, rb * 1.2), (1.0, 1.0, rb * 1.2), (1.0, 0.0, 0)], False),
        'V': ([(0.0, 0.0, 0), (0.50, 1.0, 0.12), (1.0, 0.0, 0)], False),
        'W': ([(0.0, 0.0, 0), (0.22, 1.0, 0.14), (0.50, 0.35, 0.14),
               (0.78, 1.0, 0.14), (1.0, 0.0, 0)], False),
        'X': ([(0.0, 0.0, 0), (0.47, 0.50, 0.10), (0.0, 0.97, 0.06),
               (0.05, 1.0, 0.06), (0.95, 0.0, 0.06), (1.0, 0.03, 0.06),
               (0.53, 0.50, 0.10), (1.0, 1.0, 0)], False),
        'Y': ([(0.0, 0.0, 0), (0.48, 0.48, 0.14), (0.94, 0.0, 0.06),
               (1.0, 0.04, 0.08), (0.08, 1.0, 0)], False),
        'Z': ([(0.0, 0.0, 0), (1.0, 0.0, 0.14), (0.0, 1.0, 0.14), (1.0, 1.0, 0)], False),
        '0': ([(0.14, 0.84, 0), (0.86, 0.16, 0.18), (0.86, 0.0, rb * 0.9),
               (0.0, 0.0, rb * 1.15), (0.0, 1.0, rb * 1.15), (1.0, 1.0, rb * 1.15),
               (1.0, 0.0, rb * 1.15), (0.82, 0.0, 0)], False),
        '1': ([(0.18, 0.25, 0), (0.56, 0.0, 0.12), (0.56, 1.0, 0)], False),
        '2': ([(0.04, 0.24, 0), (0.04, 0.0, rb), (1.0, 0.0, rb),
               (1.0, 0.42, 0.28), (0.0, 1.0, 0.14), (1.0, 1.0, 0)], False),
        '3': ([(0.04, 0.18, 0), (0.04, 0.0, rb), (0.96, 0.0, rb),
               (0.96, 0.46, rb), (0.32, 0.46, ru), (0.32, 0.52, ru),
               (1.0, 0.52, rb), (1.0, 1.0, rb), (0.02, 1.0, rb), (0.02, 0.80, 0)], False),
        '4': ([(0.06, 0.0, 0), (0.06, 0.58, rc), (0.82, 0.58, rc),
               (0.80, 0.0, ru), (0.92, 0.0, ru), (0.92, 1.0, 0)], False),
        '5': ([(0.96, 0.0, 0), (0.04, 0.0, rc), (0.04, 0.46, rc),
               (1.0, 0.46, rb), (1.0, 1.0, rb), (0.02, 1.0, rb), (0.02, 0.80, 0)], False),
        '6': ([(0.92, 0.16, 0), (0.92, 0.0, rb), (0.0, 0.0, rb * 1.1),
               (0.0, 1.0, rb * 1.1), (1.0, 1.0, rb), (1.0, 0.48, rb),
               (0.04, 0.48, 0)], False),
        '7': ([(0.0, 0.0, 0), (1.0, 0.0, 0.16), (0.34, 1.0, 0)], False),
        '8': ([(0.04, 0.24, rb), (0.04, 0.0, rb), (0.96, 0.0, rb),
               (0.96, 0.46, rb), (0.0, 0.54, rb), (0.0, 1.0, rb),
               (1.0, 1.0, rb), (1.0, 0.54, rb), (0.04, 0.46, rb)], True),
        '9': ([(0.96, 0.52, 0), (0.0, 0.52, rb), (0.0, 0.0, rb),
               (1.0, 0.0, rb), (1.0, 1.0, rb * 1.1), (0.08, 1.0, rb),
               (0.08, 0.84, 0)], False),
        '-': ([(0.15, 0.50, 0), (0.85, 0.50, 0)], False),
        '.': ([(0.42, 0.88, 0.1), (0.58, 0.88, 0.1), (0.58, 1.0, 0.1), (0.42, 1.0, 0.1)], True),
        '/': ([(0.12, 1.0, 0), (0.88, 0.0, 0)], False),
        '+': ([(0.15, 0.50, 0), (0.85, 0.50, 0.06), (0.85, 0.46, 0.06),
               (0.52, 0.46, 0.06), (0.52, 0.18, 0.06), (0.47, 0.18, 0.06), (0.47, 0.82, 0)], False),
    }

    glyphs = {ch: build_smooth_path(pts, closed=closed) for ch, (pts, closed) in raw.items()}

    # Dos puntos ':'
    colon_top = build_smooth_path([(0.40, 0.24, 0.12), (0.60, 0.24, 0.12), (0.60, 0.38, 0.12), (0.40, 0.38, 0.12)], closed=True)
    colon_bot = build_smooth_path([(0.40, 0.66, 0.12), (0.60, 0.66, 0.12), (0.60, 0.80, 0.12), (0.40, 0.80, 0.12)], closed=True)
    glyphs[':'] = colon_top + colon_bot

    # Símbolo '#' en trazo abierto
    glyphs['#'] = [
        ("M", [(0.32, 0.10)]), ("L", [(0.22, 0.90)]),
        ("M", [(0.78, 0.10)]), ("L", [(0.68, 0.90)]),
        ("M", [(0.08, 0.35)]), ("L", [(0.92, 0.35)]),
        ("M", [(0.08, 0.65)]), ("L", [(0.92, 0.65)]),
    ]
    return glyphs


GLYPHS = _build_font_glyphs()


def text_to_path_d_list(
    text: str,
    x_mm: float,
    y_top_mm: float,
    height_mm: float = 4.0,
) -> List[str]:
    """
    Convierte una cadena de texto en una lista de strings `d` de SVG
    escalados directamente a puntos PostScript (72 DPI / PT_PER_MM).
    """
    char_w_mm = height_mm * (2.0 / 3.0)
    spacing_mm = height_mm * 0.24
    cursor_x = x_mm
    paths: List[str] = []

    for ch in text.upper():
        if ch == ' ':
            cursor_x += char_w_mm * 0.75 + spacing_mm
            continue
        cmds = GLYPHS.get(ch)
        if cmds:
            tokens: List[str] = []
            for op, pts in cmds:
                if op == 'Z':
                    tokens.append('Z')
                else:
                    scaled = [
                        f"{(cursor_x + nx * char_w_mm) * PT_PER_MM:.4f},{(y_top_mm + ny * height_mm) * PT_PER_MM:.4f}"
                        for (nx, ny) in pts
                    ]
                    tokens.append(f"{op} {' '.join(scaled)}")
            paths.append(" ".join(tokens))
        cursor_x += char_w_mm + spacing_mm

    return paths
