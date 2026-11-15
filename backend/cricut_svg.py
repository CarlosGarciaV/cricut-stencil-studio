"""
Generador de archivos SVG 100% compatibles con Cricut Design Space (escala 1:1 a 72 DPI).
Cumple con:
1. Factor PT_PER_MM = 72.0 / 25.4 sin sufijos de unidad en width/height/viewBox.
2. Separación de capas por atributo `fill` hexadecimal (#E74C3C corte, #2980B9 plumón).
   Nunca usa fill="none".
3. Geometría 100% en <path d="..."> con coordenadas absolutas y sin transform.
"""

import math
import xml.etree.ElementTree as ET
from typing import List, Sequence, Tuple

from shapely.geometry import MultiPolygon, Polygon

from backend.hershey_font import PT_PER_MM, text_to_path_d_list

COLOR_CORTE = "#E74C3C"
COLOR_PLUMON = "#2980B9"


def rect_to_subpath_pt(
    x_mm: float,
    y_mm: float,
    w_mm: float,
    h_mm: float,
    r_mm: float = 0.0,
) -> str:
    """Genera un sub-path cerrado M...Z para un rectángulo (opcionalmente redondeado) en 72 DPI."""
    x, y, w, h, r = [v * PT_PER_MM for v in (x_mm, y_mm, w_mm, h_mm, r_mm)]
    if r <= 0:
        return f"M {x:.4f},{y:.4f} H {x+w:.4f} V {y+h:.4f} H {x:.4f} Z"
    r = min(r, w / 2.0, h / 2.0)
    return (
        f"M {x+r:.4f},{y:.4f} "
        f"H {x+w-r:.4f} A {r:.4f},{r:.4f} 0 0 1 {x+w:.4f},{y+r:.4f} "
        f"V {y+h-r:.4f} A {r:.4f},{r:.4f} 0 0 1 {x+w-r:.4f},{y+h:.4f} "
        f"H {x+r:.4f} A {r:.4f},{r:.4f} 0 0 1 {x:.4f},{y+h-r:.4f} "
        f"V {y+r:.4f} A {r:.4f},{r:.4f} 0 0 1 {x+r:.4f},{y:.4f} Z"
    )


def ring_to_smooth_subpath_pt(
    coords_mm: Sequence[Tuple[float, float]],
    smoothness: float = 0.25,
) -> str:
    """
    Convierte un anillo cerrado de coordenadas en mm a un sub-path SVG M ... C ... Z
    en puntos PostScript (72 DPI).
    Si smoothness == 0, emite segmentos rectos L.
    Si smoothness > 0, aplica tangentes tipo Catmull-Rom para curvas Bézier cúbicas suaves.
    """
    pts = list(coords_mm)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return ""

    # Escalar a puntos PostScript (72 DPI)
    P = [(x * PT_PER_MM, y * PT_PER_MM) for (x, y) in pts]

    if smoothness <= 1e-4:
        cmds = [f"M {P[0][0]:.4f},{P[0][1]:.4f}"]
        for px, py in P[1:]:
            cmds.append(f"L {px:.4f},{py:.4f}")
        cmds.append("Z")
        return " ".join(cmds)

    # Catmull-Rom to Cubic Bezier
    tension = max(0.0, min(0.5, smoothness))
    cmds = [f"M {P[0][0]:.4f},{P[0][1]:.4f}"]
    for i in range(n):
        p0 = P[(i - 1) % n]
        p1 = P[i]
        p2 = P[(i + 1) % n]
        p3 = P[(i + 2) % n]

        cp1x = p1[0] + (p2[0] - p0[0]) * tension / 3.0
        cp1y = p1[1] + (p2[1] - p0[1]) * tension / 3.0
        cp2x = p2[0] - (p3[0] - p1[0]) * tension / 3.0
        cp2y = p2[1] - (p3[1] - p1[1]) * tension / 3.0

        cmds.append(
            f"C {cp1x:.4f},{cp1y:.4f} {cp2x:.4f},{cp2y:.4f} {p2[0]:.4f},{p2[1]:.4f}"
        )
    cmds.append("Z")
    return " ".join(cmds)


def geometry_to_subpaths_pt(geom, smoothness: float = 0.25) -> List[str]:
    """Convierte un Polygon o MultiPolygon de Shapely (en mm) a una lista de sub-paths SVG."""
    subpaths: List[str] = []
    if geom is None or geom.is_empty:
        return subpaths

    polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms) if isinstance(geom, MultiPolygon) else []
    for poly in polys:
        if poly.is_empty or poly.area < 1e-4:
            continue
        ext = ring_to_smooth_subpath_pt(poly.exterior.coords, smoothness=smoothness)
        if ext:
            subpaths.append(ext)
        for interior in poly.interiors:
            hole = ring_to_smooth_subpath_pt(interior.coords, smoothness=smoothness)
            if hole:
                subpaths.append(hole)
    return subpaths


def registration_marks_subpaths_pt(
    total_w_mm: float,
    total_h_mm: float,
    margin_mm: float,
) -> List[str]:
    """
    Genera marcas de registro en las 4 esquinas del margen (cruces/escuadras de corte)
    para alinear las capas del esténcil al pintar con spray.
    """
    if margin_mm < 5.0:
        return []

    arm = min(5.0, margin_mm * 0.45)
    thick = 1.2
    offset = max(2.0, (margin_mm - arm) * 0.45)
    marks: List[str] = []

    # 4 esquinas: L-shape construida con dos rectángulos o polígono en L
    corners = [
        # (cx, cy, dx_sign, dy_sign)
        (offset, offset, 1, 1),
        (total_w_mm - offset, offset, -1, 1),
        (offset, total_h_mm - offset, 1, -1),
        (total_w_mm - offset, total_h_mm - offset, -1, -1),
    ]
    for cx, cy, sx, sy in corners:
        # Polígono en forma de L
        pts = [
            (cx, cy),
            (cx + sx * arm, cy),
            (cx + sx * arm, cy + sy * thick),
            (cx + sx * thick, cy + sy * thick),
            (cx + sx * thick, cy + sy * arm),
            (cx, cy + sy * arm),
        ]
        sub = ring_to_smooth_subpath_pt(pts, smoothness=0.0)
        if sub:
            marks.append(sub)

    return marks


def build_cricut_stencil_svg(
    stencil_sheet_geom,
    cutout_geom,
    total_w_mm: float,
    total_h_mm: float,
    margin_mm: float,
    layer_index: int,
    total_layers: int,
    color_hex: str,
    smoothness: float = 0.25,
    include_frame: bool = True,
    include_registration: bool = True,
    include_pen_label: bool = True,
) -> str:
    """
    Construye el XML SVG completo para una capa de esténcil compatible con Cricut Design Space.
    """
    w_pt = total_w_mm * PT_PER_MM
    h_pt = total_h_mm * PT_PER_MM

    svg = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": f"{w_pt:.4f}",
        "height": f"{h_pt:.4f}",
        "viewBox": f"0 0 {w_pt:.4f} {h_pt:.4f}",
    })

    # =========================================================================
    # CAPA 1: CORTE (#E74C3C)
    # =========================================================================
    grupo_corte = ET.SubElement(svg, "g", {"id": "capa_corte"})
    cut_subpaths: List[str] = []

    if include_frame and stencil_sheet_geom is not None and not stencil_sheet_geom.is_empty:
        # Emitimos el contorno exterior del marco + los recortes interiores (y puentes ya fusionados)
        cut_subpaths.extend(geometry_to_subpaths_pt(stencil_sheet_geom, smoothness=smoothness))
        if include_registration:
            cut_subpaths.extend(registration_marks_subpaths_pt(total_w_mm, total_h_mm, margin_mm))
    else:
        # Solo contornos del diseño
        cut_subpaths.extend(geometry_to_subpaths_pt(cutout_geom, smoothness=smoothness))

    if cut_subpaths:
        ET.SubElement(grupo_corte, "path", {
            "d": " ".join(cut_subpaths),
            "fill": COLOR_CORTE,
            "fill-opacity": "0.18",
            "fill-rule": "evenodd",
            "stroke": COLOR_CORTE,
            "stroke-width": f"{0.25 * PT_PER_MM:.4f}",
        })

    # =========================================================================
    # CAPA 2: PLUMÓN (#2980B9) - Etiqueta de capa y color
    # =========================================================================
    if include_pen_label and include_frame and margin_mm >= 6.0:
        grupo_plumon = ET.SubElement(svg, "g", {"id": "capa_plumon"})
        label_text = f"CAPA {layer_index}/{total_layers} {color_hex.upper()}"
        text_h_mm = min(4.2, max(2.8, margin_mm * 0.4))
        text_x_mm = margin_mm + 4.0
        text_y_mm = total_h_mm - margin_mm + (margin_mm - text_h_mm) * 0.5
        d_list = text_to_path_d_list(label_text, text_x_mm, text_y_mm, height_mm=text_h_mm)
        if d_list:
            ET.SubElement(grupo_plumon, "path", {
                "d": " ".join(d_list),
                "fill": COLOR_PLUMON,
                "stroke": COLOR_PLUMON,
                "stroke-width": f"{0.3 * PT_PER_MM:.4f}",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            })

    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    return ET.tostring(svg, encoding="unicode", xml_declaration=True)
