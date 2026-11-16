"""
Motor de segmentación de color (K-Means en espacio CIE LAB), vectorización de contornos,
detección de islas flotantes y generación automática de puentes para esténciles Cricut.
"""

import base64
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import nearest_points, unary_union


@dataclass
class ColorCluster:
    id: int
    hex: str
    rgb: Tuple[int, int, int]
    area_pct: float
    luminance: float


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _relative_luminance(rgb: Tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def load_and_preprocess_image(
    image_bytes: bytes,
    blur_strength: int = 2,
    max_dim_px: int = 900,
) -> Tuple[np.ndarray, int, int]:
    """
    Carga la imagen desde bytes, la redimensiona proporcionalmente si supera max_dim_px,
    y aplica un pre-suavizado preservando bordes (Bilateral + Median) para eliminar ruido fotográfico.
    Retorna (img_bgr, orig_w, orig_h).
    """
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    orig_w, orig_h = pil_img.size
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    scale = min(1.0, max_dim_px / float(max(h, w)))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if blur_strength > 0:
        d = 5 + blur_strength * 2
        sigma = 25 + blur_strength * 20
        bgr = cv2.bilateralFilter(bgr, d=d, sigmaColor=sigma, sigmaSpace=sigma)
        if blur_strength >= 2:
            k = 3 if blur_strength < 4 else 5
            bgr = cv2.medianBlur(bgr, k)

    return bgr, orig_w, orig_h


def quantize_colors_lab(
    bgr: np.ndarray,
    num_colors: int = 5,
) -> Tuple[np.ndarray, List[ColorCluster]]:
    """
    Cuantiza la imagen en `num_colors` usando K-Means en espacio CIE LAB.
    Retorna (labels_2d, clusters_ordenados_por_luminancia_desc).
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)

    k = max(2, min(12, int(num_colors)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers_lab = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    centers_lab_u8 = np.clip(centers_lab, 0, 255).astype(np.uint8).reshape(1, k, 3)
    centers_bgr = cv2.cvtColor(centers_lab_u8, cv2.COLOR_LAB2BGR).reshape(k, 3)

    labels_2d = labels.reshape(h, w)
    total_pixels = float(h * w)

    clusters: List[ColorCluster] = []
    for idx in range(k):
        b, g, r = [int(c) for c in centers_bgr[idx]]
        rgb = (r, g, b)
        count = int(np.sum(labels_2d == idx))
        if count == 0:
            continue
        clusters.append(
            ColorCluster(
                id=idx,
                hex=_rgb_to_hex(rgb),
                rgb=rgb,
                area_pct=round((count / total_pixels) * 100.0, 2),
                luminance=_relative_luminance(rgb),
            )
        )

    # Ordenar de más claro (fondo) a más oscuro (detalle), ideal para spray paint
    clusters.sort(key=lambda c: c.luminance, reverse=True)
    return labels_2d, clusters


def extract_presimplified_colors(
    bgr: np.ndarray,
    tolerance_lab: float = 22.0,
    min_pixel_pct: float = 0.5,
    max_colors: int = 16,
) -> Tuple[np.ndarray, List[ColorCluster]]:
    """
    Extrae colores de una imagen ya simplificada sin aplicar K-Means ni suavizado previo.
    - Si la imagen tiene <= max_colors RGB únicos exactos (p. ej. PNG plano), los usa tal cual.
    - Si tiene más (artefactos JPG / anti-aliasing en bordes), agrupa los colores dominantes
      dentro de `tolerance_lab` (distancia euclidiana en CIE LAB) y asigna cada píxel al más cercano.
    """
    h, w = bgr.shape[:2]
    total_pixels = float(h * w)
    flat_bgr = bgr.reshape(-1, 3)

    # Intentar detección exacta primero (con límite de corte rápido en unique)
    # Para no gastar tiempo en fotos enormes, muestreamos si unique > max_colors
    unique_bgr, inverse, counts = np.unique(
        flat_bgr, axis=0, return_inverse=True, return_counts=True
    )

    if len(unique_bgr) <= max_colors:
        labels_2d = inverse.reshape(h, w)
        clusters: List[ColorCluster] = []
        for idx, (b, g, r) in enumerate(unique_bgr):
            pct = (float(counts[idx]) / total_pixels) * 100.0
            if pct < 0.01:
                continue
            rgb = (int(r), int(g), int(b))
            clusters.append(
                ColorCluster(
                    id=idx,
                    hex=_rgb_to_hex(rgb),
                    rgb=rgb,
                    area_pct=round(pct, 2),
                    luminance=_relative_luminance(rgb),
                )
            )
        clusters.sort(key=lambda c: c.luminance, reverse=True)
        return labels_2d, clusters

    # Caso JPG / anti-aliased: pre-agrupar en cubos de 8x8x8 en BGR para obtener candidatos dominantes rápido
    quant_bgr = (flat_bgr // 8) * 8 + 4
    q_unique, q_counts = np.unique(quant_bgr, axis=0, return_counts=True)
    order = np.argsort(-q_counts)

    # Convertir candidatos ordenados por frecuencia a LAB
    cand_bgr_sorted = q_unique[order].astype(np.uint8).reshape(1, -1, 3)
    cand_lab_sorted = cv2.cvtColor(cand_bgr_sorted, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cand_bgr_list = q_unique[order]
    cand_counts = q_counts[order]

    selected_lab: List[np.ndarray] = []
    selected_bgr: List[np.ndarray] = []
    min_pixels = max(1, int(total_pixels * (min_pixel_pct / 100.0)))

    for idx in range(len(cand_lab_sorted)):
        if cand_counts[idx] < min_pixels and len(selected_lab) >= 2:
            break
        c_lab = cand_lab_sorted[idx]
        if not selected_lab:
            selected_lab.append(c_lab)
            selected_bgr.append(cand_bgr_list[idx])
        else:
            dists = [float(np.linalg.norm(c_lab - s)) for s in selected_lab]
            if min(dists) >= float(tolerance_lab):
                selected_lab.append(c_lab)
                selected_bgr.append(cand_bgr_list[idx])
                if len(selected_lab) >= max_colors:
                    break

    # Asignar cada píxel al color dominante más cercano en CIE LAB
    img_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    centers_lab = np.array(selected_lab, dtype=np.float32)  # (K, 3)

    # Calcular distancias por bloques para mantener memoria baja
    k_sel = len(centers_lab)
    labels_flat = np.empty(len(img_lab), dtype=np.int32)
    chunk_size = 200_000
    for start in range(0, len(img_lab), chunk_size):
        chunk = img_lab[start : start + chunk_size]
        diff = chunk[:, None, :] - centers_lab[None, :, :]
        dists_sq = np.sum(diff * diff, axis=2)
        labels_flat[start : start + chunk_size] = np.argmin(dists_sq, axis=1)

    labels_2d = labels_flat.reshape(h, w)

    # Recalcular color mediano real de cada grupo para fidelidad máxima
    clusters = []
    for idx in range(k_sel):
        mask = labels_flat == idx
        count = int(np.sum(mask))
        if count == 0:
            continue
        median_bgr = np.median(flat_bgr[mask], axis=0)
        b, g, r = int(median_bgr[0]), int(median_bgr[1]), int(median_bgr[2])
        rgb = (r, g, b)
        clusters.append(
            ColorCluster(
                id=idx,
                hex=_rgb_to_hex(rgb),
                rgb=rgb,
                area_pct=round((count / total_pixels) * 100.0, 2),
                luminance=_relative_luminance(rgb),
            )
        )

    clusters.sort(key=lambda c: c.luminance, reverse=True)
    return labels_2d, clusters



def encode_quantized_preview_b64(
    labels_2d: np.ndarray,
    clusters: List[ColorCluster],
) -> str:
    """Genera un PNG base64 de la imagen cuantizada."""
    h, w = labels_2d.shape
    out_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in clusters:
        out_rgb[labels_2d == c.id] = c.rgb
    pil_out = Image.fromarray(out_rgb, mode="RGB")
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def mask_to_shapely_mm(
    mask_u8: np.ndarray,
    art_w_mm: float,
    art_h_mm: float,
    offset_x_mm: float,
    offset_y_mm: float,
    min_area_mm2: float = 4.0,
    simplify_mm: float = 0.35,
):
    """
    Convierte una máscara binaria (0/255) a una geometría Shapely (Polygon/MultiPolygon)
    en milímetros, filtrando detalles menores a `min_area_mm2` y simplificando con `simplify_mm`.
    """
    h, w = mask_u8.shape
    sx = art_w_mm / float(w)
    sy = art_h_mm / float(h)

    # Limpieza morfológica ligera para eliminar píxeles sueltos
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(
        clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours or hierarchy is None:
        return Polygon()

    hier = hierarchy[0]
    polys: List[Polygon] = []

    for i, cnt in enumerate(contours):
        # Solo procesar contornos exteriores (parent == -1)
        if hier[i][3] != -1:
            continue
        if len(cnt) < 3:
            continue

        ext_pts = [
            (offset_x_mm + float(pt[0][0]) * sx, offset_y_mm + float(pt[0][1]) * sy)
            for pt in cnt
        ]
        holes: List[List[Tuple[float, float]]] = []

        # Recorrer hijos (huecos interiores)
        child = hier[i][2]
        while child != -1:
            h_cnt = contours[child]
            if len(h_cnt) >= 3:
                hole_pts = [
                    (offset_x_mm + float(pt[0][0]) * sx, offset_y_mm + float(pt[0][1]) * sy)
                    for pt in h_cnt
                ]
                hole_poly = Polygon(hole_pts)
                if not hole_poly.is_valid:
                    hole_poly = hole_poly.buffer(0)
                if hole_poly.area >= min_area_mm2 * 0.6:
                    holes.append(hole_pts)
            child = hier[child][0]

        poly = Polygon(ext_pts, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue

        if isinstance(poly, Polygon):
            candidates = [poly]
        elif isinstance(poly, MultiPolygon):
            candidates = list(poly.geoms)
        else:
            continue

        for p in candidates:
            if p.area >= min_area_mm2:
                if simplify_mm > 0:
                    p = p.simplify(simplify_mm, preserve_topology=True)
                    if not p.is_valid:
                        p = p.buffer(0)
                if not p.is_empty and p.area >= min_area_mm2:
                    polys.append(p)

    if not polys:
        return Polygon()
    merged = unary_union(polys)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged


def detect_and_bridge_islands(
    frame_poly: Polygon,
    cutout_geom,
    auto_bridges: bool = True,
    bridge_width_mm: float = 2.5,
) -> Tuple[object, object, int, int]:
    """
    Calcula la lámina física del esténcil = frame_poly - cutout_geom.
    Detecta islas flotantes (componentes desconectados del marco exterior).
    Si `auto_bridges` es True, conecta cada isla al cuerpo principal con un puente de ancho `bridge_width_mm`.

    Retorna:
      (stencil_sheet_geom, updated_cutout_geom, islands_detected, bridges_added)
    """
    if cutout_geom is None or cutout_geom.is_empty:
        return frame_poly, Polygon(), 0, 0

    sheet = frame_poly.difference(cutout_geom)
    if not sheet.is_valid:
        sheet = sheet.buffer(0)

    if isinstance(sheet, Polygon):
        # Un único polígono conectado al marco exterior: 0 islas flotantes
        return sheet, cutout_geom, 0, 0

    if not isinstance(sheet, MultiPolygon):
        return sheet, cutout_geom, 0, 0

    parts = [p for p in sheet.geoms if not p.is_empty and p.area > 0.05]
    if len(parts) <= 1:
        return sheet, cutout_geom, 0, 0

    # El cuerpo principal es el que toca el borde exterior del marco (o el de mayor área)
    parts.sort(key=lambda p: p.area, reverse=True)
    main_body = parts[0]
    islands = parts[1:]
    islands_detected = len(islands)

    if not auto_bridges or islands_detected == 0:
        return sheet, cutout_geom, islands_detected, 0

    bridges_added = 0
    bridge_geoms = []
    remaining = list(islands)

    # Conectar iterativamente la isla más cercana al cuerpo principal
    while remaining:
        best_idx = 0
        best_dist = float("inf")
        best_pts = None

        for idx, isl in enumerate(remaining):
            d = main_body.distance(isl)
            if d < best_dist:
                best_dist = d
                best_idx = idx
                best_pts = nearest_points(main_body, isl)

        if best_pts is None:
            break

        p1, p2 = best_pts
        # Extender ligeramente los extremos para asegurar unión booleana limpia
        dx = p2.x - p1.x
        dy = p2.y - p1.y
        length = float(np.hypot(dx, dy))
        if length > 1e-6:
            ux, uy = dx / length, dy / length
            ext = 0.4
            line = LineString([
                (p1.x - ux * ext, p1.y - uy * ext),
                (p2.x + ux * ext, p2.y + uy * ext),
            ])
        else:
            line = LineString([(p1.x, p1.y), (p2.x, p2.y)])

        bridge = line.buffer(bridge_width_mm / 2.0, cap_style=2, join_style=2)
        bridge_geoms.append(bridge)
        main_body = unary_union([main_body, remaining.pop(best_idx), bridge])
        bridges_added += 1

    if bridge_geoms:
        all_bridges = unary_union(bridge_geoms)
        updated_cutout = cutout_geom.difference(all_bridges)
        if not updated_cutout.is_valid:
            updated_cutout = updated_cutout.buffer(0)
        updated_sheet = frame_poly.difference(updated_cutout)
        if not updated_sheet.is_valid:
            updated_sheet = updated_sheet.buffer(0)
        return updated_sheet, updated_cutout, islands_detected, bridges_added

    return sheet, cutout_geom, islands_detected, 0


def build_rounded_frame_polygon(
    total_w_mm: float,
    total_h_mm: float,
    corner_radius_mm: float = 3.0,
) -> Polygon:
    """Crea el polígono del marco exterior del esténcil en mm."""
    r = min(corner_radius_mm, total_w_mm / 4.0, total_h_mm / 4.0)
    if r <= 0:
        return box(0.0, 0.0, total_w_mm, total_h_mm)
    return box(r, r, total_w_mm - r, total_h_mm - r).buffer(r, quad_segs=8)
