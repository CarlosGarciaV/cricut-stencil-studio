import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from backend.hershey_font import PT_PER_MM
from backend.main import app
from backend.vectorizer import build_rounded_frame_polygon, detect_and_bridge_islands

client = TestClient(app)


def _assert_cricut_svg_compliant(svg_str: str, expected_w_mm: float, expected_h_mm: float):
    assert 'fill="none"' not in svg_str
    assert "transform=" not in svg_str

    root = ET.fromstring(svg_str)
    w_attr = root.attrib["width"]
    h_attr = root.attrib["height"]
    vb_attr = root.attrib["viewBox"]

    # Sin sufijos de unidad
    for val in (w_attr, h_attr):
        assert re.fullmatch(r"\d+\.\d+", val), f"Atributo con sufijo o formato inválido: {val}"

    expected_w_pt = expected_w_mm * PT_PER_MM
    expected_h_pt = expected_h_mm * PT_PER_MM
    assert abs(float(w_attr) - expected_w_pt) < 0.05
    assert abs(float(h_attr) - expected_h_pt) < 0.05
    assert vb_attr == f"0 0 {w_attr} {h_attr}"

    # Sin primitivas ni <text>
    forbidden_tags = {"rect", "circle", "ellipse", "line", "polygon", "polyline", "text"}
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        assert tag not in forbidden_tags, f"Elemento prohibido encontrado: <{tag}>"

    # Capas esperadas por fill
    fills = {elem.attrib.get("fill") for elem in root.iter() if elem.tag.endswith("path")}
    assert "#E74C3C" in fills
    assert "#2980B9" in fills


def test_island_detection_and_bridge():
    frame = build_rounded_frame_polygon(100.0, 100.0, corner_radius_mm=3.0)
    # Recorte en forma de anillo (crea una isla central de 20x20 mm)
    outer_cut = Polygon([(20, 20), (80, 20), (80, 80), (20, 80)])
    inner_island = Polygon([(40, 40), (60, 40), (60, 60), (40, 60)])
    ring_cutout = outer_cut.difference(inner_island)

    sheet, updated_cutout, islands, bridges = detect_and_bridge_islands(
        frame, ring_cutout, auto_bridges=True, bridge_width_mm=3.0
    )
    assert islands == 1
    assert bridges == 1
    assert isinstance(sheet, Polygon), "Después del puente, la lámina debe ser un único polígono conectado"


def test_end_to_end_sample_tree():
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "arbol_flores.jpg"
    assert sample_path.exists()

    with open(sample_path, "rb") as f:
        res = client.post(
            "/api/analyze",
            files={"file": ("arbol_flores.jpg", f, "image/jpeg")},
            data={"num_colors": "5", "blur_strength": "1"},
        )
    assert res.status_code == 200
    data = res.json()
    assert len(data["palette"]) == 5
    image_id = data["image_id"]

    layers_cfg = [
        {"cluster_ids": [c["id"]], "hex": c["hex"], "enabled": True}
        for c in data["palette"]
    ]

    gen_res = client.post(
        "/api/generate",
        data={
            "image_id": image_id,
            "layers_config": json.dumps(layers_cfg),
            "layer_mode": "stacked",
            "art_width_mm": "196.0",
            "margin_mm": "12.0",
            "min_area_mm2": "4.0",
            "simplify_mm": "0.35",
            "smoothness": "0.25",
            "auto_bridges": "true",
            "bridge_width_mm": "2.5",
            "include_frame": "true",
            "include_registration": "true",
            "include_pen_label": "true",
        },
    )
    assert gen_res.status_code == 200
    gen_data = gen_res.json()
    assert len(gen_data["layers"]) == 5

    for layer in gen_data["layers"]:
        _assert_cricut_svg_compliant(
            layer["svg"],
            expected_w_mm=gen_data["total_w_mm"],
            expected_h_mm=gen_data["total_h_mm"],
        )

    zip_res = client.get(f"/api/download/{gen_data['job_id']}")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        names = zf.namelist()
        assert "LEEME_CRICUT.txt" in names
        assert len([n for n in names if n.endswith(".svg")]) == 5


def test_presimplified_exact_png():
    import numpy as np
    from PIL import Image

    # Crear PNG plano de 4 colores exactos (sin anti-aliasing)
    arr = np.zeros((120, 120, 3), dtype=np.uint8)
    arr[:, :] = (255, 255, 255)          # Blanco
    arr[10:55, 10:55] = (231, 76, 60)    # Rojo #E74C3C
    arr[10:55, 65:110] = (41, 128, 185)  # Azul #2980B9
    arr[65:110, 10:110] = (39, 174, 96)  # Verde #27AE60

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/analyze",
        files={"file": ("flat.png", buf, "image/png")},
        data={"skip_simplification": "true"},
    )
    assert res.status_code == 200
    data = res.json()
    detected_hexes = {c["hex"] for c in data["palette"]}
    assert detected_hexes == {"#FFFFFF", "#E74C3C", "#2980B9", "#27AE60"}

    layers_cfg = [
        {"cluster_ids": [c["id"]], "hex": c["hex"], "enabled": True}
        for c in data["palette"]
    ]
    gen_res = client.post(
        "/api/generate",
        data={
            "image_id": data["image_id"],
            "layers_config": json.dumps(layers_cfg),
            "layer_mode": "knockout",
            "art_width_mm": "120.0",
            "margin_mm": "10.0",
        },
    )
    assert gen_res.status_code == 200
    gen_data = gen_res.json()
    assert len(gen_data["layers"]) == 4
    for layer in gen_data["layers"]:
        _assert_cricut_svg_compliant(
            layer["svg"],
            expected_w_mm=gen_data["total_w_mm"],
            expected_h_mm=gen_data["total_h_mm"],
        )


def test_presimplified_sample_jpg():
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "arbol_flores.jpg"
    assert sample_path.exists()

    with open(sample_path, "rb") as f:
        res = client.post(
            "/api/analyze",
            files={"file": ("arbol_flores.jpg", f, "image/jpeg")},
            data={"skip_simplification": "true", "color_tolerance": "22.0"},
        )
    assert res.status_code == 200
    data = res.json()
    # Debe detectar una paleta limpia (entre 4 y 10 colores) sin explotar por compresión JPG
    assert 4 <= len(data["palette"]) <= 10


def test_stencil_fonts_catalog_and_svg_generation():
    cat_res = client.get("/api/stencil-fonts")
    assert cat_res.status_code == 200
    cat_data = cat_res.json()
    font_ids = [f["id"] for f in cat_data["fonts"]]
    assert font_ids == [
        "tech_continua",
        "tech_doble_puente",
        "retro_continua",
        "retro_doble_puente",
    ]

    for fid in font_ids:
        res = client.post(
            "/api/stencil-text",
            data={
                "text": "ABDOPQR 0689\nMODULO-A08",
                "font_id": fid,
                "height_mm": "24",
                "bridge_pct": "15",
                "margin_x_mm": "16",
                "margin_y_mm": "11.8",
                "include_frame": "true",
                "include_holes": "true",
                "include_pen_label": "true",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["cut_paths"] > 10
        assert abs(data["bridge_width_mm"] - 2.4) < 0.05
        _assert_cricut_svg_compliant(
            data["svg"],
            expected_w_mm=data["total_w_mm"],
            expected_h_mm=data["total_h_mm"],
        )
        root = ET.fromstring(data["svg"])
        for elem in root.iter():
            if elem.tag.endswith("path") and elem.attrib.get("fill") == "#E74C3C":
                assert elem.attrib["d"].strip().endswith("Z"), f"Corte abierto en {fid}"


