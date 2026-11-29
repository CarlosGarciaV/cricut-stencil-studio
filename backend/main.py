"""
Servidor FastAPI para Cricut Stencil Studio.
"""

import io
import json
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from shapely.ops import unary_union

from backend.cricut_svg import build_cricut_stencil_svg, geometry_to_subpaths_pt
from backend.hershey_font import PT_PER_MM
from backend.stencil_fonts import (
    STENCIL_FONT_CATALOG,
    SUPPORTED_CHARS,
    build_text_stencil_svg,
)
from backend.vectorizer import (
    build_rounded_frame_polygon,
    detect_and_bridge_islands,
    encode_quantized_preview_b64,
    extract_presimplified_colors,
    load_and_preprocess_image,
    mask_to_shapely_mm,
    quantize_colors_lab,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
SAMPLES_DIR = BASE_DIR / "samples"

app = FastAPI(title="Cricut Stencil Studio", version="0.1.0")

# Almacén en memoria para sesiones recientes
IMAGE_CACHE: Dict[str, dict] = {}
JOB_CACHE: Dict[str, dict] = {}


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = FRONTEND_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend no encontrado")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/sample")
async def get_sample():
    sample_path = SAMPLES_DIR / "arbol_flores.jpg"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Imagen de ejemplo no encontrada")
    return FileResponse(sample_path, media_type="image/jpeg")


@app.post("/api/analyze")
async def analyze_image_endpoint(
    file: Optional[UploadFile] = File(None),
    image_id: Optional[str] = Form(None),
    num_colors: int = Form(5),
    blur_strength: int = Form(2),
    skip_simplification: bool = Form(False),
    color_tolerance: float = Form(22.0),
):
    if file is not None:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="El archivo está vacío")
        image_id = uuid.uuid4().hex[:12]
        IMAGE_CACHE[image_id] = {"bytes": image_bytes, "filename": file.filename or "imagen.png"}
    elif image_id and image_id in IMAGE_CACHE:
        image_bytes = IMAGE_CACHE[image_id]["bytes"]
    else:
        raise HTTPException(status_code=400, detail="Debes subir una imagen o proveer un image_id válido")

    if skip_simplification:
        bgr, orig_w, orig_h = load_and_preprocess_image(image_bytes, blur_strength=0)
        labels_2d, clusters = extract_presimplified_colors(bgr, tolerance_lab=color_tolerance)
    else:
        bgr, orig_w, orig_h = load_and_preprocess_image(image_bytes, blur_strength=blur_strength)
        labels_2d, clusters = quantize_colors_lab(bgr, num_colors=num_colors)

    preview_b64 = encode_quantized_preview_b64(labels_2d, clusters)

    # Guardar resultado de cuantización en caché
    IMAGE_CACHE[image_id].update({
        "labels_2d": labels_2d,
        "clusters": clusters,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "num_colors": len(clusters),
        "blur_strength": 0 if skip_simplification else blur_strength,
        "skip_simplification": skip_simplification,
    })

    return JSONResponse({
        "image_id": image_id,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "aspect_ratio": orig_h / float(orig_w),
        "preview_b64": preview_b64,
        "palette": [
            {
                "id": c.id,
                "hex": c.hex,
                "rgb": list(c.rgb),
                "area_pct": c.area_pct,
                "luminance": round(c.luminance, 2),
            }
            for c in clusters
        ],
    })


@app.post("/api/generate")
async def generate_stencils_endpoint(
    image_id: str = Form(...),
    layers_config: str = Form(...),  # JSON list of {cluster_ids: [int], hex: str, enabled: bool}
    layer_mode: str = Form("stacked"),  # "stacked" | "knockout"
    art_width_mm: float = Form(200.0),
    margin_mm: float = Form(12.0),
    min_area_mm2: float = Form(4.0),
    simplify_mm: float = Form(0.35),
    smoothness: float = Form(0.25),
    auto_bridges: bool = Form(True),
    bridge_width_mm: float = Form(2.5),
    include_frame: bool = Form(True),
    include_registration: bool = Form(True),
    include_pen_label: bool = Form(True),
):
    if image_id not in IMAGE_CACHE or "labels_2d" not in IMAGE_CACHE[image_id]:
        raise HTTPException(status_code=404, detail="Sesión de imagen no encontrada. Analiza la imagen primero.")

    cached = IMAGE_CACHE[image_id]
    labels_2d: np.ndarray = cached["labels_2d"]
    orig_w: int = cached["orig_w"]
    orig_h: int = cached["orig_h"]

    try:
        parsed_layers = json.loads(layers_config)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"layers_config inválido: {exc}")

    active_layers = [l for l in parsed_layers if l.get("enabled", True) and l.get("cluster_ids")]
    if not active_layers:
        raise HTTPException(status_code=400, detail="Debe haber al menos una capa habilitada.")

    art_w_mm = max(20.0, float(art_width_mm))
    art_h_mm = art_w_mm * (orig_h / float(orig_w))

    eff_margin = float(margin_mm) if include_frame else 0.0
    total_w_mm = art_w_mm + 2.0 * eff_margin
    total_h_mm = art_h_mm + 2.0 * eff_margin

    frame_poly = build_rounded_frame_polygon(total_w_mm, total_h_mm, corner_radius_mm=3.0)

    # Construir máscaras individuales por capa activa
    layer_masks: List[np.ndarray] = []
    for layer in active_layers:
        cids = layer["cluster_ids"]
        mask = np.isin(labels_2d, cids).astype(np.uint8) * 255
        layer_masks.append(mask)

    total_layers = len(active_layers)
    generated_layers = []
    composite_paths_svg: List[str] = []

    for idx, layer in enumerate(active_layers):
        color_hex = layer.get("hex", "#000000")

        if layer_mode == "stacked":
            # En modo apilado, la capa i cubre su propio color + todas las capas posteriores (encima)
            combined_mask = np.zeros_like(layer_masks[idx])
            for j in range(idx, total_layers):
                combined_mask = np.maximum(combined_mask, layer_masks[j])
        else:
            combined_mask = layer_masks[idx]

        cutout_geom = mask_to_shapely_mm(
            combined_mask,
            art_w_mm=art_w_mm,
            art_h_mm=art_h_mm,
            offset_x_mm=eff_margin,
            offset_y_mm=eff_margin,
            min_area_mm2=min_area_mm2,
            simplify_mm=simplify_mm,
        )

        # Geometría individual solo de este color (para la simulación visual compuesta)
        if layer_mode == "stacked":
            visual_geom = cutout_geom
        else:
            visual_geom = cutout_geom

        if include_frame:
            sheet_geom, final_cutout_geom, islands_detected, bridges_added = detect_and_bridge_islands(
                frame_poly=frame_poly,
                cutout_geom=cutout_geom,
                auto_bridges=auto_bridges,
                bridge_width_mm=bridge_width_mm,
            )
        else:
            sheet_geom = None
            final_cutout_geom = cutout_geom
            islands_detected = 0
            bridges_added = 0

        svg_str = build_cricut_stencil_svg(
            stencil_sheet_geom=sheet_geom,
            cutout_geom=final_cutout_geom,
            total_w_mm=total_w_mm,
            total_h_mm=total_h_mm,
            margin_mm=eff_margin,
            layer_index=idx + 1,
            total_layers=total_layers,
            color_hex=color_hex,
            smoothness=smoothness,
            include_frame=include_frame,
            include_registration=include_registration,
            include_pen_label=include_pen_label,
        )

        # Agregar capa a la simulación visual de spray
        vis_subpaths = geometry_to_subpaths_pt(final_cutout_geom if include_frame else visual_geom, smoothness=smoothness)
        if vis_subpaths:
            d_vis = " ".join(vis_subpaths)
            composite_paths_svg.append(
                f'<path d="{d_vis}" fill="{color_hex}" fill-rule="evenodd" />'
            )

        safe_hex = color_hex.lstrip("#").upper()
        filename = f"estencil_capa_{idx + 1:02d}_{safe_hex}.svg"
        generated_layers.append({
            "index": idx + 1,
            "filename": filename,
            "hex": color_hex,
            "svg": svg_str,
            "islands_detected": islands_detected,
            "bridges_added": bridges_added,
        })

    # SVG de simulación compuesta (para previsualizar el resultado pintado con spray)
    w_pt = total_w_mm * PT_PER_MM
    h_pt = total_h_mm * PT_PER_MM
    composite_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.4f}" height="{h_pt:.4f}" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">\n'
        f'  <rect x="0" y="0" width="{w_pt:.4f}" height="{h_pt:.4f}" fill="#FFFFFF" />\n'
        f'  {"".join(composite_paths_svg)}\n'
        f'</svg>'
    )

    job_id = uuid.uuid4().hex[:12]
    JOB_CACHE[job_id] = {
        "layers": generated_layers,
        "total_w_mm": round(total_w_mm, 2),
        "total_h_mm": round(total_h_mm, 2),
    }

    return JSONResponse({
        "job_id": job_id,
        "total_w_mm": round(total_w_mm, 2),
        "total_h_mm": round(total_h_mm, 2),
        "art_w_mm": round(art_w_mm, 2),
        "art_h_mm": round(art_h_mm, 2),
        "layers": generated_layers,
        "composite_svg": composite_svg,
    })


@app.get("/api/download/{job_id}")
async def download_zip(job_id: str):
    if job_id not in JOB_CACHE:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado")

    job = JOB_CACHE[job_id]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for layer in job["layers"]:
            zf.writestr(layer["filename"], layer["svg"].encode("utf-8"))

        readme = (
            "CRICUT DESIGN SPACE - INSTRUCCIONES (ESCALA 1:1 A 72 DPI)\n"
            "=========================================================\n\n"
            f"Dimensiones físicas de cada esténcil: {job['total_w_mm']} x {job['total_h_mm']} mm\n\n"
            "Flujo en Cricut Design Space (4 pasos fijos):\n"
            "1. Insertar (Upload) el archivo .svg de la capa en el lienzo (entrará a escala real 1:1).\n"
            "2. Pulsar Desagrupar (Ungroup) una sola vez.\n"
            "3. Seleccionar la capa de etiqueta (#2980B9) y cambiar su operación a Pluma (Pen).\n"
            "4. Seleccionar todas las capas y pulsar Adjuntar (Attach) antes de cortar.\n"
        )
        zf.writestr("LEEME_CRICUT.txt", readme.encode("utf-8"))

    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=estenciles_cricut_{job_id}.zip"},
    )


@app.get("/api/stencil-fonts")
async def list_stencil_fonts():
    return JSONResponse({
        "fonts": STENCIL_FONT_CATALOG,
        "supported_chars": SUPPORTED_CHARS,
    })


@app.post("/api/stencil-text")
async def generate_stencil_text_endpoint(
    text: str = Form("MODULO-A08 / 400V"),
    font_id: str = Form("tech_continua"),
    height_mm: float = Form(24.0),
    bridge_pct: float = Form(15.0),
    tracking: float = Form(0.24),
    line_spacing: float = Form(0.45),
    margin_x_mm: float = Form(16.0),
    margin_y_mm: float = Form(11.8),
    include_frame: bool = Form(True),
    include_holes: bool = Form(True),
    include_pen_label: bool = Form(False),
):
    try:
        result = build_text_stencil_svg(
            text=text,
            font_id=font_id,
            height_mm=height_mm,
            bwx=bridge_pct / 100.0,
            tracking=tracking,
            line_spacing=line_spacing,
            margin_x_mm=margin_x_mm,
            margin_y_mm=margin_y_mm,
            include_frame=include_frame,
            include_holes=include_holes,
            include_pen_label=include_pen_label,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return JSONResponse(result)

