# Cricut Stencil Studio

Generador web interactivo de esténciles multicapa para pintura en spray, optimizado para corte en **Cricut Maker** y compatible 1:1 con **Cricut Design Space**.

## Características principales

- **Cuantización perceptual (CIE LAB K-Means):** Simplifica fotografías o ilustraciones a 2–12 colores, con pre-suavizado preservando bordes y fusión/reordenamiento manual de capas.
- **Modos de capa para spray paint:**
  - **Apilado (*Stacked*):** De fondo a detalle; reduce islas flotantes y evita huecos por desalineación.
  - **Recorte exacto (*Knockout*):** Cada capa contiene únicamente los contornos de su color.
- **Detección automática de islas y puentes (*Stencil Bridges*):** Detecta piezas desconectadas del marco exterior y genera puentes configurables (en mm) para que el esténcil se mantenga en una sola pieza física.
- **Vectorización suave (Curvas Bézier cúbicas):** Filtrado de ruido por área mínima ($\text{mm}^2$) y suavizado Catmull-Rom para un corte fluido sin vibración de cuchilla.
- **Tipografías Stencil integradas (4 versiones G1/C1):** Generador de texto esténcil listo para corte en Cricut Maker basado en `TUBULAR-TECH SOBRIA` y `TUBULAR-RETRO FUTURA` en versiones **Corte Continuo (1 puente reforzado)** y **Doble Puente Industrial (máxima rigidez para spray)**, incluyendo preset para masking tape de 1 7/8" (`47.6 mm`).
- **Reglas estrictas de Cricut Design Space:**
  - Escala real 1:1 a 72 DPI (`PT_PER_MM = 72.0 / 25.4`) sin sufijos de unidad en `width`, `height` y `viewBox`.
  - Geometría 100% en `<path d="...">` absolutos, sin `transform` ni primitivas.
  - Separación de capas por `fill` hexadecimal: `#E74C3C` para corte (con marcas de registro en las esquinas) y `#2980B9` para plumón (*Pen*) con fuente de un solo trazo continuo.

## Instalación y uso local

```bash
uv sync
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Abre `http://localhost:8000` en tu navegador.

## Pruebas

```bash
uv run python -m pytest -v
```
