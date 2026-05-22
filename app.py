import io, json, random, os, traceback

import cv2
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, render_template, request, send_file, jsonify
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

# ── PDF font (falls back to Helvetica if no system TTF found) ──────────────────
_PDF_FONT = "Helvetica"
_PDF_FONT_BOLD = "Helvetica-Bold"
for _fp in [
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Arial.ttf",
]:
    if os.path.exists(_fp):
        try:
            pdfmetrics.registerFont(TTFont("AppFont", _fp))
            _PDF_FONT = _PDF_FONT_BOLD = "AppFont"
        except Exception:
            pass
        break


def _pf(bold=False):
    return _PDF_FONT_BOLD if (bold and _PDF_FONT_BOLD != _PDF_FONT) else _PDF_FONT


def _safe(s):
    return s.encode("latin-1", "replace").decode("latin-1")


# ── Default color configuration ────────────────────────────────────────────────
DEFAULT_COLORS = {
    "crema":        {"label": "Crema",        "hsv_l": [15, 15, 180], "hsv_u": [35,  80, 255], "rmin": 0,  "rmax": 9,  "rgb": [255, 248, 220]},
    "azul":         {"label": "Azul cielo",   "hsv_l": [90, 50, 100], "hsv_u": [130, 255, 255], "rmin": 10, "rmax": 19, "rgb": [135, 206, 235]},
    "verde_claro":  {"label": "Verde claro",  "hsv_l": [40, 40, 100], "hsv_u": [80,  200, 255], "rmin": 20, "rmax": 29, "rgb": [144, 238, 144]},
    "verde_oscuro": {"label": "Verde oscuro", "hsv_l": [40, 80,  20], "hsv_u": [75,  255, 130], "rmin": 30, "rmax": 39, "rgb": [34,  139,  34]},
    "cafe_claro":   {"label": "Cafe claro",   "hsv_l": [10, 50, 100], "hsv_u": [25,  200, 200], "rmin": 40, "rmax": 59, "rgb": [196, 162, 101]},
    "cafe_oscuro":  {"label": "Cafe oscuro",  "hsv_l": [5,  80,  20], "hsv_u": [20,  255, 120], "rmin": 60, "rmax": 81, "rgb": [92,   51,  23]},
    "gris":         {"label": "Gris",         "hsv_l": [0,   0,  60], "hsv_u": [180,  30, 200], "rmin": 82, "rmax": 99, "rgb": [128, 128, 128]},
    "amarillo":     {"label": "Amarillo",     "hsv_l": [20, 100, 150], "hsv_u": [35,  255, 255], "rmin": 0,  "rmax": 9,  "rgb": [255, 215,   0]},
}

COLOR_ORDER = ["crema", "azul", "verde_claro", "verde_oscuro",
               "cafe_claro", "cafe_oscuro", "gris", "amarillo"]


# ── Operation generation ───────────────────────────────────────────────────────

def _ops_pool(rmin, rmax, difficulty):
    """All unique operation expression strings whose result falls in [rmin, rmax]."""
    pool = set()

    use_mult = difficulty in ("mult5", "mult10", "mult12", "mixto")
    use_div  = difficulty in ("div10", "mixto")

    if use_mult:
        mf = {"mult5": 5, "mult10": 10, "mult12": 12, "mixto": 10}[difficulty]
        for a in range(1, mf + 1):
            for b in range(1, mf + 1):
                if rmin <= a * b <= rmax:
                    pool.add(f"{a}x{b}")

    if use_div:
        for divisor in range(2, 11):
            for quotient in range(1, 13):
                if rmin <= quotient <= rmax:
                    pool.add(f"{divisor * quotient}/{divisor}")

    return list(pool)


def _assign_ops(regions, difficulty, cfg):
    by_color = {}
    for r in regions:
        by_color.setdefault(r["color"], []).append(r)

    for cname, regs in by_color.items():
        c = cfg[cname]
        pool = _ops_pool(c["rmin"], c["rmax"], difficulty)
        if not pool:
            pool = ["?"]
        random.shuffle(pool)
        for i, r in enumerate(regs):
            r["op"] = pool[i % len(pool)]

    return regions


# ── Image processing ───────────────────────────────────────────────────────────

def _detect_regions(panel, active_colors, cfg, min_area):
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    regions = []

    for cname in active_colors:
        lo = np.array(cfg[cname]["hsv_l"], np.uint8)
        hi = np.array(cfg[cname]["hsv_u"], np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        labeled, n = ndimage.label(mask)
        for i in range(1, n + 1):
            comp = labeled == i
            area = int(comp.sum())
            if area < min_area:
                continue
            cy, cx = ndimage.center_of_mass(comp)
            regions.append({
                "color":    cname,
                "centroid": (int(cx), int(cy)),
                "area":     area,
                "op":       "?",
            })

    return regions


def _draw_ops_on_panel(panel_bgr, regions):
    """Return a PIL RGB image: grayscale version of panel with operation text overlaid."""
    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    pil  = Image.fromarray(gray).convert("RGB")
    draw = ImageDraw.Draw(pil)
    h, w = panel_bgr.shape[:2]

    fs = max(14, min(48, min(h, w) // 28))
    font = None
    for fp in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, fs)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default(size=fs)
        except Exception:
            font = ImageFont.load_default()

    for r in regions:
        cx, cy = r["centroid"]
        text = r["op"]
        try:
            bb = draw.textbbox((cx, cy), text, font=font, anchor="mm")
            pad = 3
            draw.rectangle([bb[0]-pad, bb[1]-pad, bb[2]+pad, bb[3]+pad], fill="white")
            draw.text((cx, cy), text, fill="black", font=font, anchor="mm")
        except Exception:
            draw.text((cx - fs * len(text) // 4, cy - fs // 2), text, fill="black", font=font)

    return pil


# ── PDF generation ─────────────────────────────────────────────────────────────

def _make_pdf(pil_img, cfg, active_colors, options):
    show_legend = options.get("show_legend", True)
    show_name   = options.get("show_name",   True)
    show_title  = options.get("show_title",  True)
    title_text  = options.get("title", "Colorea por multiplicaciones")

    buf = io.BytesIO()
    pw, ph = landscape(letter)  # 792 × 612 pts
    c = rl_canvas.Canvas(buf, pagesize=landscape(letter))
    M = 0.3 * inch

    title_h  = 0.4 * inch if (show_title and title_text) else 0
    name_h   = 0.4 * inch if show_name   else 0
    legend_h = 1.0 * inch if show_legend else 0

    avail_w = pw - 2 * M
    avail_h = ph - 2 * M - title_h - name_h - legend_h

    iw, ih  = pil_img.size
    scale   = min(avail_w / iw, avail_h / ih)
    disp_w  = iw * scale
    disp_h  = ih * scale
    img_x   = M + (avail_w - disp_w) / 2
    img_y   = M + legend_h + (avail_h - disp_h) / 2

    # Image
    tmp = io.BytesIO()
    pil_img.save(tmp, "PNG")
    tmp.seek(0)
    c.drawImage(ImageReader(tmp), img_x, img_y, width=disp_w, height=disp_h)

    # Title
    if show_title and title_text:
        c.setFont(_pf(bold=True), 16)
        c.drawCentredString(pw / 2, ph - M - 14, _safe(title_text))

    # Name / group / date fields
    if show_name:
        y = ph - M - title_h - 14
        c.setFont(_pf(), 10)
        c.drawString(M, y, _safe("Nombre: _________________________________"))
        c.drawString(pw / 2, y, _safe("Grupo: ____________  Fecha: ____________"))

    # Legend
    if show_legend and active_colors:
        y_top = M + legend_h - 12
        c.setFont(_pf(bold=True), 9)
        c.drawString(M, y_top, "LEYENDA:")
        item_w = avail_w / len(active_colors)
        for i, cname in enumerate(active_colors):
            cc  = cfg[cname]
            x   = M + i * item_w
            y   = y_top - 22
            r2, g2, b2 = [v / 255.0 for v in cc["rgb"]]
            c.setFillColorRGB(r2, g2, b2)
            c.rect(x, y, 16, 13, fill=1, stroke=1)
            c.setFillColorRGB(0, 0, 0)
            c.setFont(_pf(), 8)
            lbl = f"{cc['label']}: {cc['rmin']}-{cc['rmax']}"
            c.drawString(x + 20, y + 2, _safe(lbl))

    c.save()
    buf.seek(0)
    return buf


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", colors=json.dumps(DEFAULT_COLORS),
                           color_order=json.dumps(COLOR_ORDER))


@app.route("/generate", methods=["POST"])
def generate():
    try:
        f = request.files.get("image")
        if not f:
            return jsonify(error="Sin imagen"), 400

        active     = request.form.getlist("colors")
        difficulty = request.form.get("difficulty", "mult10")
        double_panel = request.form.get("double_panel") == "1"
        min_area   = max(50, int(request.form.get("min_area", 300)))

        options = {
            "show_legend": request.form.get("show_legend") == "1",
            "show_name":   request.form.get("show_name")   == "1",
            "show_title":  request.form.get("show_title")  == "1",
            "title":       request.form.get("title", "Colorea por multiplicaciones"),
        }

        # Merge default config with per-request overrides
        custom_cfg = json.loads(request.form.get("colors_cfg", "{}"))
        cfg = {}
        for k, v in DEFAULT_COLORS.items():
            cfg[k] = {**v, **custom_cfg.get(k, {})}

        data = np.frombuffer(f.read(), np.uint8)
        img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify(error="Imagen inválida o corrupta"), 400

        h, w = img.shape[:2]

        if double_panel and w > h * 1.3:
            mid = w // 2
            detect_panel    = img[:, :mid]
            worksheet_panel = img[:, mid:]
        else:
            detect_panel    = img
            worksheet_panel = img

        regions = _detect_regions(detect_panel, active, cfg, min_area)
        if not regions:
            return jsonify(
                error=f"No se detectaron regiones con {len(active)} colores activos. "
                      "Prueba: ajusta los rangos HSV, reduce el área mínima, "
                      "o verifica que la imagen tenga esos colores claramente."
            ), 400

        regions = _assign_ops(regions, difficulty, cfg)
        pil_img = _draw_ops_on_panel(worksheet_panel, regions)
        pdf_buf = _make_pdf(pil_img, cfg, active, options)

        return send_file(
            pdf_buf,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="colorea_multiplicaciones.pdf",
        )

    except Exception as e:
        traceback.print_exc()
        return jsonify(error=str(e)), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
