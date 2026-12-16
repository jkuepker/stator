#!/usr/bin/env python3
"""Render a restrained, modern editorial benchmark chart for stator's README.md.

Usage:
    python3 scripts/render_readme_chart.py --input docs/assets/bench_stats.json --output docs/assets/stator-bench.png
"""
import argparse
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int, bold: bool = False, mono: bool = False):
    candidates = (
        ["/System/Library/Fonts/Menlo.ttc"]
        if mono
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/SFCompact.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                idx = 1 if (bold and path.endswith(".ttc")) else 0
                return ImageFont.truetype(path, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def draw_rounded_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_chart(data: dict, out_path: Path):
    S = 2  # 2x supersampling
    phases_cfg = data.get("phases", [data.get("version", "v0.1.0")])
    tall = len(phases_cfg) >= 10
    chart_h = (1220 if len(phases_cfg) >= 24 else (1180 if len(phases_cfg) >= 23 else (1140 if len(phases_cfg) >= 22 else (1100 if len(phases_cfg) >= 21 else (1060 if len(phases_cfg) >= 20 else (1020 if len(phases_cfg) >= 19 else (980 if len(phases_cfg) >= 18 else (940 if len(phases_cfg) >= 17 else (880 if len(phases_cfg) >= 16 else (860 if len(phases_cfg) >= 15 else (840 if len(phases_cfg) >= 14 else (820 if len(phases_cfg) >= 13 else (800 if len(phases_cfg) >= 12 else (780 if len(phases_cfg) >= 11 else (760 if tall else 700)))))))))))))))
    W, H = 1280 * S, chart_h * S

    # Modern understated editorial dark-slate palette (no neon glows)
    BG = "#0F141B"
    CARD = "#151C25"
    BORDER = "#242F3D"
    TEXT = "#E6EDF5"
    MUTED = "#8B98A9"
    SUBTLE = "#2B3748"

    PHASE_COLORS = [
        "#64748B",  # v0.1.0 slate
        "#38BDF8",  # v0.2.0 sky
        "#2DD4BF",  # v0.3.0 teal
        "#818CF8",  # v0.4.0 indigo
        "#34D399",  # v0.5.0 mint
        "#F59E0B",  # v0.6.0 amber
        "#F43F5E",  # v0.7.0 rose
        "#A78BFA",  # v0.8.0 violet
        "#22D3EE",  # v0.9.0 cyan
        "#FB923C",  # v0.10.0 orange
        "#4ADE80",  # v0.11.0 green
        "#FACC15",  # v0.12.0 gold
        "#F472B6",  # v0.13.0 pink
        "#60A5FA",  # v0.14.0 bright blue
        "#A3E635",  # v0.15.0 electric lime
        "#E879F9",  # v0.16.0 fuchsia
        "#FF7A59",  # v0.17.0 coral
        "#5EEAD4",  # v0.18.0 ice mint
        "#C084FC",  # v0.19.0 lavender
        "#67E8F9",  # v0.20.0 ice cyan
        "#FEF08A",  # v0.21.0 soft canary
        "#FDA4AF",  # v0.22.0 soft rose
        "#6EE7B7",  # v0.23.0 emerald
        "#FDBA74",  # v0.24.0 warm peach
    ]

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = load_font(28 * S, bold=True)
    f_sub = load_font(14 * S)
    f_badge = load_font(12 * S, mono=True)
    f_card_lbl = load_font(11 * S, mono=True)
    f_kpi = load_font(30 * S, bold=True)
    f_kpi_sub = load_font(12 * S)
    f_sec = load_font(16 * S, bold=True)
    f_lbl = load_font(13 * S)
    f_val = load_font(13 * S, mono=True)

    pad = 40 * S

    # Header pill + title
    hw_badge = data.get("hardware", "NVIDIA DGX SPARK (GB10 / SM121) · 121 GB UNIFIED LPDDR5X · CUDA 13.0")
    draw_rounded_rect(d, [pad, 28 * S, pad + 560 * S, 54 * S], 13 * S, fill="#19222E", outline=BORDER, width=S)
    d.text((pad + 14 * S, 34 * S), hw_badge, font=f_badge, fill="#9FB0C3")

    title = data.get("title", "stator")
    version = data.get("version", "v0.1.0")
    subtitle = data.get("subtitle", "Qwen4-35B-A3B-FP8 · Pure C++20 + CUDA C++ · localeval verified")

    d.text((pad, 68 * S), f"{title}  ", font=f_title, fill=TEXT)
    tw = d.textlength(f"{title}  ", font=f_title)
    d.text((pad + tw, 68 * S), version, font=f_title, fill="#38BDF8")
    d.text((pad, 106 * S), subtitle, font=f_sub, fill=MUTED)

    meta_right = data.get("meta_right", "0 warnings · pure native runtime")
    mw = d.textlength(meta_right, font=f_badge)
    d.text((W - pad - mw, 76 * S), meta_right, font=f_badge, fill=MUTED)

    # Top KPI cards (4 cards)
    kpis = data.get("kpis", [])[:4]
    card_y = 136 * S
    card_h = 98 * S
    gap = 16 * S
    card_w = (W - 2 * pad - 3 * gap) // 4
    accents = ["#38BDF8", "#2DD4BF", "#818CF8", "#A78BFA"]

    for i, k in enumerate(kpis):
        x0 = pad + i * (card_w + gap)
        x1 = x0 + card_w
        draw_rounded_rect(d, [x0, card_y, x1, card_y + card_h], 10 * S, fill=CARD, outline=BORDER, width=S)
        d.text((x0 + 18 * S, card_y + 14 * S), k["label"].upper(), font=f_card_lbl, fill=MUTED)
        d.text((x0 + 18 * S, card_y + 34 * S), k["value"], font=f_kpi, fill=accents[i % len(accents)])
        d.text((x0 + 18 * S, card_y + 74 * S), k.get("note", ""), font=f_kpi_sub, fill=MUTED)

    # Two side-by-side panels: Prefill (left) and Decode (right)
    panel_y = 250 * S
    panel_h = (chart_h - 294) * S
    panel_w = (W - 2 * pad - 20 * S) // 2

    panels = [
        ("Prefill Throughput (tok/s)", "Cold HTTP Prompt Eval", data.get("prefill_series", [])),
        ("Decode Throughput (tok/s)", "Streamed Generation", data.get("decode_series", [])),
    ]

    phases = data.get("phases", [version])

    for p_idx, (p_title, p_sub, series) in enumerate(panels):
        px0 = pad + p_idx * (panel_w + 20 * S)
        px1 = px0 + panel_w
        draw_rounded_rect(d, [px0, panel_y, px1, panel_y + panel_h], 10 * S, fill=CARD, outline=BORDER, width=S)
        d.text((px0 + 22 * S, panel_y + 20 * S), p_title, font=f_sec, fill=TEXT)
        sw = d.textlength(p_sub, font=f_badge)
        d.text((px1 - 22 * S - sw, panel_y + 23 * S), p_sub, font=f_badge, fill=MUTED)

        # Legend for phases (2 rows of 5 when >= 10 phases)
        lx0 = px0 + 22 * S
        lx = lx0
        ly = panel_y + 48 * S
        f_leg = load_font((8 if len(phases) >= 15 else (9 if len(phases) >= 9 else 10)) * S, mono=True) if len(phases) >= 8 else f_badge
        leg_gap = (12 * S) if tall else ((5 * S) if len(phases) >= 9 else ((7 * S) if len(phases) >= 8 else ((14 * S) if len(phases) >= 7 else (24 * S))))
        sw_sz = (7 * S) if len(phases) >= 15 else ((8 * S) if tall else ((7 * S) if len(phases) >= 9 else ((8 * S) if len(phases) >= 8 else (10 * S))))
        three_rows = len(phases) >= 17
        wrap_idx = 8 if len(phases) >= 22 else (7 if len(phases) >= 19 else (6 if three_rows else (8 if len(phases) >= 15 else (7 if len(phases) >= 13 else (6 if len(phases) >= 11 else 5)))))
        step_x = (68 * S) if len(phases) >= 22 else ((76 * S) if len(phases) >= 19 else ((88 * S) if three_rows else ((66 * S) if len(phases) >= 16 else ((69 * S) if len(phases) >= 15 else ((76 * S) if len(phases) >= 14 else ((78 * S) if len(phases) >= 13 else ((88 * S) if len(phases) >= 11 else (104 * S))))))))
        for ph_i, ph_name in enumerate(phases):
            if tall and (ph_i == wrap_idx or (three_rows and ph_i == 2 * wrap_idx)):
                lx = lx0
                ly += 16 * S
            col = PHASE_COLORS[ph_i % len(PHASE_COLORS)]
            draw_rounded_rect(d, [lx, ly + 3 * S, lx + sw_sz, ly + 3 * S + sw_sz], 2 * S, fill=col)
            d.text((lx + sw_sz + 4 * S, ly), ph_name, font=f_leg, fill=MUTED)
            lx += (step_x if tall else int(d.textlength(ph_name, font=f_leg)) + sw_sz + 4 * S + leg_gap)

        # Find max value for scaling
        max_val = 1.0
        for row in series:
            for v in row.get("values", []):
                if v is not None and v > max_val:
                    max_val = float(v)
        max_val *= 1.15

        chart_top = panel_y + (106 if len(phases) >= 17 else (92 if tall else 78)) * S
        chart_bottom = panel_y + panel_h - 18 * S
        n_rows = max(1, len(series))
        row_h = (chart_bottom - chart_top) // n_rows
        label_w = 138 * S
        val_w = 88 * S
        bar_x0 = px0 + 22 * S + label_w
        bar_max_w = panel_w - 44 * S - label_w - val_w
        f_val_row = load_font((8 if tall else 9) * S if any(len(r.get("values", [])) >= 7 for r in series) else 10 * S, mono=True) if any(len(r.get("values", [])) >= 6 for r in series) else f_val
        f_val_last = load_font(9 * S, mono=True) if tall else f_val

        # Subtle vertical gridlines
        for frac in (0.25, 0.5, 0.75, 1.0):
            gx = int(bar_x0 + frac * bar_max_w)
            d.line([(gx, chart_top), (gx, chart_bottom)], fill="#1E2734", width=S)

        for r_i, row in enumerate(series):
            ry = chart_top + r_i * row_h
            d.text((px0 + 22 * S, ry + 6 * S), row["label"], font=f_lbl, fill=TEXT)
            if row.get("sub"):
                d.text((px0 + 22 * S, ry + 24 * S), row["sub"], font=f_badge, fill=MUTED)

            vals = row.get("values", [])
            n_bars = max(1, len(vals))
            gap_b = (2 * S) if n_bars >= 7 else ((3 * S) if n_bars >= 6 else ((2 * S) if n_bars >= 5 else (4 * S)))
            bar_h = min(13 * S, max(4 * S, (row_h - 10 * S) // n_bars - gap_b))
            for b_i, val in enumerate(vals):
                by0 = ry + 6 * S + b_i * (bar_h + gap_b)
                by1 = by0 + bar_h
                # Background track
                draw_rounded_rect(d, [bar_x0, by0, bar_x0 + bar_max_w, by1], 3 * S, fill="#1B232E")
                if val is None or val <= 0:
                    continue
                bw = max(6 * S, int((float(val) / max_val) * bar_max_w))
                col = PHASE_COLORS[b_i % len(PHASE_COLORS)]
                draw_rounded_rect(d, [bar_x0, by0, bar_x0 + bw, by1], 3 * S, fill=col)
                v_str = f"{val:,.0f}" if val >= 150 else f"{val:.1f}"
                d.text((bar_x0 + bw + 8 * S, by0 - 2 * S), v_str, font=f_val_last if b_i == len(vals) - 1 else f_val_row, fill=TEXT if b_i == len(vals) - 1 else MUTED)

    # Footer
    footer_l = data.get("footer_left", "Pure C++20 + CUDA SM121 · Zero Python/PyTorch in Hot Path")
    footer_r = data.get("footer_right", "github.com/stator · DGX Spark GB10")
    d.text((pad, H - 32 * S), footer_l, font=f_badge, fill=MUTED)
    fw = d.textlength(footer_r, font=f_badge)
    d.text((W - pad - fw, H - 32 * S), footer_r, font=f_badge, fill=MUTED)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = img.resize((1280, chart_h), Image.Resampling.LANCZOS)
    final.save(out_path, format="PNG", optimize=True)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.input, "r") as f:
        data = json.load(f)
    render_chart(data, Path(args.output))


if __name__ == "__main__":
    main()
