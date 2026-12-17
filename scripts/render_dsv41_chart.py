#!/usr/bin/env python3
"""Render an editorial side-by-side DeepSeek-V4.1-Flash-1214 TP=2 benchmark chart for stator.

Usage:
    python3 scripts/render_dsv41_chart.py --input docs/assets/dsv41_bench_stats.json --output docs/assets/dsv41-bench.png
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
    W_pt, H_pt = 1360, 860
    W, H = W_pt * S, H_pt * S

    BG = "#0F141B"
    CARD = "#151C25"
    BORDER = "#242F3D"
    TEXT = "#E6EDF5"
    MUTED = "#8B98A9"
    TRACK = "#1B232E"

    # First series = TensorFold baseline (slate), subsequent = stator waves (cool -> vibrant)
    SERIES_COLORS = [
        "#64748B",  # Mia TensorFold TP=2 baseline
        "#38BDF8",  # stator bring-up
        "#2DD4BF",  # stator wave 2
        "#34D399",  # stator wave 3
        "#A78BFA",  # stator wave 4 / final
        "#FDBA74",  # stator wave 5
    ]

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = load_font(28 * S, bold=True)
    f_sub = load_font(14 * S)
    f_badge = load_font(12 * S, mono=True)
    f_card_lbl = load_font(11 * S, mono=True)
    f_kpi = load_font(28 * S, bold=True)
    f_kpi_sub = load_font(12 * S)
    f_sec = load_font(16 * S, bold=True)
    f_lbl = load_font(13 * S)
    f_val = load_font(12 * S, mono=True)
    f_delta = load_font(11 * S, mono=True)

    pad = 40 * S

    # Top hardware badge
    hw_badge = data.get("hardware", "2x NVIDIA DGX SPARK (GB10 / SM121) · DUAL-RAIL 200 GbE RoCEv2 · TP=2")
    bw_px = int(d.textlength(hw_badge, font=f_badge)) + 28 * S
    draw_rounded_rect(d, [pad, 26 * S, pad + bw_px, 52 * S], 13 * S, fill="#19222E", outline=BORDER, width=S)
    d.text((pad + 14 * S, 32 * S), hw_badge, font=f_badge, fill="#9FB0C3")

    title = data.get("title", "stator · DeepSeek-V4.1-Flash-1214")
    version = data.get("version", "v0.25.0")
    subtitle = data.get("subtitle", "552B MoE + 196B NVMe Engram · EXL3 2.53 bpw mul1 · Pure C++20 + CUDA SM121 · localeval verified")

    d.text((pad, 64 * S), f"{title}  ", font=f_title, fill=TEXT)
    tw = d.textlength(f"{title}  ", font=f_title)
    d.text((pad + tw, 64 * S), version, font=f_title, fill="#38BDF8")
    d.text((pad, 102 * S), subtitle, font=f_sub, fill=MUTED)

    meta_right = data.get("meta_right", "vs Mia TensorFold TP=2 · 0 warnings")
    mw = d.textlength(meta_right, font=f_badge)
    d.text((W - pad - mw, 74 * S), meta_right, font=f_badge, fill=MUTED)

    # Top 4 KPI cards
    kpis = data.get("kpis", [])[:4]
    card_y = 132 * S
    card_h = 96 * S
    gap = 16 * S
    card_w = (W - 2 * pad - 3 * gap) // 4
    accents = ["#38BDF8", "#2DD4BF", "#34D399", "#A78BFA"]
    for i, k in enumerate(kpis):
        x0 = pad + i * (card_w + gap)
        x1 = x0 + card_w
        draw_rounded_rect(d, [x0, card_y, x1, card_y + card_h], 10 * S, fill=CARD, outline=BORDER, width=S)
        d.text((x0 + 18 * S, card_y + 13 * S), k["label"].upper(), font=f_card_lbl, fill=MUTED)
        d.text((x0 + 18 * S, card_y + 33 * S), k["value"], font=f_kpi, fill=accents[i % len(accents)])
        d.text((x0 + 18 * S, card_y + 72 * S), k.get("note", ""), font=f_kpi_sub, fill=MUTED)

    # Two side-by-side benchmark panels
    panel_y = 244 * S
    panel_h = 486 * S
    panel_w = (W - 2 * pad - 20 * S) // 2
    series_names = data.get("series_names", ["Mia TensorFold TP=2", "stator TP=2"])

    panels = [
        ("Prefill Throughput (tok/s)", "Cold HTTP Prompt Eval (localeval)", data.get("prefill_series", [])),
        ("Decode & Concurrency (tok/s)", "Streamed Generation (localeval)", data.get("decode_series", [])),
    ]

    for p_idx, (p_title, p_sub, rows) in enumerate(panels):
        px0 = pad + p_idx * (panel_w + 20 * S)
        px1 = px0 + panel_w
        draw_rounded_rect(d, [px0, panel_y, px1, panel_y + panel_h], 10 * S, fill=CARD, outline=BORDER, width=S)
        d.text((px0 + 22 * S, panel_y + 18 * S), p_title, font=f_sec, fill=TEXT)
        sw = d.textlength(p_sub, font=f_badge)
        d.text((px1 - 22 * S - sw, panel_y + 21 * S), p_sub, font=f_badge, fill=MUTED)

        # Legend
        lx = px0 + 22 * S
        ly = panel_y + 46 * S
        for s_i, s_name in enumerate(series_names):
            col = SERIES_COLORS[s_i % len(SERIES_COLORS)]
            draw_rounded_rect(d, [lx, ly + 2 * S, lx + 10 * S, ly + 12 * S], 2 * S, fill=col)
            d.text((lx + 15 * S, ly), s_name, font=f_badge, fill=TEXT if s_i == len(series_names) - 1 else MUTED)
            lx += int(d.textlength(s_name, font=f_badge)) + 30 * S

        max_val = 1.0
        for r in rows:
            for v in r.get("values", []):
                if v is not None and v > max_val:
                    max_val = float(v)
        max_val *= 1.22

        chart_top = panel_y + 76 * S
        chart_bottom = panel_y + panel_h - 16 * S
        n_rows = max(1, len(rows))
        row_h = (chart_bottom - chart_top) // n_rows
        label_w = 132 * S
        val_w = 132 * S
        bar_x0 = px0 + 22 * S + label_w
        bar_max_w = panel_w - 44 * S - label_w - val_w

        for frac in (0.25, 0.5, 0.75, 1.0):
            gx = int(bar_x0 + frac * bar_max_w)
            d.line([(gx, chart_top), (gx, chart_bottom)], fill="#1E2734", width=S)

        for r_i, row in enumerate(rows):
            ry = chart_top + r_i * row_h
            d.text((px0 + 22 * S, ry + 6 * S), row["label"], font=f_lbl, fill=TEXT)
            if row.get("sub"):
                d.text((px0 + 22 * S, ry + 24 * S), row["sub"], font=f_badge, fill=MUTED)

            vals = row.get("values", [])
            n_bars = max(1, len(vals))
            gap_b = 4 * S if n_bars <= 3 else 3 * S
            bar_h = min(14 * S, max(6 * S, (row_h - 14 * S) // n_bars - gap_b))
            base_v = vals[0] if vals and vals[0] and vals[0] > 0 else None
            for b_i, val in enumerate(vals):
                by0 = ry + 6 * S + b_i * (bar_h + gap_b)
                by1 = by0 + bar_h
                draw_rounded_rect(d, [bar_x0, by0, bar_x0 + bar_max_w, by1], 3 * S, fill=TRACK)
                if val is None or val <= 0:
                    continue
                bw = max(6 * S, int((float(val) / max_val) * bar_max_w))
                col = SERIES_COLORS[b_i % len(SERIES_COLORS)]
                draw_rounded_rect(d, [bar_x0, by0, bar_x0 + bw, by1], 3 * S, fill=col)
                v_str = f"{val:,.0f}" if val >= 200 else f"{val:.1f}"
                is_last = (b_i == len(vals) - 1)
                d.text((bar_x0 + bw + 8 * S, by0 - 1 * S), v_str, font=f_val, fill=TEXT if is_last else MUTED)
                if is_last and base_v is not None and b_i > 0:
                    pct = (float(val) / float(base_v) - 1.0) * 100.0
                    sign = "+" if pct >= 0 else ""
                    delta_s = f"({sign}{pct:.1f}%)"
                    vw = d.textlength(v_str, font=f_val)
                    d.text((bar_x0 + bw + 14 * S + vw, by0), delta_s, font=f_delta,
                           fill="#34D399" if pct >= 0 else "#F43F5E")

    # Bottom quality & system verification bar
    q_y = 746 * S
    q_h = 68 * S
    draw_rounded_rect(d, [pad, q_y, W - pad, q_y + q_h], 10 * S, fill=CARD, outline=BORDER, width=S)
    q_items = data.get("quality_strip", [])
    if q_items:
        qw = (W - 2 * pad - 36 * S) // len(q_items)
        for qi, item in enumerate(q_items):
            qx = pad + 18 * S + qi * qw
            d.text((qx, q_y + 12 * S), item["label"].upper(), font=f_card_lbl, fill=MUTED)
            d.text((qx, q_y + 32 * S), item["value"], font=f_sec, fill=TEXT)

    # Footer
    footer_l = data.get("footer_left", "Pure C++20 + CUDA SM121 · Zero Python/PyTorch in Hot Path · localeval + unanimis logged")
    footer_r = data.get("footer_right", "stator · 2x DGX Spark GB10 TP=2")
    d.text((pad, H - 30 * S), footer_l, font=f_badge, fill=MUTED)
    fw = d.textlength(footer_r, font=f_badge)
    d.text((W - pad - fw, H - 30 * S), footer_r, font=f_badge, fill=MUTED)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = img.resize((W_pt, H_pt), Image.Resampling.LANCZOS)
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
