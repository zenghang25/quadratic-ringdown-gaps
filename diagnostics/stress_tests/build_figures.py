"""Generate standalone PGFPlots TeX sources for Figures 3 and 4 directly from verified CSV/JSON results."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
GM_RES = ROOT / "diagnostics" / "geometry_mass" / "results"
RS_RES = ROOT / "diagnostics" / "stress_tests" / "results"
OUT_DIR = Path(__file__).resolve().parent / "fig_tex"

HEADER = r"""\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{stix2}
\usepackage{amsmath}
\usepackage{xcolor}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots,fillbetween}
\pgfplotsset{compat=1.18}

\definecolor{prdblue}{HTML}{244868}
\definecolor{prdteal}{HTML}{007A72}
\definecolor{prdorange}{HTML}{B34D20}
\definecolor{prdgray}{HTML}{65727A}
\definecolor{prdgrid}{HTML}{DEE3E5}
\definecolor{fillblue}{HTML}{C7DCE7}
\definecolor{fillteal}{HTML}{9DC6BA}
\definecolor{fillorange}{HTML}{EFD0AE}

\pgfplotsset{
  prd axis/.style={
    axis x line*=bottom,
    axis y line*=left,
    axis line style={line width=0.68pt, color=black!85},
    tick align=outside,
    tick style={line width=0.58pt, color=black!80},
    major tick length=2.6pt,
    minor tick length=1.4pt,
    ymajorgrids=true,
    grid style={color=prdgrid, line width=0.55pt},
    label style={font=\fontsize{8.9}{10.2}\selectfont},
    tick label style={font=\fontsize{7.9}{9.0}\selectfont},
    title style={font=\fontsize{9.2}{10.6}\selectfont, at={(0.5,1.03)}, anchor=south},
    legend style={draw=none, fill=white, fill opacity=0.86, text opacity=1.0,
                  inner sep=1.4pt, font=\fontsize{7.2}{8.3}\selectfont,
                  cells={anchor=west}, row sep=-1pt},
  }
}

\begin{document}
"""


def coords(pairs):
    return " ".join(f"({x:.4f},{y:.4f})" for x, y in pairs)


def build_figure3():
    gm = json.loads((GM_RES / "geometry_mass_summary.json").read_text(encoding="utf-8"))
    rs = json.loads((RS_RES / "stress_tests_summary.json").read_text(encoding="utf-8"))

    # Panel (a): inclination ladder (190s)
    incs = [15, 30, 45, 60, 75, 90]
    lad = gm["inclination_ladder"]["190s"]
    eta_q_a = [(i, 100 * lad[str(i)]["q_retention"]["median"]) for i in incs]
    eta_m_a = [(i, 100 * lad[str(i)]["retained_fraction"]["median"]) for i in incs]
    eta_lo_a = [(i, 100 * lad[str(i)]["retained_fraction"]["q1"]) for i in incs]
    eta_hi_a = [(i, 100 * lad[str(i)]["retained_fraction"]["q3"]) for i in incs]
    ref_m_a = [(i, 100 * lad[str(i)]["refit_share_of_lost"]["median"]) for i in incs]
    ref_lo_a = [(i, 100 * lad[str(i)]["refit_share_of_lost"]["q1"]) for i in incs]
    ref_hi_a = [(i, 100 * lad[str(i)]["refit_share_of_lost"]["q3"]) for i in incs]

    # Panel (b): 600 isotropic draws (190s)
    with (GM_RES / "isotropic_geometry_cells.csv").open(encoding="utf-8", newline="") as f:
        iso_rows = [r for r in csv.DictReader(f) if r["mask"] == "190s"]
    pts_mod = []
    pts_face = []
    for r in iso_rows:
        x = 100.0 * float(r["retained_fraction"])
        y = 100.0 * float(r["refit_share_of_lost"])
        if abs(float(r["cos_iota"])) <= (0.75 ** 0.5):
            pts_mod.append((x, y))
        else:
            pts_face.append((x, y))
    iso_s = gm["isotropic_ensemble"]["190s"]["all"]
    iso_xm = 100.0 * iso_s["retained_fraction"]["median"]
    iso_xq1 = 100.0 * iso_s["retained_fraction"]["q1"]
    iso_xq3 = 100.0 * iso_s["retained_fraction"]["q3"]
    iso_ym = 100.0 * iso_s["refit_share_of_lost"]["median"]
    iso_yq1 = 100.0 * iso_s["refit_share_of_lost"]["q1"]
    iso_yq3 = 100.0 * iso_s["refit_share_of_lost"]["q3"]
    iso_above = iso_s["refit_share_above_half"]
    iso_total = iso_s["cells"]
    iso_above_pct = 100.0 * iso_above / iso_total
    ref_3e6 = gm["mass_scaling"]["by_mask"]["190s"]["3000000"]
    ref_xm = 100.0 * ref_3e6["retained_fraction"]["median"]
    ref_ym = 100.0 * ref_3e6["refit_share_of_lost"]["median"]

    # Panel (c) & (d): mass scaling (inst-only + Galactic foreground)
    masses = [1, 2, 3, 5, 10]
    m190 = gm["mass_scaling"]["by_mask"]["190s"]
    mtau = gm["mass_scaling"]["by_mask"]["tau"]
    g190 = rs["suite4_galactic_foreground"]["by_mask"]["190s"]

    def mseries(src, field, stat="median"):
        return [(m, 100 * src[str(m * 1000000)][field][stat]) for m in masses]

    c_eta190 = mseries(m190, "retained_fraction", "median")
    c_eta190_lo = mseries(m190, "retained_fraction", "q1")
    c_eta190_hi = mseries(m190, "retained_fraction", "q3")
    c_etatau = mseries(mtau, "retained_fraction", "median")
    c_etaq190 = mseries(m190, "q_retention", "median")
    c_gal190 = mseries(g190, "retained_fraction", "median")

    d_ref190 = mseries(m190, "refit_share_of_lost", "median")
    d_ref190_lo = mseries(m190, "refit_share_of_lost", "q1")
    d_ref190_hi = mseries(m190, "refit_share_of_lost", "q3")
    d_reftau = mseries(mtau, "refit_share_of_lost", "median")
    d_gal190 = mseries(g190, "refit_share_of_lost", "median")

    body = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{
    group size=2 by 2,
    horizontal sep=1.55cm,
    vertical sep=2.10cm,
  }},
  width=7.85cm,
  height=4.80cm,
  prd axis,
]

% --- (a) Inclination ladder ---
\nextgroupplot[
  title={{(a)\ \ Inclination ladder (190-s gap, $3\times10^6\,M_\odot$)}},
  xlabel={{Inclination $\iota$ [deg]}},
  ylabel={{Percentage (\%)}},
  xmin=12, xmax=93, ymin=0, ymax=104,
  xtick={{15,30,45,60,75,90}},
  ytick={{0,25,50,75,100}},
  legend style={{at={{(0.03,0.03)}}, anchor=south west}},
]
\addplot[prdgray, dashed, line width=0.65pt, forget plot] coordinates {{(12,50) (93,50)}};
\addplot[name path=a_elo, draw=none, forget plot] coordinates {{{coords(eta_lo_a)}}};
\addplot[name path=a_ehi, draw=none, forget plot] coordinates {{{coords(eta_hi_a)}}};
\addplot[fillblue, opacity=0.45, forget plot] fill between[of=a_elo and a_ehi];
\addplot[name path=a_rlo, draw=none, forget plot] coordinates {{{coords(ref_lo_a)}}};
\addplot[name path=a_rhi, draw=none, forget plot] coordinates {{{coords(ref_hi_a)}}};
\addplot[fillorange, opacity=0.40, forget plot] fill between[of=a_rlo and a_rhi];

\addplot[prdteal, dashed, line width=1.15pt] coordinates {{{coords(eta_q_a)}}};
\addlegendentry{{Isolated $\eta_Q$}}
\addplot[prdblue, line width=1.3pt, mark=*, mark size=1.65pt] coordinates {{{coords(eta_m_a)}}};
\addlegendentry{{Distinguishable $\eta_\perp$}}
\addplot[prdorange, line width=1.3pt, mark=square*, mark size=1.55pt] coordinates {{{coords(ref_m_a)}}};
\addlegendentry{{Refitting share $f_{{\rm refit}}$}}

% --- (b) 600 Isotropic orientations ---
\nextgroupplot[
  title={{(b)\ \ 600 isotropic orientations (190-s gap)}},
  xlabel={{Distinguishable retention $\eta_\perp$ (\%)}},
  ylabel={{Refitting share $f_{{\rm refit}}$ (\%)}},
  xmin=6, xmax=98, ymin=10, ymax=100,
  xtick={{20,40,60,80}},
  ytick={{25,50,75,100}},
  legend style={{at={{(0.99,0.02)}}, anchor=south east, font=\fontsize{{6.9}}{{8.0}}\selectfont}},
]
\fill[fillorange, opacity=0.14] (axis cs:6,50) rectangle (axis cs:98,100);
\addplot[prdgray, dashed, line width=0.65pt, forget plot] coordinates {{(6,50) (98,50)}};
\addplot[only marks, mark=*, mark size=0.92pt, prdblue, opacity=0.32] coordinates {{{coords(pts_mod)}}};
\addlegendentry{{$\sin\iota \ge 1/2$ ($n=520$)}}
\addplot[only marks, mark=*, mark size=0.92pt, prdteal, opacity=0.44] coordinates {{{coords(pts_face)}}};
\addlegendentry{{$\sin\iota < 1/2$ ($n=80$)}}
% Isotropic median + IQR crosshair
\addplot[prdorange, line width=1.4pt, forget plot] coordinates {{({iso_xq1:.3f},{iso_ym:.3f}) ({iso_xq3:.3f},{iso_ym:.3f})}};
\addplot[prdorange, line width=1.4pt, forget plot] coordinates {{({iso_xm:.3f},{iso_yq1:.3f}) ({iso_xm:.3f},{iso_yq3:.3f})}};
\addplot[only marks, mark=diamond*, mark size=2.9pt, draw=white, line width=0.55pt, fill=prdorange] coordinates {{({iso_xm:.3f},{iso_ym:.3f})}};
\addlegendentry{{Isotropic median (IQR)}}
\addplot[only marks, mark=square*, mark size=2.15pt, draw=prdblue, line width=0.75pt, fill=white] coordinates {{({ref_xm:.3f},{ref_ym:.3f})}};
\addlegendentry{{Reference 120 median}}
\node[anchor=north east, font=\fontsize{{7.4}}{{8.5}}\selectfont, text=prdorange!90!black] at (axis cs:96.5,97.5) {{{iso_above}/{iso_total} ({iso_above_pct:.1f}\%) $>50\%$}};

% --- (c) Mass scaling: retention ---
\nextgroupplot[
  title={{(c)\ \ Remnant-mass scaling: retention}},
  xmode=log,
  xlabel={{Redshifted remnant mass $M_{{f,z}}$ [$10^6\,M_\odot$]}},
  ylabel={{Fraction retained (\%)}},
  xmin=0.9, xmax=11.4, ymin=0, ymax=104,
  xtick={{1,2,3,5,10}},
  xticklabels={{1,2,3,5,10}},
  ytick={{0,25,50,75,100}},
  legend style={{at={{(0.99,0.02)}}, anchor=south east, font=\fontsize{{7.0}}{{8.0}}\selectfont}},
]
\addplot[prdgray, dotted, line width=0.65pt, forget plot] coordinates {{(3,0) (3,104)}};
\addplot[name path=c_lo, draw=none, forget plot] coordinates {{{coords(c_eta190_lo)}}};
\addplot[name path=c_hi, draw=none, forget plot] coordinates {{{coords(c_eta190_hi)}}};
\addplot[fillblue, opacity=0.40, forget plot] fill between[of=c_lo and c_hi];

\addplot[prdgray, dotted, line width=1.15pt, mark=o, mark size=1.5pt] coordinates {{{coords(c_etaq190)}}};
\addlegendentry{{Isolated $\eta_Q$ (190 s)}}
\addplot[prdteal, dashed, line width=1.2pt, mark=*, mark size=1.5pt] coordinates {{{coords(c_etatau)}}};
\addlegendentry{{$\eta_\perp$ ($\tau_Q$ gap)}}
\addplot[prdblue, line width=1.3pt, mark=square*, mark size=1.6pt] coordinates {{{coords(c_eta190)}}};
\addlegendentry{{$\eta_\perp$ (190 s, inst.)}}
\addplot[only marks, mark=diamond, mark size=2.35pt, prdorange, line width=0.82pt] coordinates {{{coords(c_gal190)}}};
\addlegendentry{{190 s + 4-yr Gal.}}

% --- (d) Mass scaling: refitting share ---
\nextgroupplot[
  title={{(d)\ \ Remnant-mass scaling: refitting share}},
  xmode=log,
  xlabel={{Redshifted remnant mass $M_{{f,z}}$ [$10^6\,M_\odot$]}},
  ylabel={{Refitting share $f_{{\rm refit}}$ (\%)}},
  xmin=0.9, xmax=11.4, ymin=0, ymax=104,
  xtick={{1,2,3,5,10}},
  xticklabels={{1,2,3,5,10}},
  ytick={{0,25,50,75,100}},
  legend style={{at={{(0.99,0.02)}}, anchor=south east, font=\fontsize{{7.0}}{{8.0}}\selectfont}},
]
\addplot[prdgray, dashed, line width=0.65pt, forget plot] coordinates {{(0.9,50) (11.4,50)}};
\addplot[prdgray, dotted, line width=0.65pt, forget plot] coordinates {{(3,0) (3,104)}};
\addplot[name path=d_lo, draw=none, forget plot] coordinates {{{coords(d_ref190_lo)}}};
\addplot[name path=d_hi, draw=none, forget plot] coordinates {{{coords(d_ref190_hi)}}};
\addplot[fillorange, opacity=0.38, forget plot] fill between[of=d_lo and d_hi];

\addplot[prdblue, dashed, line width=1.2pt, mark=*, mark size=1.5pt] coordinates {{{coords(d_reftau)}}};
\addlegendentry{{$\tau_Q$ gap (inst.)}}
\addplot[prdorange, line width=1.3pt, mark=square*, mark size=1.6pt] coordinates {{{coords(d_ref190)}}};
\addlegendentry{{190-s gap (inst.)}}
\addplot[only marks, mark=diamond, mark size=2.35pt, prdteal, line width=0.82pt] coordinates {{{coords(d_gal190)}}};
\addlegendentry{{190 s + 4-yr Gal.}}
\end{{groupplot}}
\end{{tikzpicture}}
\end{{document}}
"""
    return HEADER + body


def build_figure4():
    rs = json.loads((RS_RES / "stress_tests_summary.json").read_text(encoding="utf-8"))

    # Panel (a): Two-channel 9-mode gap-position scan (190s)
    pos_map = rs["suite3_gap_position"]["190s"]
    xs_pos = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    a_etaq = [(x, 100 * pos_map[f"{x:.1f}"]["q_retention_median"]) for x in xs_pos]
    a_eta = [(x, 100 * pos_map[f"{x:.1f}"]["eta_median"]) for x in xs_pos]
    a_etalo = [(x, 100 * pos_map[f"{x:.1f}"]["eta_q1"]) for x in xs_pos]
    a_etahi = [(x, 100 * pos_map[f"{x:.1f}"]["eta_q3"]) for x in xs_pos]
    a_ref = [(x, 100 * pos_map[f"{x:.1f}"]["refit_median"]) for x in xs_pos]
    a_reflo = [(x, 100 * pos_map[f"{x:.1f}"]["refit_q1"]) for x in xs_pos]
    a_refhi = [(x, 100 * pos_map[f"{x:.1f}"]["refit_q3"]) for x in xs_pos]

    # Panel (b): Two-channel 9-mode gap-duration scan (at 3 tau_Q)
    w_map = rs["suite3_gap_width"]
    ws = [30, 60, 90, 120, 150, 190, 240, 300]
    b_etaq = [(w, 100 * w_map[str(w)]["q_retention_median"]) for w in ws]
    b_eta = [(w, 100 * w_map[str(w)]["eta_median"]) for w in ws]
    b_etalo = [(w, 100 * w_map[str(w)]["eta_q1"]) for w in ws]
    b_etahi = [(w, 100 * w_map[str(w)]["eta_q3"]) for w in ws]
    b_ref = [(w, 100 * w_map[str(w)]["refit_median"]) for w in ws]

    # Panel (c): Spectator-mode Gaussian prior sweep
    p_labels = ["inf", "1", "0.3", "0.1", "0.03", "0.01", "0"]
    p1000 = rs["suite2_priors"]["spectator_amp/rho_1000"]
    p200 = rs["suite2_priors"]["spectator_amp/rho_200"]
    c_eta1000 = [(i, 100 * p1000[lbl]["eta_median"]) for i, lbl in enumerate(p_labels)]
    c_ref1000 = [(i, 100 * p1000[lbl]["refit_median"]) for i, lbl in enumerate(p_labels)]
    c_eta200 = [(i, 100 * p200[lbl]["eta_median"]) for i, lbl in enumerate(p_labels)]
    c_ref200 = [(i, 100 * p200[lbl]["refit_median"]) for i, lbl in enumerate(p_labels)]

    # Panel (d): Upstream single-link preservation & staggered masks
    lmap = rs["suite3_links_staggered"]
    order = [
        ("stagger_45s", r"Stagger 45 s", "prdgray"),
        ("shared_190s", r"Shared $A,E$", "prdorange"),
        ("stagger_95s", r"Stagger 95 s", "prdgray"),
        ("link23_keepX2", r"Arm 2--3 ($X_2$)", "prdteal"),
        ("stagger_190s", r"Stagger 190 s", "prdblue"),
        ("link12_keepZ2", r"Arm 1--2 ($Z_2$)", "prdteal"),
        ("link31_keepY2", r"Arm 3--1 ($Y_2$)", "prdteal"),
        ("A_only_190s", r"$A$ only ($E$ ok)", "prdblue"),
    ]
    d_draw = []
    yticks_d = []
    yticklabels_d = []
    for idx, (key, lbl, col) in enumerate(order):
        s = lmap[key]["retained_fraction"]
        q1, med, q3 = 100 * s["q1"], 100 * s["median"], 100 * s["q3"]
        yticks_d.append(str(idx))
        yticklabels_d.append("{" + lbl + "}")
        d_draw.append(
            f"\\addplot[{col}, line width=1.65pt, forget plot] coordinates {{({q1:.2f},{idx}) ({q3:.2f},{idx})}};\n"
            f"\\addplot[only marks, mark=*, mark size=1.95pt, {col}, forget plot] coordinates {{({med:.2f},{idx})}};\n"
            f"\\node[anchor=west, font=\\fontsize{{7.0}}{{8.2}}\\selectfont, text={col}] at (axis cs:{q3 + 1.5:.2f},{idx}) {{{med:.1f}\\%}};"
        )
    shared_med = 100 * lmap["shared_190s"]["retained_fraction"]["median"]

    body = rf"""
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{
    group size=2 by 2,
    horizontal sep=2.25cm,
    vertical sep=2.10cm,
  }},
  width=7.55cm,
  height=4.80cm,
  prd axis,
]

% --- (a) Two-channel gap-position scan ---
\nextgroupplot[
  title={{(a)\ \ Two-channel gap-position scan (190-s gap)}},
  xlabel={{Gap start after fit onset [$\tau_Q$]}},
  ylabel={{Percentage (\%)}},
  xmin=0, xmax=5, ymin=0, ymax=104,
  xtick={{0,1,2,3,4,5}},
  ytick={{0,25,50,75,100}},
  legend style={{at={{(0.98,0.02)}}, anchor=south east, font=\fontsize{{7.0}}{{8.0}}\selectfont}},
]
\addplot[prdgray, dashed, line width=0.65pt, forget plot] coordinates {{(0,50) (5,50)}};
\addplot[prdgray, dotted, line width=0.7pt, forget plot] coordinates {{(3,0) (3,104)}};
\addplot[name path=pa_elo, draw=none, forget plot] coordinates {{{coords(a_etalo)}}};
\addplot[name path=pa_ehi, draw=none, forget plot] coordinates {{{coords(a_etahi)}}};
\addplot[fillblue, opacity=0.40, forget plot] fill between[of=pa_elo and pa_ehi];
\addplot[name path=pa_rlo, draw=none, forget plot] coordinates {{{coords(a_reflo)}}};
\addplot[name path=pa_rhi, draw=none, forget plot] coordinates {{{coords(a_refhi)}}};
\addplot[fillorange, opacity=0.35, forget plot] fill between[of=pa_rlo and pa_rhi];

\addplot[prdteal, dashed, line width=1.15pt] coordinates {{{coords(a_etaq)}}};
\addlegendentry{{Isolated $\eta_Q$}}
\addplot[prdblue, line width=1.3pt, mark=*, mark size=1.45pt] coordinates {{{coords(a_eta)}}};
\addlegendentry{{Distinguishable $\eta_\perp$}}
\addplot[prdorange, line width=1.3pt, mark=square*, mark size=1.4pt] coordinates {{{coords(a_ref)}}};
\addlegendentry{{Refitting share $f_{{\rm refit}}$}}

% --- (b) Two-channel gap-duration scan ---
\nextgroupplot[
  title={{(b)\ \ Gap-duration scan (start at $3\tau_Q$)}},
  xlabel={{Shared gap width [s]}},
  ylabel={{Percentage (\%)}},
  xmin=22, xmax=308, ymin=0, ymax=104,
  xtick={{30,90,150,190,240,300}},
  ytick={{0,25,50,75,100}},
  legend style={{at={{(0.03,0.03)}}, anchor=south west, font=\fontsize{{7.0}}{{8.0}}\selectfont}},
]
\addplot[prdgray, dashed, line width=0.65pt, forget plot] coordinates {{(22,50) (308,50)}};
\addplot[prdgray, dotted, line width=0.7pt, forget plot] coordinates {{(190,0) (190,104)}};
\addplot[name path=pb_elo, draw=none, forget plot] coordinates {{{coords(b_etalo)}}};
\addplot[name path=pb_ehi, draw=none, forget plot] coordinates {{{coords(b_etahi)}}};
\addplot[fillblue, opacity=0.42, forget plot] fill between[of=pb_elo and pb_ehi];

\addplot[prdteal, dashed, line width=1.15pt] coordinates {{{coords(b_etaq)}}};
\addlegendentry{{Isolated $\eta_Q$}}
\addplot[prdblue, line width=1.3pt, mark=*, mark size=1.5pt] coordinates {{{coords(b_eta)}}};
\addlegendentry{{Distinguishable $\eta_\perp$}}
\addplot[prdorange, line width=1.3pt, mark=square*, mark size=1.45pt] coordinates {{{coords(b_ref)}}};
\addlegendentry{{Refitting share $f_{{\rm refit}}$}}

% --- (c) Spectator-mode Gaussian prior sweep ---
\nextgroupplot[
  title={{(c)\ \ Spectator-mode Gaussian prior (190-s gap)}},
  xlabel={{Prior width $\sigma_{{\rm spec}}/|a_{{220}}|$}},
  ylabel={{Percentage (\%)}},
  xmin=-0.35, xmax=6.35, ymin=0, ymax=104,
  xtick={{0,1,2,3,4,5,6}},
  xticklabels={{$\infty$,$1$,$0.3$,$0.1$,$0.03$,$0.01$,$0$}},
  ytick={{0,25,50,75,100}},
  legend columns=2,
  legend style={{at={{(0.50,0.98)}}, anchor=north, column sep=6pt, font=\fontsize{{7.0}}{{8.0}}\selectfont}},
]
\addplot[prdgray, dashed, line width=0.65pt, forget plot] coordinates {{(-0.35,50) (6.35,50)}};
\addplot[prdorange, line width=1.3pt, mark=square*, mark size=1.55pt] coordinates {{{coords(c_ref1000)}}};
\addlegendentry{{$f_{{\rm refit}}$ ($\rho=1000$)}}
\addplot[prdblue, line width=1.3pt, mark=*, mark size=1.55pt] coordinates {{{coords(c_eta1000)}}};
\addlegendentry{{$\eta_\perp$ ($\rho=1000$)}}
\addplot[prdorange, dashed, line width=1.1pt, mark=square, mark size=1.55pt] coordinates {{{coords(c_ref200)}}};
\addlegendentry{{$f_{{\rm refit}}$ ($\rho=200$)}}
\addplot[prdblue, dashed, line width=1.1pt, mark=o, mark size=1.55pt] coordinates {{{coords(c_eta200)}}};
\addlegendentry{{$\eta_\perp$ ($\rho=200$)}}

% --- (d) Upstream single-link & staggered masks ---
\nextgroupplot[
  title={{(d)\ \ Upstream link preservation and staggered gaps}},
  xlabel={{Distinguishable retention $\eta_\perp$ (\%)}},
  xmin=22, xmax=110, ymin=-0.7, ymax=7.7,
  xtick={{25,50,75,100}},
  ytick={{{",".join(yticks_d)}}},
  yticklabels={{{",".join(yticklabels_d)}}},
  ymajorgrids=false,
  xmajorgrids=true,
  grid style={{color=prdgrid, line width=0.55pt}},
  yticklabel style={{font=\fontsize{{7.3}}{{8.4}}\selectfont}},
]
\addplot[prdorange, dashed, line width=0.72pt, forget plot] coordinates {{({shared_med:.3f},-0.7) ({shared_med:.3f},7.7)}};
{chr(10).join(d_draw)}
\end{{groupplot}}
\end{{tikzpicture}}
\end{{document}}
"""
    return HEADER + body


def main():
    parser = argparse.ArgumentParser(description="Build standalone PGFPlots sources for Figures 3 and 4.")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Also compile with pdflatex and copy the resulting PDFs into figures/.",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "geometry_mass_fig.tex").write_text(build_figure3(), encoding="utf-8", newline="\n")
    (OUT_DIR / "stress_robustness_fig.tex").write_text(build_figure4(), encoding="utf-8", newline="\n")
    print(f"Wrote PGFPlots sources to {OUT_DIR}")
    if args.compile:
        fig_dir = ROOT / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for src_name, dst_name in (
            ("geometry_mass_fig", "geometry_mass.pdf"),
            ("stress_robustness_fig", "stress_robustness.pdf"),
        ):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{src_name}.tex"],
                cwd=OUT_DIR,
                check=True,
            )
            shutil.copy2(OUT_DIR / f"{src_name}.pdf", fig_dir / dst_name)
        print(f"Compiled PDFs into {fig_dir}")


if __name__ == "__main__":
    main()
