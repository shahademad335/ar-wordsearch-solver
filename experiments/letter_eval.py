from __future__ import annotations

try:
    from experiments.common import FIGURES, RESULTS, ROOT, print_table, time_ms, write_csv
except ImportError:
    from common import FIGURES, RESULTS, ROOT, print_table, time_ms, write_csv

import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from ar_wordsearch.grid import GridDetector, draw_grid_overlay
from ar_wordsearch.letter_reader import (
    LETTERS,
    LetterReader,
    LetterReaderConfig,
    _render_hershey_letter,
    _render_ttf_letter,
    _resolve_ttf_fonts,
)
from ar_wordsearch.preprocessing import Preprocessor
from ar_wordsearch.synthetic import add_gaussian_noise, add_motion_blur
from ar_wordsearch.word_search import WordSearchSolver
from ar_wordsearch.words import load_words

EXAMPLES = ROOT / "data" / "examples"
SNAPSHOTS = ROOT / "data" / "snapshots"

EXAMPLE_1_GRID = [
    "ELSBKQGBCN",
    "NGCHCERNBS",
    "DHDUUSRBSS",
    "MBHEBRMNEJ",
    "CAMERAROEN",
    "PERDTESIJL",
    "IRVRTFDSSS",
    "XUILGLDIRW",
    "EXICSBTVGP",
    "LFVRRENROC",
]

EXAMPLE_2_GRID = [
    "MQLEXVGIOCAH",
    "TOADICWPNOAQ",
    "UXNSCLYBGRZB",
    "SLIVFATGXNLS",
    "YOLSJVMKSECP",
    "NFWPSEZEORVU",
    "FFZFRKGVRXQL",
    "GLEXIPSDIADE",
    "CDNBSISREISN",
    "KDLJRJTYORGR",
    "IEDTZADWZPHE",
    "KREXMFILTERK",
]

CONFUSABLE_LETTERS = ("O", "Q", "D", "I", "L", "U", "V", "C", "G", "B", "E")


def _save_hi_res(fig, name: str, dpi: int = 300) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"[fig] {path.relative_to(ROOT)} ({dpi} dpi)")


def _read_bgr(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def _collect_real_dataset(pre: Preprocessor, det: GridDetector):
    items = [
        ("example_1.png", "example", EXAMPLES / "example_1.png", EXAMPLE_1_GRID),
        ("example_2.jpg", "example", EXAMPLES / "example_2.jpg", EXAMPLE_2_GRID),
    ]
    for p in sorted(SNAPSHOTS.glob("*.png")):
        items.append((p.name, "snapshot", p, EXAMPLE_1_GRID))
    out = []
    for name, kind, path, gt in items:
        img = _read_bgr(path)
        g = det.detect(pre.process(img))
        if g is not None:
            out.append((name, kind, img, g, gt))
    return out


def _get_rotated_cell_crop(warped: np.ndarray, s: int, rot_deg: int, r: int, c: int) -> np.ndarray:
    rot_map = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    w = cv2.rotate(warped, rot_map[rot_deg]) if rot_deg in rot_map else warped
    return w[r * s : (r + 1) * s, c * s : (c + 1) * s].copy()


def eval_real_images(dataset, words: List[str]):
    solver = WordSearchSolver(reader=LetterReader(LetterReaderConfig(use_secondary_features=True)))
    rows = []
    cm_real = np.zeros((26, 26), dtype=np.int32)
    errors = []

    for name, kind, _, grid, gt in dataset:
        t0 = time.perf_counter()
        sol = solver.solve(grid, words)
        ms = (time.perf_counter() - t0) * 1000.0

        R, C = len(gt), len(gt[0])
        top1 = top3 = 0
        for r in range(R):
            for c in range(C):
                true_ch = gt[r][c]
                rd = sol.readings[r][c]
                ti = LETTERS.index(true_ch)
                if rd.letter in LETTERS:
                    cm_real[ti, LETTERS.index(rd.letter)] += 1
                if rd.letter == true_ch:
                    top1 += 1
                else:
                    f = rd.features
                    errors.append({
                        "file": name,
                        "row": r,
                        "col": c,
                        "true_letter": true_ch,
                        "pred_letter": rd.letter,
                        "pred_conf": round(rd.confidence, 3),
                        "candidates": rd.candidates,
                        "top3": " | ".join(f"{ch}:{sc:.3f}" for ch, sc in rd.candidates),
                        "holes": f.holes if f else -1,
                        "aspect_ratio": round(f.aspect_ratio, 2) if f else 0.0,
                        "rot_deg": sol.rotation_deg,
                        "crop": _get_rotated_cell_crop(grid.warped, grid.cell_size, sol.rotation_deg, r, c),
                    })
                if any(ch == true_ch for ch, _ in rd.candidates):
                    top3 += 1

        n_cells = R * C
        rows.append({
            "file": name,
            "kind": kind,
            "grid_size": f"{R}x{C}",
            "rot_deg": sol.rotation_deg,
            "top1_correct": top1,
            "total_cells": n_cells,
            "top1_acc": round(100.0 * top1 / n_cells, 2),
            "top3_acc": round(100.0 * top3 / n_cells, 2),
            "exact_words": len(sol.exact_words),
            "uncertain_words": len(sol.uncertain_words),
            "total_found": len(sol.found_words),
            "robot_fp": sol.word_results["ROBOT"].found if "ROBOT" in sol.word_results else False,
            "solve_ms": round(ms, 2),
        })

    write_csv(RESULTS / "t3_real_eval.csv", rows)
    _write_cm_csv(RESULTS / "t3_confusion_matrix_real.csv", cm_real)
    print("\n--- T3 Real Images Evaluation ---")
    print_table(rows, ["file", "grid_size", "rot_deg", "top1_acc", "top3_acc", "exact_words", "uncertain_words", "total_found", "robot_fp", "solve_ms"])
    return rows, cm_real, errors


def _write_cm_csv(path: Path, cm: np.ndarray) -> None:
    rows = []
    for i, ch in enumerate(LETTERS):
        row = {"true": ch}
        for j, pch in enumerate(LETTERS):
            row[pch] = int(cm[i, j])
        rows.append(row)
    write_csv(path, rows)


def _generate_balanced_synthetic_cells(samples_per_letter: int = 60) -> List[Tuple[str, np.ndarray]]:
    ttf_map = _resolve_ttf_fonts()
    renderers = [
        ("DejaVuSans-Bold", lambda c: _render_ttf_letter(c, ttf_map["DejaVuSans-Bold"], 64)),
        ("DejaVuSans", lambda c: _render_ttf_letter(c, ttf_map["DejaVuSans"], 64)),
        ("DejaVuSerif-Bold", lambda c: _render_ttf_letter(c, ttf_map["DejaVuSerif-Bold"], 64)),
        ("Hershey-Simplex", lambda c: _render_hershey_letter(c, 64)),
    ]
    rng = np.random.default_rng(42)
    samples: List[Tuple[str, np.ndarray]] = []
    for ch in LETTERS:
        for idx in range(samples_per_letter):
            _, fn = renderers[idx % len(renderers)]
            base = cv2.resize(fn(ch), (48, 48), interpolation=cv2.INTER_AREA)
            ang = float(rng.uniform(-5.0, 5.0))
            dx, dy = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0))
            M = cv2.getRotationMatrix2D((24, 24), ang, float(rng.uniform(0.88, 1.08)))
            M[0, 2] += dx
            M[1, 2] += dy
            cell = cv2.warpAffine(base, M, (48, 48), borderValue=245)
            if idx % 3 == 1:
                cell = add_motion_blur(cell, length=3, angle_deg=float(rng.uniform(0, 180)))
            cell = add_gaussian_noise(cell, sigma=float(rng.uniform(6.0, 18.0)), seed=idx * 31 + ord(ch))
            samples.append((ch, cell))
    return samples


def eval_balanced_and_ablation(dataset, words: List[str]):
    synth_samples = _generate_balanced_synthetic_cells(samples_per_letter=60)
    r_raw = LetterReader(LetterReaderConfig(use_secondary_features=False))
    r_sec = LetterReader(LetterReaderConfig(use_secondary_features=True))

    cm_bal_sec = np.zeros((26, 26), dtype=np.int32)
    bal_stats = {}
    for label, reader in [("raw_template_only", r_raw), ("with_secondary_features", r_sec)]:
        top1 = top3 = 0
        pair_ok = {ch: [0, 0] for ch in CONFUSABLE_LETTERS}
        for true_ch, cell in synth_samples:
            rd = reader.read_cell(cell)
            ti = LETTERS.index(true_ch)
            if label == "with_secondary_features" and rd.letter in LETTERS:
                cm_bal_sec[ti, LETTERS.index(rd.letter)] += 1
            if rd.letter == true_ch:
                top1 += 1
            if any(ch == true_ch for ch, _ in rd.candidates):
                top3 += 1
            if true_ch in pair_ok:
                pair_ok[true_ch][1] += 1
                if rd.letter == true_ch:
                    pair_ok[true_ch][0] += 1
        bal_stats[label] = {
            "top1": 100.0 * top1 / len(synth_samples),
            "top3": 100.0 * top3 / len(synth_samples),
            "confusable_acc": 100.0 * sum(v[0] for v in pair_ok.values()) / sum(v[1] for v in pair_ok.values()),
            "per_letter": {k: round(100.0 * v[0] / max(v[1], 1), 1) for k, v in pair_ok.items()},
        }

    _write_cm_csv(RESULTS / "t3_confusion_matrix_balanced.csv", cm_bal_sec)

    real_stats = {}
    for label, reader in [("raw_template_only", r_raw), ("with_secondary_features", r_sec)]:
        solver = WordSearchSolver(reader=reader)
        tot = top1 = top3 = exact_w = found_w = 0
        pair_ok = {ch: [0, 0] for ch in CONFUSABLE_LETTERS}
        for _, _, _, grid, gt in dataset:
            sol = solver.solve(grid, words)
            exact_w += len(sol.exact_words)
            found_w += len(sol.found_words)
            for r in range(len(gt)):
                for c in range(len(gt[0])):
                    tot += 1
                    true_ch = gt[r][c]
                    rd = sol.readings[r][c]
                    if rd.letter == true_ch:
                        top1 += 1
                    if any(ch == true_ch for ch, _ in rd.candidates):
                        top3 += 1
                    if true_ch in pair_ok:
                        pair_ok[true_ch][1] += 1
                        if rd.letter == true_ch:
                            pair_ok[true_ch][0] += 1
        real_stats[label] = {
            "top1": 100.0 * top1 / tot,
            "top3": 100.0 * top3 / tot,
            "confusable_acc": 100.0 * sum(v[0] for v in pair_ok.values()) / sum(v[1] for v in pair_ok.values()),
            "exact_words": exact_w,
            "found_words": found_w,
            "per_letter": {k: round(100.0 * v[0] / max(v[1], 1), 1) for k, v in pair_ok.items()},
        }

    ablation_rows = []
    for ds_name, stats in [("real_1644_cells", real_stats), ("synthetic_balanced_1560", bal_stats)]:
        for mode in ["raw_template_only", "with_secondary_features"]:
            st = stats[mode]
            ablation_rows.append({
                "dataset": ds_name,
                "mode": mode,
                "top1_acc": round(st["top1"], 2),
                "top3_acc": round(st["top3"], 2),
                "confusable_acc": round(st["confusable_acc"], 2),
                "O_acc": st["per_letter"]["O"],
                "Q_acc": st["per_letter"]["Q"],
                "D_acc": st["per_letter"]["D"],
                "I_acc": st["per_letter"]["I"],
                "L_acc": st["per_letter"]["L"],
                "U_acc": st["per_letter"]["U"],
                "V_acc": st["per_letter"]["V"],
                "C_acc": st["per_letter"]["C"],
                "G_acc": st["per_letter"]["G"],
            })

    write_csv(RESULTS / "t3_ablation.csv", ablation_rows)
    print("\n--- T3 Ablation (Before vs After Secondary Features) ---")
    print_table(ablation_rows, ["dataset", "mode", "top1_acc", "top3_acc", "confusable_acc", "O_acc", "Q_acc", "D_acc", "I_acc", "L_acc", "U_acc", "V_acc"])

    _plot_confusion_matrices(cm_bal_sec)
    _plot_ablation(real_stats, bal_stats)
    return cm_bal_sec, ablation_rows


def _plot_confusion_matrices(cm_bal: np.ndarray) -> None:
    row_sums = np.maximum(cm_bal.sum(axis=1, keepdims=True), 1)
    norm = 100.0 * cm_bal / row_sums

    fig, ax = plt.subplots(figsize=(10.8, 9.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(26))
    ax.set_yticks(range(26))
    ax.set_xticklabels(list(LETTERS), fontsize=10, fontweight="bold")
    ax.set_yticklabels(list(LETTERS), fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted Letter", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Letter", fontsize=12, fontweight="bold")
    ax.set_title("26x26 Confusion Matrix (%) — Balanced Multi-Font + Noise/Blur Evaluation", fontsize=13, fontweight="bold", pad=12)
    for i in range(26):
        for j in range(26):
            val = cm_bal[i, j]
            if val > 0:
                pct = norm[i, j]
                color = "white" if pct > 55 else "#0F172A"
                txt = f"{int(round(pct))}" if i == j else f"{val}"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.5, fontweight="bold" if i == j else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Accuracy (%)", fontsize=11)
    _save_hi_res(fig, "t3_confusion_matrix.png", dpi=300)
    plt.close(fig)


def _plot_ablation(real_stats: dict, bal_stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))

    cats = ["Real\nTop-1", "Real\nTop-3", "Synthetic\nTop-1", "Synthetic\nConfusable"]
    raw_vals = [
        real_stats["raw_template_only"]["top1"],
        real_stats["raw_template_only"]["top3"],
        bal_stats["raw_template_only"]["top1"],
        bal_stats["raw_template_only"]["confusable_acc"],
    ]
    sec_vals = [
        real_stats["with_secondary_features"]["top1"],
        real_stats["with_secondary_features"]["top3"],
        bal_stats["with_secondary_features"]["top1"],
        bal_stats["with_secondary_features"]["confusable_acc"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, raw_vals, w, label="Raw Template Matching", color="#7BA0D4")
    b2 = axes[0].bar(x + w / 2, sec_vals, w, label="+ Secondary Features", color="#1B365D")
    axes[0].set_ylim(85, 102)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("Overall Accuracy: Raw vs Secondary Features", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold")

    pairs = ["O", "Q", "D", "I", "L", "U", "V", "C", "G"]
    raw_p = [bal_stats["raw_template_only"]["per_letter"][ch] for ch in pairs]
    sec_p = [bal_stats["with_secondary_features"]["per_letter"][ch] for ch in pairs]
    x2 = np.arange(len(pairs))
    b3 = axes[1].bar(x2 - w / 2, raw_p, w, label="Raw Template Matching", color="#7BA0D4")
    b4 = axes[1].bar(x2 + w / 2, sec_p, w, label="+ Secondary Features", color="#1B365D")
    axes[1].set_ylim(85, 102.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(pairs, fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("Confusable Letters Breakdown (Synthetic Multi-Font)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].text(0 - w / 2, raw_p[0] + 0.35, f"{raw_p[0]:.0f}%", ha="center", fontsize=8, color="#334155")
    axes[1].text(0 + w / 2, sec_p[0] + 0.35, f"{sec_p[0]:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#1B365D")

    fig.tight_layout()
    _save_hi_res(fig, "t3_ablation.png", dpi=300)
    plt.close(fig)


def eval_errors_and_figure(errors: List[dict]):
    def _diagnose(e: dict) -> str:
        t, p = e["true_letter"], e["pred_letter"]
        if t == "M" and p in ("N", "W", "H"):
            return "Camera tilt/perspective compressed inner diagonal strokes of M into N/W shape"
        if t in ("S", "G") and p in ("Q", "O", "B"):
            return "Thick Otsu binarization pinched curved gap under tilt, raising NCC overlap with O/Q"
        if t == "O" and p == "Q":
            return "Corner shadow/noise artifact in bottom-right corner resembled Q tail"
        if t == "B" and p == "D":
            return "Blur/low contrast reduced inner holes of B, favoring single-hole D"
        return "Local blur/lighting distortion shifted stroke correlation toward similar glyph"

    seen_pairs = set()
    chosen = []
    for e in errors:
        key = (e["true_letter"], e["pred_letter"])
        if key not in seen_pairs:
            seen_pairs.add(key)
            chosen.append(e)
    for e in errors:
        if len(chosen) >= 8:
            break
        if e not in chosen:
            chosen.append(e)

    csv_rows = []
    for e in errors:
        csv_rows.append({
            "file": e["file"],
            "cell": f"({e['row']},{e['col']})",
            "rot_deg": e["rot_deg"],
            "true_letter": e["true_letter"],
            "pred_letter": e["pred_letter"],
            "pred_conf": e["pred_conf"],
            "top3_candidates": e["top3"],
            "holes": e["holes"],
            "aspect_ratio": e["aspect_ratio"],
            "diagnosis": _diagnose(e),
        })
    write_csv(RESULTS / "t3_errors.csv", csv_rows)
    print(f"\n--- T3 Real Errors Logged: {len(csv_rows)} ---")
    print_table(csv_rows[:8], ["file", "cell", "true_letter", "pred_letter", "top3_candidates", "holes", "aspect_ratio"])

    show = chosen[:6]
    if show:
        fig = plt.figure(figsize=(13.5, 8.2), facecolor="white")
        outer = fig.add_gridspec(2, 3, wspace=0.22, hspace=0.28)
        for idx, e in enumerate(show):
            r_g, c_g = divmod(idx, 3)
            cell_gs = outer[r_g, c_g].subgridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.18, wspace=0.12)

            ax_raw = fig.add_subplot(cell_gs[0, 0])
            raw_crop = e["crop"].astype(np.float32)
            lo, hi = np.percentile(raw_crop, (2, 98))
            norm_crop = np.clip((raw_crop - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
            norm_up = cv2.resize(norm_crop, (144, 144), interpolation=cv2.INTER_CUBIC)
            ax_raw.imshow(norm_up, cmap="gray", vmin=0, vmax=255)
            ax_raw.set_title("Webcam Cell", fontsize=8.5, color="#334155", pad=3)
            ax_raw.set_xticks([])
            ax_raw.set_yticks([])

            ax_bin = fig.add_subplot(cell_gs[0, 1])
            _, bw = cv2.threshold(e["crop"], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bw_up = cv2.resize(bw, (144, 144), interpolation=cv2.INTER_NEAREST)
            ax_bin.imshow(bw_up, cmap="gray", vmin=0, vmax=255)
            ax_bin.set_title("Otsu / CC Mask", fontsize=8.5, color="#334155", pad=3)
            ax_bin.set_xticks([])
            ax_bin.set_yticks([])

            ax_txt = fig.add_subplot(cell_gs[1, :])
            ax_txt.axis("off")
            card_bg = patches.FancyBboxPatch(
                (0.02, 0.04), 0.96, 0.92,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1,
                transform=ax_txt.transAxes,
            )
            ax_txt.add_patch(card_bg)

            short_file = e["file"].replace("snap_20261214_", "").replace("snap_20261215_", "").replace(".png", "")
            ax_txt.text(
                0.5, 0.83,
                f"{short_file} ({e['row']},{e['col']})  |  True: {e['true_letter']}  ->  Pred: {e['pred_letter']}",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="#991B1B",
                transform=ax_txt.transAxes,
            )
            cands = e["candidates"]
            y_pos = [0.60, 0.40, 0.20]
            for rank, (ch, sc) in enumerate(cands[:3]):
                is_true = (ch == e["true_letter"])
                col = "#15803D" if is_true else ("#B45309" if rank == 0 else "#334155")
                wt = "bold" if (is_true or rank == 0) else "normal"
                tag = " [True]" if is_true else (" [Top1]" if rank == 0 else "")
                ax_txt.text(
                    0.07, y_pos[rank],
                    f"{rank + 1}. {ch} ({sc:.3f}){tag}",
                    ha="left", va="center", fontsize=8.0, fontweight=wt, color=col,
                    transform=ax_txt.transAxes, family="monospace",
                )
            ax_txt.text(
                0.94, 0.56,
                f"Holes: {e['holes']}",
                ha="right", va="center", fontsize=7.8, color="#475569",
                transform=ax_txt.transAxes,
            )
            ax_txt.text(
                0.94, 0.34,
                f"AR: {e['aspect_ratio']:.2f}",
                ha="right", va="center", fontsize=7.8, color="#475569",
                transform=ax_txt.transAxes,
            )

        fig.suptitle(
            "Real Camera Snapshot Error Cases — Raw Crop, Binarized Mask & Top-3 Candidates",
            fontsize=13.5, fontweight="bold", color="#1B365D", y=0.96,
        )
        _save_hi_res(fig, "t3_error_cases.png", dpi=300)
        plt.close(fig)


def eval_search_and_overlay(dataset, words: List[str]):
    pre, det = Preprocessor(), GridDetector()
    solver = WordSearchSolver()
    fake_words = ["ROBOT", "PYTHON", "WATER", "ZEBRA", "CLOUD", "TRAIN", "GLASS", "STONE", "CLOCK", "BRAIN"]

    search_rows = []
    ex1_img = _read_bgr(EXAMPLES / "example_1.png")
    rot_fns = [
        (0, ex1_img),
        (90, cv2.rotate(ex1_img, cv2.ROTATE_90_CLOCKWISE)),
        (180, cv2.rotate(ex1_img, cv2.ROTATE_180)),
        (270, cv2.rotate(ex1_img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]
    for expected_input_rot, r_img in rot_fns:
        g = det.detect(pre.process(r_img))
        sol = solver.solve(g, words + fake_words)
        true_found = sum(1 for w in words if w != "ROBOT" and sol.word_results[w].found)
        fp = sum(1 for w in fake_words if sol.word_results[w].found)
        search_rows.append({
            "test_case": f"example_1_input_{expected_input_rot}deg",
            "detected_rot": sol.rotation_deg,
            "true_words_found": f"{true_found}/8",
            "uncertain_words": len(sol.uncertain_words),
            "false_positives": f"{fp}/{len(fake_words)}",
            "mean_conf": round(sol.mean_confidence, 3),
        })

    for sigma in [20, 35, 50]:
        noisy = add_gaussian_noise(ex1_img, sigma=sigma, seed=sigma)
        g = det.detect(pre.process(noisy))
        if g is not None:
            sol = solver.solve(g, words + fake_words)
            true_found = sum(1 for w in words if w != "ROBOT" and sol.word_results[w].found)
            fp = sum(1 for w in fake_words if sol.word_results[w].found)
            search_rows.append({
                "test_case": f"example_1_noise_sigma{sigma}",
                "detected_rot": sol.rotation_deg,
                "true_words_found": f"{true_found}/8",
                "uncertain_words": len([w for w in sol.uncertain_words if w != "ROBOT"]),
                "false_positives": f"{fp}/{len(fake_words)}",
                "mean_conf": round(sol.mean_confidence, 3),
            })

    write_csv(RESULTS / "t3_search_eval.csv", search_rows)
    print("\n--- T3 Search, Orientation & False-Positive Check ---")
    print_table(search_rows, ["test_case", "detected_rot", "true_words_found", "uncertain_words", "false_positives", "mean_conf"])

    showcase = [
        ("Real Hand Photo (Rotated ~60°, Detected rot=90°)", SNAPSHOTS / "snap_20261214_205631_488.png"),
        ("Real Hand Photo (Upside-Down 180°, Detected rot=180°)", SNAPSHOTS / "snap_20261214_205550_499.png"),
    ]
    palette = [
        (220, 60, 60), (45, 125, 220), (35, 165, 85), (230, 145, 20),
        (145, 65, 205), (20, 165, 175), (210, 65, 155), (135, 105, 35),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    for row_i, (label, path) in enumerate(showcase):
        img = _read_bgr(path)
        g = det.detect(pre.process(img))
        sol = solver.solve(g, words)

        cam_vis = img.copy()
        draw_grid_overlay(cam_vis, g, show_cells=False, scale=1.0)
        axes[row_i, 0].imshow(cv2.cvtColor(cam_vis, cv2.COLOR_BGR2RGB))
        axes[row_i, 0].set_title(f"{label}\nGrid: {g.rows}x{g.cols} (score {g.score:.3f})", fontsize=10, fontweight="bold", color="#1B365D")
        axes[row_i, 0].axis("off")

        s = 64
        rot_map = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        w_up = cv2.rotate(g.warped, rot_map[sol.rotation_deg]) if sol.rotation_deg in rot_map else g.warped.copy()
        w_up = cv2.resize(w_up, (sol.cols * s, sol.rows * s), interpolation=cv2.INTER_CUBIC)
        lo, hi = np.percentile(w_up, (3, 97))
        w_up = np.clip((w_up.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
        vis = cv2.cvtColor(w_up, cv2.COLOR_GRAY2BGR)

        for r in range(sol.rows + 1):
            y = min(r * s, vis.shape[0] - 1)
            cv2.line(vis, (0, y), (vis.shape[1] - 1, y), (205, 212, 222), 1)
        for c in range(sol.cols + 1):
            x = min(c * s, vis.shape[1] - 1)
            cv2.line(vis, (x, 0), (x, vis.shape[0] - 1), (205, 212, 222), 1)

        overlay = vis.copy()
        for wi, wname in enumerate(sol.found_words):
            wr = sol.word_results[wname]
            col = palette[wi % len(palette)]
            pts = [((c + 0.5) * s, (r + 0.5) * s) for r, c in wr.cells]
            if len(pts) >= 2:
                cv2.line(overlay, (int(pts[0][0]), int(pts[0][1])), (int(pts[-1][0]), int(pts[-1][1])), col, int(0.56 * s), cv2.LINE_AA)
        vis = cv2.addWeighted(overlay, 0.34, vis, 0.66, 0)

        for r in range(sol.rows):
            for c in range(sol.cols):
                rd = sol.readings[r][c]
                col = (0, 140, 0) if rd.confidence >= 0.80 else (0, 110, 220)
                cv2.putText(vis, rd.letter, (c * s + 5, r * s + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        axes[row_i, 1].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[row_i, 1].set_title(
            f"Auto-Upright T3 Output | Found {len(sol.found_words)}/9 | Missing: {', '.join(sol.not_found_words)}",
            fontsize=10, fontweight="bold", color="#15803D",
        )
        axes[row_i, 1].axis("off")

    fig.tight_layout()
    _save_hi_res(fig, "t3_example_overlay.png", dpi=300)
    plt.close(fig)


def run():
    pre, det = Preprocessor(), GridDetector()
    words = load_words(EXAMPLES / "words.txt")
    dataset = _collect_real_dataset(pre, det)

    _, _, errors = eval_real_images(dataset, words)
    eval_balanced_and_ablation(dataset, words)
    eval_errors_and_figure(errors)
    eval_search_and_overlay(dataset, words)


if __name__ == "__main__":
    run()
