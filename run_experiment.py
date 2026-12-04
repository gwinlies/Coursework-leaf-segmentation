"""
Воспроизводимый экспериментальный скрипт сравнения 5 методов сегментации
изображений и автоматизированного подсчёта листьев растений.
Сохраняет таблицы метрик (CSV/JSON) и высококачественные графики для курсовой работы.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.leaf_pipeline import generate_rosette_plant, LeafSegmentationBenchmark
from src.metrics import (
    compute_foreground_metrics,
    compute_symmetric_best_dice,
    compute_instance_ap50,
    compute_count_metrics,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 220,
})

METHODS = [
    ("exg_otsu_cc", "ExG + Оцу + связные компоненты"),
    ("exg_otsu_ws", "ExG + Оцу + водораздел EDT"),
    ("hsv_kmeans_ws", "HSV-KMeans + водораздел EDT"),
    ("slic_logreg_ws", "SLIC + Лог. регрессия + водораздел"),
    ("pixel_rf_ws", "Случайный лес (11 призм.) + водораздел"),
]

SEEDS = [11, 23, 37]
N_TRAIN = 30
N_TEST = 60

os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)

all_records = []
run_summaries = []

for run_idx, base_seed in enumerate(SEEDS, start=1):
    train_samples = [
        generate_rosette_plant(sample_id=i, seed=base_seed * 1000 + i, img_size=256)
        for i in range(N_TRAIN)
    ]
    test_samples = [
        generate_rosette_plant(sample_id=100 + i, seed=base_seed * 1000 + 500 + i, img_size=256)
        for i in range(N_TEST)
    ]

    bench = LeafSegmentationBenchmark()
    bench.fit(train_samples, pixels_per_image=1500)

    for m_code, m_name in METHODS:
        fg_ious, fg_dices, sbds, ap50s = [], [], [], []
        pred_counts, true_counts, times_ms, occs = [], [], [], []

        for s in test_samples:
            pred_fg, pred_inst, pred_cnt, elapsed_ms = bench.predict_method(s.image_rgb, m_code)
            fg_m = compute_foreground_metrics(pred_fg, s.fg_mask)
            sbd = compute_symmetric_best_dice(pred_inst, s.instance_mask)
            ap50 = compute_instance_ap50(pred_inst, s.instance_mask, iou_thr=0.5)

            fg_ious.append(fg_m["fg_iou"])
            fg_dices.append(fg_m["fg_dice"])
            sbds.append(sbd)
            ap50s.append(ap50)
            pred_counts.append(pred_cnt)
            true_counts.append(s.true_count)
            times_ms.append(elapsed_ms)
            occs.append(s.occlusion_level)

            all_records.append({
                "seed": base_seed,
                "sample_id": s.sample_id,
                "method_code": m_code,
                "method_name": m_name,
                "true_count": s.true_count,
                "pred_count": pred_cnt,
                "abs_err": abs(pred_cnt - s.true_count),
                "signed_err": pred_cnt - s.true_count,
                "occlusion_level": s.occlusion_level,
                "fg_iou": fg_m["fg_iou"],
                "fg_dice": fg_m["fg_dice"],
                "sbd": sbd,
                "ap50": ap50,
                "time_ms": elapsed_ms,
            })

        cm = compute_count_metrics(np.array(pred_counts), np.array(true_counts))
        run_summaries.append({
            "seed": base_seed,
            "method_code": m_code,
            "method_name": m_name,
            "fg_iou": float(np.mean(fg_ious)),
            "fg_dice": float(np.mean(fg_dices)),
            "SBD": float(np.mean(sbds)),
            "AP50": float(np.mean(ap50s)),
            "DiC": cm["DiC"],
            "MAE_absDiC": cm["MAE_absDiC"],
            "RMSE": cm["RMSE"],
            "ExactMatch_pct": cm["ExactMatch_pct"],
            "Within1_pct": cm["Within1_pct"],
            "R2": cm["R2"],
            "time_ms": float(np.mean(times_ms)),
        })

df_all = pd.DataFrame(all_records)
df_runs = pd.DataFrame(run_summaries)
df_all.to_csv("data/per_image_predictions.csv", index=False)
df_runs.to_csv("data/per_seed_summary.csv", index=False)

# Агрегированная таблица средних и СКО по 3 запускам (180 тестовых изображений)
agg_rows = []
for m_code, m_name in METHODS:
    sub = df_runs[df_runs["method_code"] == m_code]
    row = {"method_code": m_code, "method_name": m_name}
    for col in ["fg_iou", "fg_dice", "SBD", "AP50", "DiC", "MAE_absDiC", "RMSE", "ExactMatch_pct", "Within1_pct", "R2", "time_ms"]:
        row[f"{col}_mean"] = float(sub[col].mean())
        row[f"{col}_std"] = float(sub[col].std(ddof=1))
    agg_rows.append(row)

df_agg = pd.DataFrame(agg_rows)
df_agg.to_csv("data/aggregated_summary.csv", index=False)
print(df_agg[["method_code", "fg_iou_mean", "SBD_mean", "AP50_mean", "MAE_absDiC_mean", "Within1_pct_mean", "time_ms_mean"]].to_string(index=False))

# ----------------- Генерация иллюстраций для курсовой работы -----------------

# Рисунок 1: Архитектура конвейера сегментации и подсчёта листьев
fig, ax = plt.subplots(figsize=(9.5, 4.2))
ax.axis("off")
boxes = [
    (0.02, 0.56, 0.20, 0.30, "1. Входное RGB-\nизображение\n(top-view розетка)"),
    (0.27, 0.56, 0.21, 0.30, "2. Извлечение признаков\nи маска растения\n(ExG / HSV / 11 призм.)"),
    (0.53, 0.56, 0.21, 0.30, "3. Морфология и EDT\nпреобразование\nрасстояний"),
    (0.79, 0.56, 0.19, 0.30, "4. Маркерный\nводораздел и\nподсчёт листьев"),
    (0.15, 0.10, 0.30, 0.28, "Обучающий контур (train)\nЭталонные маски -> обучение\nЛог. регрессии и Random Forest"),
    (0.55, 0.10, 0.32, 0.28, "Контур оценки (test)\nIoU, SBD, AP@0.5, DiC, |DiC|,\nRMSE, ExactMatch, Within-1"),
]
for x, y, w, h, txt in boxes:
    rect = plt.Rectangle((x, y), w, h, facecolor="#F2F6FA", edgecolor="#2C4D6E", linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9, fontweight="bold", color="#1A2B3C")

arrow_kw = dict(arrowstyle="->", lw=1.6, color="#2C4D6E")
ax.annotate("", xy=(0.27, 0.71), xytext=(0.22, 0.71), arrowprops=arrow_kw)
ax.annotate("", xy=(0.53, 0.71), xytext=(0.48, 0.71), arrowprops=arrow_kw)
ax.annotate("", xy=(0.79, 0.71), xytext=(0.74, 0.71), arrowprops=arrow_kw)
ax.annotate("", xy=(0.37, 0.56), xytext=(0.30, 0.38), arrowprops=arrow_kw)
ax.annotate("", xy=(0.71, 0.38), xytext=(0.88, 0.56), arrowprops=arrow_kw)
plt.tight_layout()
plt.savefig("figures/fig1_architecture.png", dpi=220)
plt.close(fig)

# Рисунок 2: Визуальное сравнение сегментации на контрольном образце
train_vis = [generate_rosette_plant(i, seed=11000 + i, img_size=256) for i in range(20)]
vis_sample = generate_rosette_plant(999, seed=11504, img_size=256)
bench_vis = LeafSegmentationBenchmark()
bench_vis.fit(train_vis, pixels_per_image=1200)

cmap_inst = ListedColormap(
    [(0.08, 0.09, 0.11)] + list(plt.cm.tab20.colors) + list(plt.cm.Set3.colors)
)

fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.8))
axes = axes.ravel()
axes[0].imshow(vis_sample.image_rgb)
axes[0].set_title(f"Исходное RGB (истина: {vis_sample.true_count} л.)")
axes[0].axis("off")

axes[1].imshow(vis_sample.instance_mask, cmap=cmap_inst, vmin=0, vmax=20, interpolation="nearest")
axes[1].set_title(f"Эталонная разметка ({vis_sample.true_count} л.)")
axes[1].axis("off")

vis_methods = [
    ("exg_otsu_cc", "ExG+Оцу+CC"),
    ("exg_otsu_ws", "ExG+Оцу+Watershed"),
    ("hsv_kmeans_ws", "HSV-KMeans+Watershed"),
    ("pixel_rf_ws", "Random Forest+Watershed"),
]
for idx, (mc, title) in enumerate(vis_methods, start=2):
    _, p_inst, p_cnt, _ = bench_vis.predict_method(vis_sample.image_rgb, mc)
    sbd_v = compute_symmetric_best_dice(p_inst, vis_sample.instance_mask)
    axes[idx].imshow(p_inst, cmap=cmap_inst, vmin=0, vmax=20, interpolation="nearest")
    axes[idx].set_title(f"{title}\nПодсчёт: {p_cnt} л. | SBD={sbd_v:.3f}")
    axes[idx].axis("off")

plt.tight_layout()
plt.savefig("figures/fig2_segmentation_examples.png", dpi=220)
plt.close(fig)

# Рисунок 3: Сравнение метрик сегментации (FG IoU, SBD, AP@0.5)
fig, ax = plt.subplots(figsize=(9.2, 4.6))
y_pos = np.arange(len(METHODS))
bar_h = 0.25
short_names = [
    "ExG + Оцу + CC",
    "ExG + Оцу + WS",
    "HSV-KMeans + WS",
    "SLIC + LogReg + WS",
    "Random Forest + WS",
]
ax.barh(y_pos - bar_h, df_agg["fg_iou_mean"], height=bar_h, xerr=df_agg["fg_iou_std"], label="Семантический IoU (FG)", color="#7FA6C9", capsize=3)
ax.barh(y_pos, df_agg["SBD_mean"], height=bar_h, xerr=df_agg["SBD_std"], label="Экземплярный SBD", color="#3A6B9C", capsize=3)
ax.barh(y_pos + bar_h, df_agg["AP50_mean"], height=bar_h, xerr=df_agg["AP50_std"], label="Экземплярный AP@0.5", color="#1E3B58", capsize=3)
ax.set_yticks(y_pos)
ax.set_yticklabels(short_names)
ax.invert_yaxis()
ax.set_xlim(0.0, 1.05)
ax.set_xlabel("Значение метрики (среднее ± СКО по 3 запускам, N=180)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/fig3_segmentation_metrics.png", dpi=220)
plt.close(fig)

# Рисунок 4: Зависимость ошибки подсчёта |DiC| от уровня перекрытия листьев
fig, ax = plt.subplots(figsize=(8.8, 4.4))
df_all["occ_bin"] = pd.cut(df_all["occlusion_level"], bins=[0.0, 0.12, 0.20, 0.28, 0.50], labels=["<12%", "12–20%", "20–28%", ">28%"])
colors = ["#8C9BA5", "#4E89AE", "#43658B", "#ED6663", "#1F4068"]
for (m_code, _), s_name, col in zip(METHODS, short_names, colors):
    sub = df_all[df_all["method_code"] == m_code]
    grp = sub.groupby("occ_bin", observed=False)["abs_err"].mean()
    ax.plot(grp.index.astype(str), grp.values, marker="o", linewidth=2.0, label=s_name, color=col)
ax.set_xlabel("Доля перекрытия площади листьев в розетке")
ax.set_ylabel("Средняя абсолютная ошибка подсчёта |DiC|, шт.")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("figures/fig4_occlusion_error.png", dpi=220)
plt.close(fig)

# Рисунок 5: Диаграмма рассеяния истинного и предсказанного числа листьев для лучших методов
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
for ax_i, (mc, stitle) in enumerate([("exg_otsu_ws", "ExG + Оцу + Водораздел"), ("pixel_rf_ws", "Random Forest + Водораздел")]):
    sub = df_all[df_all["method_code"] == mc]
    rng_j = np.random.default_rng(42)
    jx = sub["true_count"] + rng_j.uniform(-0.18, 0.18, len(sub))
    jy = sub["pred_count"] + rng_j.uniform(-0.18, 0.18, len(sub))
    axes[ax_i].scatter(jx, jy, alpha=0.45, s=22, color="#2C5E8A")
    axes[ax_i].plot([4, 17], [4, 17], "k--", lw=1.2, label="Идеальный подсчёт (y = x)")
    axes[ax_i].set_xlim(4, 17)
    axes[ax_i].set_ylim(4, 17)
    axes[ax_i].set_xlabel("Эталонное число листьев, шт.")
    axes[ax_i].set_ylabel("Предсказанное число листьев, шт.")
    axes[ax_i].set_title(stitle)
    axes[ax_i].grid(True, linestyle="--", alpha=0.4)
    axes[ax_i].legend(loc="upper left")
plt.tight_layout()
plt.savefig("figures/fig5_count_scatter.png", dpi=220)
plt.close(fig)

print("Experiment completed and figures generated.")
