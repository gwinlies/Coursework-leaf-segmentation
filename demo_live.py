import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.leaf_pipeline import LeafSegmentationBenchmark, generate_rosette_plant
from src.metrics import compute_foreground_metrics, compute_symmetric_best_dice


def run_demo(seed: int = 105, method_code: str = "pixel_rf_ws", out_path: str = "demo_result.png") -> None:
    # 1. Быстрая обучающая выборка и новая тестовая розетка по заданному seed
    train_samples = [
        generate_rosette_plant(sample_id=i, seed=1000 + i, img_size=256)
        for i in range(15)
    ]
    sample = generate_rosette_plant(sample_id=99, seed=seed, img_size=256)

    bench = LeafSegmentationBenchmark()
    bench.fit(train_samples, pixels_per_image=800)

    # 2. Сегментация и подсчёт листьев
    pred_fg, pred_inst, pred_count, elapsed_ms = bench.predict_method(sample.image_rgb, method_code)
    fg_metrics = compute_foreground_metrics(pred_fg, sample.fg_mask)
    sbd = compute_symmetric_best_dice(pred_inst, sample.instance_mask)

    print(f"Seed: {seed} | Метод: {method_code}")
    print(f"Истинное число листьев: {sample.true_count} | Предсказано: {pred_count}")
    print(f"FG IoU: {fg_metrics['fg_iou']:.3f} | SBD: {sbd:.3f} | Время: {elapsed_ms:.1f} мс")

    # 3. Визуализация с подсветкой каждого листа отдельным цветом
    cmap_inst = ListedColormap(
        [(0.08, 0.09, 0.11)] + list(plt.cm.tab20.colors) + list(plt.cm.Set3.colors)
    )
    max_label = max(20, int(sample.instance_mask.max()), int(pred_inst.max()))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))

    axes[0].imshow(sample.image_rgb)
    axes[0].set_title(f"RGB (seed={seed}, листьев: {sample.true_count})")
    axes[0].axis("off")

    axes[1].imshow(sample.instance_mask, cmap=cmap_inst, vmin=0, vmax=max_label, interpolation="nearest")
    axes[1].set_title(f"Эталон ({sample.true_count} л.)")
    axes[1].axis("off")

    axes[2].imshow(pred_inst, cmap=cmap_inst, vmin=0, vmax=max_label, interpolation="nearest")
    axes[2].set_title(f"Сегментация: {pred_count} л. | SBD={sbd:.3f}")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.show()


if __name__ == "__main__":
    run_demo(seed=15, method_code="pixel_rf_ws")

#python -c "from src.leaf_pipeline import generate_rosette_plant, LeafSegmentationBenchmark; from src.metrics import compute_symmetric_best_dice; train = [generate_rosette_plant(i, 1000+i, 256) for i in range(15)]; b = LeafSegmentationBenchmark(); b.fit(train, pixels_per_image=800); seeds = list(range(1, 101)) + [303]; data = []; [data.append((s, samp.true_count, p_cnt, p_cnt - samp.true_count, compute_symmetric_best_dice(p_inst, samp.instance_mask), samp.occlusion_level)) for s in seeds for samp in [generate_rosette_plant(99, s, 256)] for _, p_inst, p_cnt, _ in [b.predict_method(samp.image_rgb, 'pixel_rf_ws')]]; eq = sorted([r for r in data if r[3] == 0], key=lambda x: -x[4])[:3]; under = sorted([r for r in data if r[3] < 0], key=lambda x: x[3])[:3]; over = sorted([r for r in data if r[3] > 0], key=lambda x: -x[3])[:3]; print('=== ТОЧНО (pred == true) ==='); [print(f'seed={s:3d} | true={t:2d}, pred={p:2d} | SBD={sbd:.3f} | occ={occ:.3f}') for s,t,p,_,sbd,occ in eq]; print('\n=== НЕДОСЕГМЕНТАЦИЯ (pred < true) ==='); [print(f'seed={s:3d} | true={t:2d}, pred={p:2d} ({d:+d}) | SBD={sbd:.3f} | occ={occ:.3f}') for s,t,p,d,sbd,occ in under]; print('\n=== ПЕРЕСЕГМЕНТАЦИЯ (pred > true) ==='); [print(f'seed={s:3d} | true={t:2d}, pred={p:2d} ({d:+d}) | SBD={sbd:.3f} | occ={occ:.3f}') for s,t,p,d,sbd,occ in over]"