"""
Модуль вычисления метрик качества семантической и экземплярной сегментации,
а также точности автоматизированного подсчёта листьев растений.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_foreground_metrics(pred_fg: np.ndarray, true_fg: np.ndarray) -> dict[str, float]:
    """Попиксельные метрики семантической сегментации растения (IoU, Dice, Precision, Recall)."""
    p = pred_fg > 0
    t = true_fg > 0
    tp = int(np.logical_and(p, t).sum())
    fp = int(np.logical_and(p, ~t).sum())
    fn = int(np.logical_and(~p, t).sum())

    iou = tp / max(tp + fp + fn, 1)
    dice = (2 * tp) / max(2 * tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "fg_iou": float(iou),
        "fg_dice": float(dice),
        "fg_precision": float(prec),
        "fg_recall": float(rec),
    }


def compute_symmetric_best_dice(pred_inst: np.ndarray, true_inst: np.ndarray) -> float:
    """
    Вычисляет Symmetric Best Dice (SBD) — стандартную метрику экземплярной
    сегментации листьев в бенчмарке CVPPP Leaf Segmentation Challenge (Scharr et al., 2016):
      SBD(A, B) = min(BD(A, B), BD(B, A)),
    где BD(A, B) = (1 / |A|) * sum_{i in A} max_{j in B} Dice(A_i, B_j).
    """
    def _best_dice(src_mask: np.ndarray, dst_mask: np.ndarray) -> float:
        src_ids = [uid for uid in np.unique(src_mask) if uid > 0]
        dst_ids = [uid for uid in np.unique(dst_mask) if uid > 0]
        if len(src_ids) == 0:
            return 1.0 if len(dst_ids) == 0 else 0.0
        if len(dst_ids) == 0:
            return 0.0

        src_bin = [(src_mask == sid) for sid in src_ids]
        dst_bin = [(dst_mask == did) for did in dst_ids]
        dst_areas = [int(m.sum()) for m in dst_bin]

        best_scores = []
        for sm in src_bin:
            s_area = int(sm.sum())
            max_d = 0.0
            for dm, d_area in zip(dst_bin, dst_areas):
                inter = int(np.logical_and(sm, dm).sum())
                if inter > 0:
                    d = (2.0 * inter) / (s_area + d_area)
                    if d > max_d:
                        max_d = d
            best_scores.append(max_d)
        return float(np.mean(best_scores))

    bd_pt = _best_dice(pred_inst, true_inst)
    bd_tp = _best_dice(true_inst, pred_inst)
    return float(min(bd_pt, bd_tp))


def compute_instance_ap50(pred_inst: np.ndarray, true_inst: np.ndarray, iou_thr: float = 0.5) -> float:
    """
    Вычисляет F1 / AP@0.5 на уровне отдельных экземпляров листьев с оптимальным
    взаимно-однозначным сопоставлением Венгерским алгоритмом (linear_sum_assignment).
    """
    pred_ids = [uid for uid in np.unique(pred_inst) if uid > 0]
    true_ids = [uid for uid in np.unique(true_inst) if uid > 0]
    n_p, n_t = len(pred_ids), len(true_ids)
    if n_p == 0 and n_t == 0:
        return 1.0
    if n_p == 0 or n_t == 0:
        return 0.0

    iou_mat = np.zeros((n_p, n_t), dtype=np.float32)
    p_masks = [(pred_inst == pid) for pid in pred_ids]
    t_masks = [(true_inst == tid) for tid in true_ids]
    for i, pm in enumerate(p_masks):
        for j, tm in enumerate(t_masks):
            inter = int(np.logical_and(pm, tm).sum())
            if inter > 0:
                union = int(np.logical_or(pm, tm).sum())
                iou_mat[i, j] = inter / max(union, 1)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    tp = int(sum(iou_mat[r, c] >= iou_thr for r, c in zip(row_ind, col_ind)))
    fp = n_p - tp
    fn = n_t - tp
    return float((2.0 * tp) / max(2 * tp + fp + fn, 1))


def compute_count_metrics(pred_counts: np.ndarray, true_counts: np.ndarray) -> dict[str, float]:
    """
    Метрики подсчёта листьев CVPPP LCC:
      - DiC: Difference in Count (средняя ошибка со знаком)
      - |DiC| (MAE): средняя абсолютная ошибка подсчёта
      - RMSE: среднеквадратичная ошибка подсчёта
      - ExactMatch (%): доля изображений с точным совпадением числа листьев
      - Within1 (%): доля изображений с отклонением не более ±1 листа
      - R2: коэффициент детерминации
    """
    diff = pred_counts.astype(np.float64) - true_counts.astype(np.float64)
    abs_diff = np.abs(diff)
    dic = float(np.mean(diff))
    dic_std = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    mae = float(np.mean(abs_diff))
    mae_std = float(np.std(abs_diff, ddof=1)) if len(abs_diff) > 1 else 0.0
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    exact = float(np.mean(abs_diff == 0) * 100.0)
    within1 = float(np.mean(abs_diff <= 1) * 100.0)
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((true_counts - np.mean(true_counts)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-9))
    return {
        "DiC": dic,
        "DiC_std": dic_std,
        "MAE_absDiC": mae,
        "MAE_std": mae_std,
        "RMSE": rmse,
        "ExactMatch_pct": exact,
        "Within1_pct": within1,
        "R2": r2,
    }
