"""
Модуль сегментации изображений и автоматизированного подсчёта листьев растений.
Содержит генератор воспроизводимого синтетического набора розеточных растений
(имитация протокола CVPPP LSC) с попиксельной маской, картой экземпляров
листьев и реализацию 5 методов сегментации и подсчёта.
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, slic
from skimage.filters import threshold_otsu
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


@dataclass
class PlantSample:
    sample_id: int
    image_rgb: np.ndarray          # (H, W, 3) uint8
    fg_mask: np.ndarray            # (H, W) bool — эталонная маска растения
    instance_mask: np.ndarray      # (H, W) int32 — 0 фон, 1..K идентификаторы листьев
    true_count: int                # эталонное число листьев
    occlusion_level: float         # доля перекрытия листьев
    illumination_shift: float      # сдвиг яркости/контраста
    noise_sigma: float             # уровень гауссовского шума


def generate_rosette_plant(
    sample_id: int,
    seed: int,
    img_size: int = 256,
    min_leaves: int = 5,
    max_leaves: int = 16,
) -> PlantSample:
    """
    Генерирует синтетическое изображение розеточного растения сверху (top-view)
    на неоднородном почвенном фоне с перекрывающимися листьями, жилкованием,
    тенями и вариациями освещения.
    """
    rng = np.random.default_rng(seed)
    H = W = img_size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1. Генерация текстурированного почвенного/торфяного фона + перлит
    base_soil = rng.normal(loc=58.0, scale=11.0, size=(H, W, 3))
    soil_blur = cv2.GaussianBlur(base_soil.astype(np.float32), (0, 0), sigmaX=2.4)
    soil = np.zeros((H, W, 3), dtype=np.float32)
    soil[..., 0] = soil_blur[..., 0] * 1.18 + 14.0  # R
    soil[..., 1] = soil_blur[..., 1] * 0.96 + 8.0   # G
    soil[..., 2] = soil_blur[..., 2] * 0.78 + 4.0   # B

    # Вкрапления светлого перлита и тёмных комочков субстрата
    n_specks = int(rng.integers(35, 85))
    for _ in range(n_specks):
        sx = int(rng.integers(4, W - 4))
        sy = int(rng.integers(4, H - 4))
        sr = int(rng.integers(1, 4))
        val = float(rng.uniform(135, 195)) if rng.random() < 0.65 else float(rng.uniform(22, 42))
        cv2.circle(soil, (sx, sy), sr, (val, val * 0.97, val * 0.92), -1)

    # 2. Параметры розетки и отдельных листьев
    cx = W / 2.0 + float(rng.uniform(-14.0, 14.0))
    cy = H / 2.0 + float(rng.uniform(-14.0, 14.0))
    n_leaves = int(rng.integers(min_leaves, max_leaves + 1))

    # Распределение углов по золотому сечению (филлотаксис) + случайный джиттер
    golden_angle = 2.39996323
    base_angle = float(rng.uniform(0, 2 * np.pi))
    angles = [base_angle + i * golden_angle + float(rng.uniform(-0.24, 0.24)) for i in range(n_leaves)]

    # От внешнего яруса (старые крупные листья) к внутреннему (молодые мелкие листья)
    instance_mask = np.zeros((H, W), dtype=np.int32)
    leaf_layer = np.zeros((H, W, 3), dtype=np.float32)
    shadow_acc = np.zeros((H, W), dtype=np.float32)

    raw_area_sum = 0
    for idx in range(n_leaves):
        leaf_id = idx + 1
        tier = 1.0 - 0.58 * (idx / max(1, n_leaves - 1))  # от 1.0 до 0.42
        theta = angles[idx]

        # Длина черешка и размеры листовой пластинки
        petiole_len = float(rng.uniform(10.0, 22.0)) * tier
        blade_len = float(rng.uniform(34.0, 56.0)) * tier
        blade_wid = blade_len * float(rng.uniform(0.46, 0.68))

        # Центр эллиптическо-яйцевидной пластинки
        lx = cx + np.cos(theta) * (petiole_len + blade_len * 0.48)
        ly = cy + np.sin(theta) * (petiole_len + blade_len * 0.48)

        # Поворот координат в систему листа
        dx = xx - lx
        dy = yy - ly
        cos_t, sin_t = np.cos(-theta), np.sin(-theta)
        u = dx * cos_t - dy * sin_t   # вдоль оси листа
        v = dx * sin_t + dy * cos_t   # перпендикулярно оси

        # Яйцевидная деформация (основание шире, верхушка заострена)
        taper = 1.0 - 0.22 * np.clip(u / max(blade_len * 0.5, 1.0), -1.0, 1.0)
        norm_r2 = (u / np.maximum(blade_len * 0.52, 1.0)) ** 2 + (v / np.maximum(blade_wid * 0.52 * taper, 1.0)) ** 2
        blade_mask = norm_r2 <= 1.0

        # Черешок от центра розетки до основания пластинки
        pet_mask = np.zeros((H, W), dtype=np.uint8)
        p1 = (int(round(cx)), int(round(cy)))
        p2 = (int(round(cx + np.cos(theta) * (petiole_len + blade_len * 0.15))),
              int(round(cy + np.sin(theta) * (petiole_len + blade_len * 0.15))))
        cv2.line(pet_mask, p1, p2, 1, thickness=max(2, int(round(3.5 * tier))))

        single_leaf = blade_mask | (pet_mask > 0)
        raw_area_sum += int(single_leaf.sum())

        # Мягкая тень под листом
        shifted = ndi.shift(single_leaf.astype(np.float32), shift=(3.0, 3.0), order=0)
        shadow_acc = np.maximum(shadow_acc, cv2.GaussianBlur(shifted, (0, 0), 2.2) * 0.32)

        # Окраска листа: хлорофилл (G доминирует над R и B) + центральная жилка + градиент
        green_base = float(rng.uniform(108.0, 148.0)) * (0.88 + 0.20 * (1.0 - tier))
        red_base = green_base * float(rng.uniform(0.46, 0.62))
        blue_base = green_base * float(rng.uniform(0.28, 0.42))

        radial_shade = 1.0 - 0.16 * np.clip(norm_r2, 0.0, 1.2)
        vein = np.exp(- (v ** 2) / max(1.6 * tier, 0.6)) * 16.0
        micro_tex = cv2.GaussianBlur(rng.normal(0.0, 4.5, (H, W)).astype(np.float32), (0, 0), 1.1)

        r_ch = red_base * radial_shade + vein * 0.8 + micro_tex
        g_ch = green_base * radial_shade + vein + micro_tex
        b_ch = blue_base * radial_shade + vein * 0.5 + micro_tex

        instance_mask[single_leaf] = leaf_id
        leaf_layer[single_leaf, 0] = r_ch[single_leaf]
        leaf_layer[single_leaf, 1] = g_ch[single_leaf]
        leaf_layer[single_leaf, 2] = b_ch[single_leaf]

    fg_mask = instance_mask > 0
    visible_area = int(fg_mask.sum())
    occlusion_level = float(max(0.0, 1.0 - visible_area / max(raw_area_sum, 1)))

    # Композиция фона, теней и листьев
    comp = soil * (1.0 - shadow_acc[..., None])
    comp[fg_mask] = leaf_layer[fg_mask]

    # Имитация неравномерности освещения и шума сенсора камеры
    illum_shift = float(rng.uniform(0.86, 1.14))
    grad_x = np.linspace(0.93, 1.07, W, dtype=np.float32)[None, :]
    if rng.random() < 0.5:
        grad_x = grad_x[:, ::-1]
    noise_sigma = float(rng.uniform(2.5, 6.5))
    comp = comp * illum_shift * grad_x[..., None] + rng.normal(0.0, noise_sigma, (H, W, 3))
    image_rgb = np.clip(comp, 0, 255).astype(np.uint8)

    # Перенумерация видимых экземпляров (на случай полного перекрытия)
    unique_ids = [uid for uid in np.unique(instance_mask) if uid > 0]
    clean_inst = np.zeros_like(instance_mask)
    for new_id, old_id in enumerate(unique_ids, start=1):
        clean_inst[instance_mask == old_id] = new_id

    return PlantSample(
        sample_id=sample_id,
        image_rgb=image_rgb,
        fg_mask=clean_inst > 0,
        instance_mask=clean_inst,
        true_count=len(unique_ids),
        occlusion_level=occlusion_level,
        illumination_shift=illum_shift,
        noise_sigma=noise_sigma,
    )


# ----------------- Вспомогательные функции цветового анализа -----------------

def compute_exg(image_rgb: np.ndarray) -> np.ndarray:
    """Индекс избыточной зелёности Excess Green: ExG = 2*g - r - b."""
    img = image_rgb.astype(np.float32)
    s = img.sum(axis=-1) + 1e-6
    r = img[..., 0] / s
    g = img[..., 1] / s
    b = img[..., 2] / s
    return 2.0 * g - r - b


def postprocess_binary_mask(mask: np.ndarray, min_area: int = 80) -> np.ndarray:
    """Морфологическое закрытие и фильтрация мелких шумовых компонент."""
    m = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    clean = np.zeros_like(m, dtype=bool)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == lbl] = True
    return clean


def extract_pixel_features(image_rgb: np.ndarray) -> np.ndarray:
    """
    Извлекает 11 попиксельных спектрально-пространственных признаков:
    R, G, B (нормированные), ExG, ExGR, CIVE, H, S, V (HSV), L*, a* (CIELAB).
    """
    img = image_rgb.astype(np.float32) / 255.0
    s = img.sum(axis=-1) + 1e-6
    rn, gn, bn = img[..., 0] / s, img[..., 1] / s, img[..., 2] / s
    exg = 2.0 * gn - rn - bn
    exr = 1.4 * rn - gn
    exgr = exg - exr
    cive = 0.441 * rn - 0.811 * gn + 0.385 * bn + 0.1878

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0

    feats = np.stack([
        rn, gn, bn, exg, exgr, cive,
        hsv[..., 0], hsv[..., 1], hsv[..., 2],
        lab[..., 0], lab[..., 1]
    ], axis=-1)
    return feats.reshape(-1, 11)


# ----------------- Разделение экземпляров листьев -----------------

def separate_leaves_watershed(
    fg_mask: np.ndarray,
    min_distance: int = 5,
    min_leaf_area: int = 25,
) -> np.ndarray:
    """
    Разделение соприкасающихся и частично перекрывающихся листьев
    на основе евклидова преобразования расстояний (EDT) и маркерного
    алгоритма водораздела (Marker-Controlled Watershed).
    """
    if not np.any(fg_mask):
        return np.zeros(fg_mask.shape, dtype=np.int32)

    dist = ndi.distance_transform_edt(fg_mask)
    dist_smooth = ndi.gaussian_filter(dist, sigma=0.7)
    coords = peak_local_max(
        dist_smooth,
        min_distance=min_distance,
        threshold_abs=1.2,
        labels=fg_mask.astype(np.uint8),
    )
    markers = np.zeros(fg_mask.shape, dtype=np.int32)
    if len(coords) == 0:
        markers[fg_mask] = 1
        return markers

    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx
    markers = ndi.maximum_filter(markers, size=3)
    markers[~fg_mask] = 0

    labels = watershed(-dist_smooth, markers, mask=fg_mask)

    # Удаление слишком мелких ложных сегментов
    clean = np.zeros_like(labels, dtype=np.int32)
    next_id = 1
    for lbl in np.unique(labels):
        if lbl <= 0:
            continue
        area = int((labels == lbl).sum())
        if area >= min_leaf_area:
            clean[labels == lbl] = next_id
            next_id += 1
    return clean


# ----------------- 5 сравниваемых методов сегментации -----------------

class LeafSegmentationBenchmark:
    def __init__(self):
        self.rf_model = RandomForestClassifier(
            n_estimators=60,
            max_depth=10,
            min_samples_leaf=8,
            random_state=42,
            n_jobs=1,
        )
        self.lr_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=42),
        )
        self._is_fitted = False

    def fit(self, train_samples: list[PlantSample], pixels_per_image: int = 1200) -> None:
        rng = np.random.default_rng(42)
        X_list, y_list = [], []
        for s in train_samples:
            feats = extract_pixel_features(s.image_rgb)
            labels = s.fg_mask.reshape(-1).astype(np.int32)
            idx = rng.choice(len(labels), size=min(pixels_per_image, len(labels)), replace=False)
            X_list.append(feats[idx])
            y_list.append(labels[idx])
        X_train = np.vstack(X_list)
        y_train = np.concatenate(y_list)
        self.rf_model.fit(X_train, y_train)
        self.lr_model.fit(X_train, y_train)
        self._is_fitted = True

    def predict_method(self, image_rgb: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray, int, float]:
        """
        Возвращает (fg_mask, instance_mask, leaf_count, elapsed_ms).
        Доступные методы:
          1. 'exg_otsu_cc'       — пороговая сегментация ExG + Оцу + связные компоненты (базовый бейзлайн)
          2. 'exg_otsu_ws'       — ExG + Оцу + маркерный водораздел EDT
          3. 'hsv_kmeans_ws'     — кластеризация K-Means в пространстве HSV+ExG + водораздел EDT
          4. 'slic_logreg_ws'    — суперпиксельная сегментация SLIC + логистическая регрессия + водораздел EDT
          5. 'pixel_rf_ws'       — попиксельный случайный лес (11 спектральных признаков) + водораздел EDT
        """
        t0 = time.perf_counter()
        H, W, _ = image_rgb.shape

        if method == 'exg_otsu_cc':
            exg = compute_exg(image_rgb)
            exg_u8 = np.clip((exg + 1.0) * 127.5, 0, 255).astype(np.uint8)
            thr = threshold_otsu(exg_u8)
            fg = postprocess_binary_mask(exg_u8 > thr)
            num_labels, inst = cv2.connectedComponents(fg.astype(np.uint8))
            inst = inst.astype(np.int32)
            count = max(0, num_labels - 1)

        elif method == 'exg_otsu_ws':
            exg = compute_exg(image_rgb)
            exg_u8 = np.clip((exg + 1.0) * 127.5, 0, 255).astype(np.uint8)
            thr = threshold_otsu(exg_u8)
            fg = postprocess_binary_mask(exg_u8 > thr)
            inst = separate_leaves_watershed(fg)
            count = int(inst.max())

        elif method == 'hsv_kmeans_ws':
            hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
            exg = compute_exg(image_rgb)
            feat = np.stack([hsv[..., 0], hsv[..., 1], exg], axis=-1).reshape(-1, 3)
            km = KMeans(n_clusters=3, n_init=5, random_state=42)
            cl = km.fit_predict(feat)
            # Кластер растения имеет максимальное среднее значение ExG
            best_c = int(np.argmax([exg.reshape(-1)[cl == c].mean() for c in range(3)]))
            fg = postprocess_binary_mask((cl == best_c).reshape(H, W))
            inst = separate_leaves_watershed(fg)
            count = int(inst.max())

        elif method == 'slic_logreg_ws':
            if not self._is_fitted:
                raise RuntimeError("Модель не обучена. Вызовите fit().")
            segments = slic(image_rgb, n_segments=260, compactness=12.0, start_label=0)
            feats = extract_pixel_features(image_rgb)
            n_seg = int(segments.max()) + 1
            seg_feats = np.zeros((n_seg, feats.shape[1]), dtype=np.float32)
            for sid in range(n_seg):
                m = (segments.reshape(-1) == sid)
                if np.any(m):
                    seg_feats[sid] = feats[m].mean(axis=0)
            seg_pred = self.lr_model.predict(seg_feats)
            fg_raw = seg_pred[segments] > 0
            fg = postprocess_binary_mask(fg_raw)
            inst = separate_leaves_watershed(fg)
            count = int(inst.max())

        elif method == 'pixel_rf_ws':
            if not self._is_fitted:
                raise RuntimeError("Модель не обучена. Вызовите fit().")
            feats = extract_pixel_features(image_rgb)
            pred = self.rf_model.predict(feats).reshape(H, W)
            fg = postprocess_binary_mask(pred > 0)
            inst = separate_leaves_watershed(fg)
            count = int(inst.max())

        else:
            raise ValueError(f"Неизвестный метод: {method}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return fg, inst, count, elapsed_ms
