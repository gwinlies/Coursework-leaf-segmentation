"""
Модульные тесты конвейера сегментации и подсчёта листьев растений.
"""

import unittest
import numpy as np
from src.leaf_pipeline import (
    generate_rosette_plant,
    compute_exg,
    postprocess_binary_mask,
    extract_pixel_features,
    separate_leaves_watershed,
    LeafSegmentationBenchmark,
)
from src.metrics import (
    compute_foreground_metrics,
    compute_symmetric_best_dice,
    compute_instance_ap50,
    compute_count_metrics,
)


class TestLeafSegmentationPipeline(unittest.TestCase):
    def test_synthetic_plant_generation_consistency(self):
        sample = generate_rosette_plant(sample_id=1, seed=101, img_size=128, min_leaves=6, max_leaves=10)
        self.assertEqual(sample.image_rgb.shape, (128, 128, 3))
        self.assertEqual(sample.fg_mask.shape, (128, 128))
        self.assertEqual(sample.instance_mask.shape, (128, 128))
        unique_ids = [uid for uid in np.unique(sample.instance_mask) if uid > 0]
        self.assertEqual(len(unique_ids), sample.true_count)
        self.assertTrue(np.array_equal(sample.fg_mask, sample.instance_mask > 0))
        self.assertGreaterEqual(sample.true_count, 5)
        self.assertLessEqual(sample.true_count, 10)

    def test_exg_index_values(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[:, :, 1] = 200  # чисто зелёный
        exg = compute_exg(img)
        self.assertTrue(np.all(exg > 1.9))

    def test_watershed_separates_two_touching_disks(self):
        mask = np.zeros((100, 100), dtype=bool)
        yy, xx = np.mgrid[0:100, 0:100]
        d1 = (xx - 35) ** 2 + (yy - 50) ** 2 <= 18 ** 2
        d2 = (xx - 63) ** 2 + (yy - 50) ** 2 <= 18 ** 2
        mask = d1 | d2
        inst = separate_leaves_watershed(mask, min_distance=8, min_leaf_area=30)
        self.assertEqual(int(inst.max()), 2)

    def test_metrics_perfect_prediction(self):
        sample = generate_rosette_plant(sample_id=2, seed=202, img_size=128)
        fg_m = compute_foreground_metrics(sample.fg_mask, sample.fg_mask)
        self.assertAlmostEqual(fg_m["fg_iou"], 1.0)
        self.assertAlmostEqual(fg_m["fg_dice"], 1.0)
        sbd = compute_symmetric_best_dice(sample.instance_mask, sample.instance_mask)
        self.assertAlmostEqual(sbd, 1.0)
        ap50 = compute_instance_ap50(sample.instance_mask, sample.instance_mask)
        self.assertAlmostEqual(ap50, 1.0)

    def test_count_metrics_known_values(self):
        pred = np.array([10, 8, 12, 7])
        true = np.array([10, 9, 10, 7])
        cm = compute_count_metrics(pred, true)
        self.assertAlmostEqual(cm["DiC"], 0.25)
        self.assertAlmostEqual(cm["MAE_absDiC"], 0.75)
        self.assertAlmostEqual(cm["ExactMatch_pct"], 50.0)
        self.assertAlmostEqual(cm["Within1_pct"], 75.0)

    def test_feature_extraction_shape_and_finiteness(self):
        sample = generate_rosette_plant(sample_id=3, seed=303, img_size=64)
        feats = extract_pixel_features(sample.image_rgb)
        self.assertEqual(feats.shape, (64 * 64, 11))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_benchmark_end_to_end_all_methods(self):
        train_s = [generate_rosette_plant(i, seed=10 + i, img_size=96) for i in range(4)]
        test_s = generate_rosette_plant(99, seed=999, img_size=96)
        bench = LeafSegmentationBenchmark()
        bench.fit(train_s, pixels_per_image=300)
        for m in ['exg_otsu_cc', 'exg_otsu_ws', 'hsv_kmeans_ws', 'slic_logreg_ws', 'pixel_rf_ws']:
            fg, inst, cnt, ms = bench.predict_method(test_s.image_rgb, m)
            self.assertEqual(fg.shape, (96, 96))
            self.assertEqual(inst.shape, (96, 96))
            self.assertGreaterEqual(cnt, 0)
            self.assertGreater(ms, 0.0)


if __name__ == '__main__':
    unittest.main()
