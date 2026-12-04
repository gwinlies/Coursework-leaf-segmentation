# Разработка и сравнительный анализ методов сегментации изображений и автоматизированного подсчёта листьев растений

Курсовой проект по направлению **09.03.02 Информационные системы и технологии** (направленность: «Большие данные и машинное обучение», ФГБОУ ВО РГАУ — МСХА имени К. А. Тимирязева).

## Содержание репозитория

* `src/leaf_pipeline.py` — генерация синтетических розеточных растений (`generate_rosette_plant`), расчёт цветовых и пространственных признаков (`compute_exg`, `extract_pixel_features`), разделение листьев маркерным водоразделом (`separate_leaves_watershed`) и класс сравнения пяти методов (`LeafSegmentationBenchmark`).

* `src/metrics.py` — расчёт показателей качества сегментации и подсчёта листьев по протоколу CVPPP (`FG IoU`, `FG Dice`, `SBD`, `AP@0.5`, `DiC`, `|DiC|`, `RMSE`, `ExactMatch`, `Within-1`).

* `run_experiment.py` — запуск полного цикла экспериментов по сериям (`seed`), расчёт метрик, сохранение итоговых таблиц в `data/` и построение графиков в `figures/`.

* `demo_live.py` — быстрый демонстрационный запуск пайплайна.

* `tests/test_leaf_pipeline.py` — модульные тесты (`unittest`) для проверки генерации, признаков, водораздела, метрик и сквозного запуска бенчмарка.

* `data/` — таблицы результатов (`aggregated_summary.csv`, `per_seed_summary.csv`, `per_image_predictions.csv`).

* `figures/` — графики и иллюстрации (`fig1_architecture.png` — `fig5_count_scatter.png`).

* `latex/` — исходники документа в формате LaTeX (`main.tex`, `timcw.cls`, `timcw.sty`, `tim-logo.png`, `fonts/`, рисунки `fig1`–`fig5`).

* `docs/` — пояснительная записка в формате `.docx` (`Kursovaya_Fedotov_Leaf_Segmentation.docx`).

* `Kursovaya_Fedotov.pdf` — готовый скомпилированный текст курсовой работы.