# Results summary

All numbers are percentages (lower is better). "Capped CER" limits the errors of each paragraph to its
reference length so that a few runaway outputs do not dominate. Details in `report/report.pdf`.

## Held-out pages (36 paragraphs), before vs. after LoRA fine-tuning

| Image quality | Capped CER before | Capped CER after | WER before | WER after |
|---|---|---|---|---|
| Original | 42.0 | 30.4 | 156.8 | 59.5 |
| Easy     | 41.3 | 29.7 | 123.5 | 59.0 |
| Medium   | 54.4 | 40.6 | 190.0 | 71.3 |
| Hard     | 66.6 | 61.0 | 198.3 | 209.6 |

After fine-tuning, uncapped CER: 30.35 / 29.72 / 40.57 / 164.12 (original / easy / medium / hard).

## Validation (13 paragraphs) during training

| Epoch | Capped CER | WER |
|---|---|---|
| 0 (before) | 38.89 | 87.00 |
| 1 | 33.22 | 69.68 |
| 2 | 29.38 | 64.98 |
| **3 (selected)** | **27.66** | **60.29** |
| 4 | 28.98 | 61.01 |
| 5 | 30.07 | 60.65 |

## Unadapted model on all 161 benchmark paragraphs (original quality)

CER 45.79, capped CER 35.78, median per-paragraph CER 35.35, WER 91.98.

## Note on file and key names

The runs reported here were made with an earlier version of the scripts whose file names, options and
output keys were in Spanish. The logic is identical. The correspondence is:
`cer_topado` = `capped_cer`, `mediana` = `median_cer`, `facil` / `medio` / `dificil` = easy / medium / hard,
`metricas.json` = `metrics.json`. The final scripts in `src/` use the English names.
