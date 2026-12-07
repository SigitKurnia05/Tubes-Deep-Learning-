# Hasil Eksperimen E2 — Hyperparameter

- **PIC:** (isi nama / NIM)
- **Notebook:** `notebooks/experiments/E2/E2_hyperparameter_mobilevit_colab.ipynb`
- **Perubahan terhadap baseline (`E2_adamw_cosine`):**
  - Optimizer: `Adam` (`wd=0`) → **`AdamW`** (`weight_decay=1e-2` khusus bobot ≥2D; bias & norm = `0`)
  - Peak LR: `1e-3` → **`3e-4`**
  - LR Schedule: Step 2 fase (`1e-3` ep 1–50 → `1e-4` ep 51–55) → **Linear Warmup 3 epoch (`3e-5 → 3e-4`) + `CosineAnnealingLR` (`3e-4 → 1e-6`)** per step
  - Early Stopping: Tidak ada → **`monitor=val_acc`, `patience=15`, aktif setelah `min_epoch=25`** (maks. 55 epoch)
- **Yang dikunci sama dengan baseline:** `SEED = 42`, split 70/15/15 (38.920 / 1.668 / 1.668), `mobilevitv2_100.cvnets_in1k`, `batch=16`, `CrossEntropyLoss()`, 4 augmentasi offline.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_E2_adamw_cosine_full_seed42.json` | Ringkasan hasil, hyperparameter, dan riwayat latih per epoch |
| `history_E2_adamw_cosine_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss & acc, detik) |
| `classification_report_E2_adamw_cosine_full_seed42.txt` | Laporan per kelas & perbandingan vs baseline/paper |
| `../../figures/E2_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix E2 |
| `../../figures/E2_vs_baseline_kurva.png` | Overlay loss, val_acc, dan rasio overfitting E2 vs baseline |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive (`sugarcane_mobilevit/ckpt_E2_adamw_cosine_full_seed42/`) dan tidak di-commit (`.gitignore`).

## Ringkasan Hasil

| Metrik | Baseline (seed 42) | E2 (best-val) | Selisih | Target Paper |
|---|---:|---:|---:|---:|
| Akurasi test | 95,98% | (isi) | (isi) | 96,45% |
| Akurasi test (epoch terakhir) | 95,50% | (isi) | (isi) | — |
| Macro-F1 | 95,38% | (isi) | (isi) | 96,15% |
| Weighted-F1 | 95,98% | (isi) | (isi) | 96,46% |
| Best epoch / Total epoch | 25 / 55 | (isi) | — | — |
