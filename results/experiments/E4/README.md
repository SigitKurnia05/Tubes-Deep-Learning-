# Hasil Eksperimen E4 — Augmentasi Online

- **PIC:** (isi nama / NIM)
- **Notebook:** `notebooks/experiments/E4/E4_augmentasi_online_mobilevit_colab.ipynb`
- **Perubahan terhadap baseline:** (isi daftar transformasi augmentasi online khusus `train_dl` & parameternya; baseline: hanya 4 augmentasi offline)
- **Yang dikunci sama dengan baseline:** `SEED = 42`, split 70/15/15 (val & test tidak diaugmentasi), `mobilevitv2_100.cvnets_in1k`, normalisasi `[0,1]`, Adam `1e-3 -> 1e-4`, batch 16, `CrossEntropyLoss()`.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_E4_full_seed42.json` | Ringkasan hasil dan riwayat latih per epoch |
| `history_E4_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss & acc, detik) |
| `classification_report_E4_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `../../figures/E4_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit (`.gitignore`).

## Ringkasan Hasil

| Metrik | Baseline (seed 42) | E4 (best-val) | Selisih | Target Paper |
|---|---:|---:|---:|---:|
| Akurasi test | 95,98% | (isi) | (isi) | 96,45% |
| Akurasi test (epoch terakhir) | 95,50% | (isi) | (isi) | — |
| Macro-F1 | 95,38% | (isi) | (isi) | 96,15% |
| Weighted-F1 | 95,98% | (isi) | (isi) | 96,46% |
| Best epoch | 25 | (isi) | — | — |
