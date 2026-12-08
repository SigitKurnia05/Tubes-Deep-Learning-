# Hasil Eksperimen E4 — Augmentasi Online

- **PIC:** Muhammad Fajri Firdaus (123140050)
- **Notebook:** `notebooks/experiments/E4/E4_augmentasi_online_mobilevit_colab.ipynb`
- **Perubahan terhadap baseline:** augmentasi online khusus `train_dl`, ditambahkan di atas 4 augmentasi offline baseline (yang tetap dipakai):

| `VARIANT` | Transformasi online | Peran |
|---|---|---|
| `E4_geo_color` | `RandomResizedCrop(256, scale=(0.7, 1.0))`, `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.5)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)` | Utama |
| `E4_geo` | crop + flip saja | Ablasi (opsional) |
| `E4_color` | ColorJitter saja | Ablasi (opsional) |
| `all` | ketiga varian di atas, berurutan dalam satu kali Run all | Perbandingan antarvarian (mode `quick`) |

- **Implementasi:** augmentasi dijalankan di GPU per gambar dalam batch (`GpuOnlineAug`, rumus warna identik dengan `torchvision`, crop memakai `roi_align`). Versi awal di CPU worker butuh 524 dtk/epoch (baseline 233) karena Colab hanya punya 2 vCPU. Hasil versi CPU itu (`impl = cpu_v0`, run quick `E4_geo_color`: best val 95,92%) tercatat di `E4_augmentasi_online_mobilevit_colab_quick.ipynb`.

- **Alasan:** baseline overfit sejak awal (`val_loss` terendah di epoch 4, rasio val/train loss 7,09x di epoch 55) karena augmentasi offline hanya memberi 5 versi tetap per gambar. Data berasal dari 3 sumber dengan kamera dan cahaya berbeda (LODO paper 41-75%). Hue dibatasi ±0,02 karena warna adalah gejala penyakit. Penjelasan lengkap ada di sel pertama notebook.
- **Yang dikunci sama dengan baseline:** `SEED = 42`, split 70/15/15 (val & test tidak diaugmentasi), `mobilevitv2_100.cvnets_in1k`, normalisasi `[0,1]`, Adam `1e-3 -> 1e-4`, batch 16, `CrossEntropyLoss()`.

## Berkas di Folder Ini

`{VARIANT}` = `E4_geo_color` / `E4_geo` / `E4_color`, `{MODE}` = `full` / `quick`.

| Berkas | Isi |
|---|---|
| `hasil_{VARIANT}_{MODE}_seed42.json` | Ringkasan hasil dan riwayat latih per epoch |
| `history_{VARIANT}_{MODE}_seed42.csv` | Riwayat latih (epoch, lr, train/val loss & acc, detik) |
| `classification_report_{VARIANT}_{MODE}_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `../../figures/{VARIANT}_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix |
| `../../figures/{VARIANT}_vs_baseline_kurva.png` | Overlay loss, val acc, dan gap vs baseline |
| `../../figures/{VARIANT}_pratinjau_augmentasi.png` | Contoh hasil augmentasi online |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit (`.gitignore`).

## Ringkasan Hasil

| Metrik | Baseline (seed 42) | E4 (best-val) | Selisih | Target Paper |
|---|---:|---:|---:|---:|
| Akurasi test | 95,98% | (isi) | (isi) | 96,45% |
| Akurasi test (epoch terakhir) | 95,50% | (isi) | (isi) | — |
| Macro-F1 | 95,38% | (isi) | (isi) | 96,15% |
| Weighted-F1 | 95,98% | (isi) | (isi) | 96,46% |
| Best epoch | 25 | (isi) | — | — |
