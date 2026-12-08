# Tubes Deep Learning: Reimplementasi Paper Klasifikasi Penyakit Daun Tebu

Tugas Besar **Pembelajaran Mendalam (IF25-40401)**, Teknik Informatika, Fakultas Teknologi Industri, Institut Teknologi Sumatera.

## Kelompok

**Kelas:** RA  **Nama kelompok:** NeuroTom

| No | Nama | NIM |
|----|------|-----|
| 1 | Muhammad Fadhilah Akbar | 123140003 |
| 2 | Muhammad Romadhon Santoso | 123140031 |
| 3 | Sigit Kurnia Hartawan | 123140033 |
| 4 | Muhammad Fajri Firdaus | 123140050 |

## Paper yang direproduksi

**Benchmarking vision transformers and convolutional networks for sugarcane leaf disease classification on a consolidated multi-source dataset**
*Neural Computing and Applications* (2026) 38:782. DOI: [10.1007/s00521-026-12536-8](https://link.springer.com/article/10.1007/s00521-026-12536-8)

- Kode penulis (rujukan): https://github.com/mfrancohrz/MobileViT-Sugarcane
- Model target: **MobileViT-v2-100**, 11 kelas penyakit daun tebu
- Angka target: akurasi test **96,45%**
- Ambang "Tercapai" (>= 95% dari angka paper): **>= 91,63%**

## Dataset (Mendeley Data, publik)

| Peran | Nama berkas di notebook | Tautan |
|-------|-------------------------|--------|
| Dataset utama | Sugarcane Leaf Image Dataset | https://data.mendeley.com/datasets/9twjtv92vk/1 |
| Tambahan 1 | Sugarcane Disease Dataset | https://data.mendeley.com/datasets/7fbnxcbnhp/1 |
| Tambahan 2 | Sugarcane Leaf Disease Dataset | https://data.mendeley.com/datasets/9424skmnrk/1 |

Cara menyiapkan data: lihat [data/README.md](data/README.md). Data tidak disimpan di repositori.

## Struktur repositori

```
Tubes-Deep-Learning-/
├── README.md               # dokumen ini
├── PAPER_TO_CODE.md        # peta bagian paper -> kode (wajib)
├── LICENSE
├── .gitignore
├── paper/                  # catatan ringkas paper (PDF tidak di-commit)
├── data/                   # raw/ dan processed/ (diabaikan git), README unduhan
├── notebooks/
│   ├── 01_baseline_sugarcane_mobilevit_colab.ipynb   # baseline reproduksi paper
│   └── experiments/        # notebook eksperimen tambahan (1-3)
├── src/                    # kode modular (data, models, training, evaluation)
├── configs/                # konfigurasi eksperimen
├── results/                # baseline/, experiments/, figures/
├── report/                 # laporan IEEE 4-6 halaman + figures/
└── docs/                   # slides/ dan video/ (tautan YouTube)
```

## Baseline

`notebooks/01_baseline_sugarcane_mobilevit_colab.ipynb` adalah baseline reproduksi dan acuan implementasi paper: PyTorch, MobileViT-v2-100 berbobot ImageNet, input 256x256, Adam (lr 1e-3 selama 50 epoch, lalu 1e-4 selama 5 epoch), batch 16, split 70/15/15, augmentasi offline hanya pada data latih.

Menjalankan: buka di Google Colab dengan GPU T4, lalu jalankan semua sel dari atas ke bawah. `MODE = "quick"` untuk cek pipeline, `"full"` untuk reproduksi sesuai paper.

## Eksperimen tambahan (E1-E4)

Tujuan: mencoba meningkatkan kinerja baseline. Setiap anggota memegang satu eksperimen dan mengisi kolom `(isi)`.

Aturan bersama:
- Pakai split dan seed yang sama dengan baseline (seed 42) agar sebanding.
- Ubah **satu hal saja** per eksperimen.
- Selisih akurasi di bawah 0,5 poin (sekitar 8 gambar) belum boleh diklaim sebagai perbaikan.
- Hasil negatif boleh, asalkan dianalisis penyebabnya.

| ID | Kategori | Apa maksudnya | Yang dilakukan paper | Perubahan kami | Alasan / hipotesis | PIC | Hasil |
|----|----------|---------------|----------------------|----------------|--------------------|-----|-------|
| E1 | **Loss function** | Fungsi yang mengukur seberapa salah prediksi model. Model belajar dengan memperkecil nilainya. Mengubahnya mengubah **kesalahan mana yang dihukum lebih berat** (misalnya kesalahan pada kelas yang jarang). | `CrossEntropyLoss` biasa, semua kelas diperlakukan sama (hal. 9) | `CrossEntropyLoss(weight=w)` dengan `w_c = (N / (K·n_c)) ** p`, `N` jumlah gambar latih, `K` = 11, `n_c` jumlah gambar latih kelas c (hanya dari data latih). Run utama `p = 1,0` (rumus penuh), pembanding `p = 0,5` (lebih lunak), serta `FocalLoss` (`gamma = 2`, tanpa alpha) sebagai pembanding terakhir. Loss val/test tetap CE biasa tanpa bobot; komponen lain tetap baseline | Kelas terbesar ±12× kelas terkecil (Tabel 3 hal. 7); paper menyebut weighted loss sebagai pekerjaan lanjutan (hal. 19) dan augmentasi offline tidak mengubah rasio kelas. Hipotesis: recall kelas jarang dan macro-F1 naik. Risiko yang ditulis sejak awal: Smut/Pokkah Boeng bermasalah di precision, Viral Disease/Brown Rust berbobot <1. Focal loss dicoba karena kesalahan terbesar ternyata kebingungan antar kelas yang mirip, bukan kelas jarang | Muhammad Fadhilah Akbar (123140003) | p1,0: akurasi **96,34%** (+0,36), macro-F1 95,66% (+0,27), selisih <0,5 poin sehingga tidak diklaim perbaikan. F1 naik: Pokkah Boeng +1,70, Smut +0,92, Yellow Leaf +1,02; turun: Banded Chlorosis −2,39 (recall 100%, precision 73,96%). p0,5: akurasi 95,44% (−0,54), macro-F1 94,94% (−0,44), efek samping Banded Chlorosis tidak berkurang (F1 85,19). focal (`gamma 2`): akurasi 95,98% (0,00), macro-F1 95,18% (−0,20); recall Viral Disease 90,53% (+3,55, +6 gambar) tetapi precision turun, Banded Chlorosis F1 85,53 (−1,89). Tidak ada varian yang dapat diklaim sebagai perbaikan; Banded Chlorosis turun di ketiganya. Rincian pada bagian *E1 — Loss function (rincian)* di bawah. |
| E2 | **Hyperparameter** | Pengaturan pelatihan yang ditentukan manusia, bukan dipelajari model: jenis optimizer, learning rate, jadwal learning rate, batch size, weight decay. Mengubahnya mengubah **cara dan kecepatan model belajar**. | Adam, LR 1e-3 selama 50 epoch lalu 1e-4 selama 5 epoch, batch 16 (Tabel 4, hal. 10) | `AdamW` (`lr=3e-4`, `wd=1e-2` khusus bobot ≥2D; bias/norm=0) + Linear Warmup 3 epoch (`3e-5`→`3e-4`) + `CosineAnnealingLR` (`3e-4`→`1e-6`) + Early Stopping (`monitor=val_acc`, `patience=15`, `min_epoch=25`, maks. 55 ep) | Baseline mengalami overfitting dini (`val_loss` min 0,0974 di ep 4 lalu naik ke 0,1472; rasio `val/train` 7,09x), `val_acc` berosilasi (`std 0,40%`), dan drop LR ep 51 tidak menaikkan akurasi (test acc ep 55 turun ke 95,50%). Hipotesis: `AdamW` + warmup + cosine + early stopping menekan overfitting, menstabilkan validasi, dan meningkatkan test acc/macro-F1 | Sigit Kurnia Hartawan (123140033) | Akurasi **95,80%** (−0,18, −3 gambar), macro-F1 **95,18%** (−0,20): setara baseline, tidak diklaim perbaikan. Validasi lebih stabil (std 0,40% → 0,29%, val acc puncak 97,06% di ep 26), early stopping di ep 41 menghemat 24,6% waktu. Overfitting **tidak** berkurang: pada epoch yang sama rasio `val/train` loss E2 lebih besar (ep 41: 8,40x vs 4,04x). F1 naik: Pokkah Boeng +1,70, Yellow Leaf +0,58, Brown Rust +0,57; turun: Banded Chlorosis −2,42 (FP 14 → 21), Viral Disease −1,25. Rincian pada bagian *E2 — Hyperparameter (rincian)* di bawah. |
| E3 | **Sampling data** | Cara memilih gambar yang masuk ke tiap batch saat pelatihan. Mengubahnya mengubah **seberapa sering tiap kelas muncul**, tanpa membuat gambar baru. | Batch diacak biasa, tanpa sampler khusus (jumlah per kelas timpang, Tabel 3 hal. 7) | `WeightedRandomSampler` berbobot `1/n_c`, `replacement=True`, `num_samples=len(train_items)` = 38.920; komponen lain tetap baseline | Paparan kelas minoritas bertambah sehingga macro-F1 dan F1 kelas minoritas naik | Muhammad Romadhon Santoso (123140031) | Akurasi 95,92% (−0,06 vs baseline 95,98%), macro-F1 95,57% (+0,19), weighted-F1 95,96% (−0,02). F1 naik: Smut 89,80→91,84 (+2,04), Pokkah Boeng 96,55→98,25 (+1,70), Yellow Leaf +0,58. F1 turun: Banded Chlorosis 87,42→86,59 (−0,83), Brown Rust −0,58, Brown Spot −0,32. Rincian, mekanisme, dan kaveat pada bagian *E3 — Sampling data (rincian)* di bawah. |
| E4 | **Augmentasi online** | Perubahan tampilan gambar (misalnya warna, arah) yang dilakukan **saat pelatihan**, sehingga setiap epoch gambar yang sama tampil sedikit berbeda. Berbeda dengan augmentasi offline yang dibuat sekali lalu disimpan sebagai file. Hanya untuk data latih. | Hanya augmentasi **offline**: rotasi, equalisasi histogram, noise Gaussian, filter varians (hal. 8) | Offline tetap, **ditambah** online pada `train_dl`: `RandomResizedCrop` skala 0,7-1,0, flip H/V p=0,5, `ColorJitter` (brightness/contrast/saturation 0,2, hue 0,02). Ablasi opsional: geometri saja, warna saja | Baseline overfit sejak epoch 4 (rasio val/train loss 7,09x) karena offline hanya memberi 5 versi tetap per gambar. Data dari 3 sumber dengan cahaya/kamera berbeda (LODO 41-75%). Hipotesis: gap train-val mengecil, F1 Banded Chlorosis, Smut, Viral Disease naik | Muhammad Fajri Firdaus (123140050) | **Baru mode quick (8 epoch, seed 42), belum run penuh 55 epoch**; pembanding baseline 55 epoch sehingga tidak setara. Akurasi test: geo+warna 95,86% (−0,12), geo saja 96,16% (+0,18), warna saja 95,62% (−0,36); macro-F1 95,01 / 95,32 / 94,62 (baseline 95,38). Semua selisih <0,5 poin sehingga tidak diklaim perbaikan. Banded Chlorosis turun di ketiga varian (F1 82,01 / 84,56 / 82,96 vs 87,42); recall Viral Disease naik 86,98→93,49% pada kedua varian geometri. Hipotesis overfitting belum dapat diuji (rasio val/train loss baseline di epoch 8 baru 1,24x). Rincian pada bagian *E4 — Augmentasi online (rincian)* di bawah. |

Catatan untuk pengisi:
- **Perubahan kami:** tulis tepatnya apa yang diganti dan nilai parameternya.
- **Alasan / hipotesis:** tulis masalah apa di baseline yang ingin diperbaiki (lihat F1 per kelas di `PAPER_TO_CODE.md` bagian 5).
- **Hasil:** isi akurasi test, macro-F1, dan F1 kelas yang disasar, lalu bandingkan dengan baseline (akurasi 95,98%, macro-F1 95,38%).
## Hasil

| Model | Akurasi test | Capaian vs paper | Status |
|-------|-------------|------------------|--------|
| Paper (MobileViT-v2-100) | 96,45% | 100% | target |
| Baseline kami (seed 42, full 55 epoch) | 95,98% | 99,52% | Tercapai |
| E1 — weighted CE `p=1,0` (seed 42, 55 epoch, best-val ep 10) | 96,34% | 99,89% | Tercapai (+0,36 poin vs baseline, di bawah ambang klaim 0,5; macro-F1 95,66%) |
| E1 — weighted CE `p=0,5` (seed 42, 55 epoch, best-val ep 26) | 95,44% | 98,96% | Tercapai (−0,54 poin vs baseline; macro-F1 94,94%; ep terakhir 95,50% sama dengan baseline) |
| E1 — focal loss `gamma=2` (seed 42, 55 epoch, best-val ep 14) | 95,98% | 99,52% | Tercapai (0,00 poin vs baseline; macro-F1 95,18%; ep terakhir 95,44%) |
| E2 — AdamW + warmup + cosine + early stopping (seed 42, berhenti ep 41, best-val ep 26) | 95,80% | 99,33% | Tercapai (−0,18 poin vs baseline; macro-F1 95,18%; ep terakhir 95,80%) |
| E3 — weighted sampling (seed 42, 55 epoch, best-val ep 12) | 95,92% | 99,45% | Tercapai menurut ambang tugas (−0,06 poin vs baseline; macro-F1 95,57%) |
| E4 — augmentasi online geo+warna (quick 8 epoch, best-val ep 7) | 95,86% | 99,39% | Tercapai (−0,12 poin vs baseline 55 epoch; macro-F1 95,01%; belum run penuh) |
| E4 — augmentasi online geo saja (quick 8 epoch, best-val ep 8) | 96,16% | 99,70% | Tercapai (+0,18 poin, di bawah ambang klaim 0,5; macro-F1 95,32%; belum run penuh) |
| E4 — augmentasi online warna saja (quick 8 epoch, best-val ep 4) | 95,62% | 99,14% | Tercapai (−0,36 poin; macro-F1 94,62%; belum run penuh) |

### E1 — Loss function (rincian)

Lokasi: `notebooks/experiments/E1/` (`E1_loss_function_wce_p1.0_mobilevit_colab.ipynb`, `E1_loss_function_wce_p0.5_mobilevit_colab.ipynb`, dan `E1_loss_function_focal_g2.0_mobilevit_colab.ipynb`); hasil dan analisis: [`results/experiments/E1/README.md`](results/experiments/E1/README.md).

**Hipotesis yang diuji.** (1) Memberi bobot lebih besar pada kelas jarang di fungsi loss menaikkan recall kelas jarang dan macro-F1 tanpa mengubah data, model, atau waktu latih. (2) Setelah hasil (1), karena kesalahan terbesar ternyata kebingungan antar kelas yang mirip, focal loss yang memfokuskan gradien pada gambar sulit memperbaiki precision Banded Chlorosis dan recall Viral Disease.

**Konfigurasi.** Seed 42, split 70/15/15 sama dengan baseline, Adam `1e-3` lalu `1e-4`, batch 16. Yang diubah hanya fungsi loss latih. Weighted CE: `CrossEntropyLoss(weight=w)`, `w_c = (N / (K · n_c)) ** p` dari data latih (p1,0: Pokkah Boeng 5,40, Smut 3,20, Grassy shoot 2,92, Banded Chlorosis 2,15, ..., Brown Spot 0,45, rasio ±12×; p0,5: 2,32 sampai 0,67, rasio ±3,5×). Focal loss: `-(1 - p_t)^gamma * log(p_t)`, `gamma = 2`, tanpa alpha. Loss val/test CE biasa tanpa bobot, checkpoint dipilih dari akurasi validasi.

| Metrik | Baseline | E1 p1,0 | E1 p0,5 | E1c focal |
|---|---:|---:|---:|---:|
| Akurasi uji (best-val) | 95,98% | 96,34% (+0,36) | 95,44% (−0,54) | 95,98% (0,00) |
| Akurasi uji (epoch terakhir) | 95,50% | 95,68% | 95,50% | 95,44% |
| Macro-F1 (best-val) | 95,38% | 95,66% (+0,27) | 94,94% (−0,44) | 95,18% (−0,20) |
| Weighted-F1 (best-val) | 95,98% | 96,41% | 95,49% | 96,03% |
| Salah prediksi (dari 1.668) | 67 | 61 | 76 | 67 |
| F1 Smut / Pokkah Boeng | 89,80 / 96,55 | 90,72 / 98,25 | 90,72 / 96,55 | 91,67 / 94,74 |
| F1 Banded Chlorosis (precision) | 87,42 (82,50) | 85,03 (73,96) | 85,19 (75,82) | 85,53 (77,27) |
| Recall Viral Disease / Brown Rust | 86,98 / 91,04 | 86,98 / 92,04 | 88,17 / 90,05 | 90,53 / 91,54 |

**Catatan pembacaan hasil.**

- Selisih akurasi dan macro-F1 ketiga varian terhadap baseline berada di sekitar atau di bawah ambang klaim 0,5 poin pada satu seed, sehingga tidak dapat diklaim sebagai perbaikan.
- Weighted CE: hipotesis hanya sebagian sesuai. Recall Smut dan Pokkah Boeng sudah tinggi di baseline sehingga tidak naik, dan macro-F1 naik lebih kecil daripada akurasi. Kenaikan F1 Pokkah Boeng dan Smut pada p1,0 hanya berasal dari selisih satu gambar salah tebak.
- Banded Chlorosis: recall naik di ketiga varian tetapi precision turun karena gambar kelas lain ikut ditebak sebagai kelas ini (p1,0: 25, p0,5: 22, focal: 20, baseline: 14; sumbernya Brown Rust dan Brown Spot). F1 turun di ketiganya (−2,39, −2,23, −1,89). Pola yang sama tanpa memandang bentuk loss mengarah pada kemiripan visual antar kelas (paper hal. 11) sebagai penyebab, bukan fungsi loss; ini dugaan dari pola angka dan belum diuji.
- p0,5 kehilangan sebagian keuntungan p1,0 (Pokkah Boeng kembali ke baseline, kelas besar turun 1 sampai 1,4 poin F1). Akurasi epoch terakhirnya sama dengan baseline (95,50%), sehingga selisih di checkpoint terbaik kemungkinan dipengaruhi pemilihan checkpoint dan variasi acak.
- Focal loss: akurasi identik dengan baseline dan 67 salah prediksi yang sama jumlahnya. Recall Viral Disease naik 3,55 poin (+6 gambar) tetapi precision turun 3,22 poin; F1 Smut +1,87 (2 gambar) dan F1 Pokkah Boeng −1,81 (1 gambar). Kurva val loss lebih datar daripada baseline, tetapi akurasi test tidak ikut naik.
- Viral Disease tetap kelas terlemah pada semua varian.

**Keterbatasan.** Satu seed (42) tanpa ulangan dan kelas terkecil hanya 28 gambar di test set, sehingga selisih F1 per kelas di bawah sekitar 4 poin untuk kelas kecil tidak dapat dibedakan dari derau.

**Artefak.**

| Berkas | Isi |
|---|---|
| `results/experiments/E1/README.md` | Analisis lengkap E1 |
| `results/experiments/E1/hasil_E1_{wce_p1.0,wce_p0.5,focal_g2.0}_full_seed42.json` | Ringkasan hasil dan riwayat 55 epoch |
| `results/experiments/E1/history_E1_{wce_p1.0,wce_p0.5,focal_g2.0}_full_seed42.csv` | Riwayat latih |
| `results/experiments/E1/classification_report_E1_{wce_p1.0,wce_p0.5,focal_g2.0}_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `results/figures/E1/E1_{wce_p1.0,wce_p0.5,focal_g2.0}_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix |
| `best.pt` / `last.pt` | Bobot model; disimpan di Google Drive, tidak di-commit |

### E2 — Hyperparameter (rincian)

Lokasi: `notebooks/experiments/E2/E2_hyperparameter_mobilevit_colab.ipynb`; hasil dan analisis: [`results/experiments/E2/README.md`](results/experiments/E2/README.md).

**Hipotesis yang diuji.** Mengganti skema optimasi paper (Adam, LR bertangga `1e-3` → `1e-4`, 55 epoch tetap) dengan `AdamW` + warmup + cosine annealing + early stopping (H1) menekan overfitting yang muncul sejak epoch 4 di baseline, (H2) menstabilkan akurasi validasi, dan (H3) menaikkan akurasi uji dan macro-F1.

**Konfigurasi.** Seed 42, split 70/15/15 dan augmentasi offline sama dengan baseline (MD5 test set identik), batch 16, `CrossEntropyLoss` biasa. Yang diubah hanya hyperparameter optimasi: `AdamW` dengan `weight_decay = 1e-2` khusus bobot ≥2D (bias dan normalisasi tanpa decay), LR puncak `3e-4`, linear warmup 3 epoch dari `3e-5`, `CosineAnnealing` per step ke `1e-6` (dijadwalkan untuk 55 epoch), early stopping pada `val_acc` dengan `patience = 15` setelah epoch 25. Karena empat hyperparameter diubah bersamaan, efek masing-masing tidak dapat dipisahkan.

| Metrik | Baseline | E2 | Selisih |
|---|---:|---:|---:|
| Akurasi uji (best-val) | 95,98% (ep 25) | 95,80% (ep 26) | −0,18 (−3 gambar) |
| Akurasi uji (epoch terakhir) | 95,50% (ep 55) | 95,80% (ep 41) | +0,30 |
| Macro-F1 (best-val) | 95,38% | 95,18% | −0,20 |
| Weighted-F1 (best-val) | 95,98% | 95,85% | −0,13 |
| Akurasi validasi puncak | 96,70% | 97,06% | +0,36 (+6 gambar) |
| `val_loss` minimum | 0,0974 (ep 4) | 0,0868 (ep 22) | −0,0106 |
| Simpangan baku akurasi validasi ep 4–41 | 0,40% | 0,29% | −0,11 |
| Rasio `val_loss/train_loss` ep 26 / ep 41 | 2,17x / 4,04x | 2,51x / 8,40x | lebih besar |
| Epoch berjalan, waktu GPU T4 | 55, 213,6 menit | 41, 161,1 menit | −24,6% |
| F1 Banded Chlorosis (precision) | 87,42 (82,50) | 85,00 (76,40) | −2,42 |
| F1 Viral Disease (recall) | 90,74 (86,98) | 89,49 (88,17) | −1,25 |
| F1 Pokkah Boeng / Brown Rust / Yellow Leaf | 96,55 / 94,33 / 97,32 | 98,25 / 94,90 / 97,90 | +1,70 / +0,57 / +0,58 |

**Catatan pembacaan hasil.**

- H3 tidak didukung: selisih akurasi dan macro-F1 di bawah ambang klaim 0,5 poin, jadi E2 setara dengan baseline. Kenaikan akurasi validasi puncak (+0,36, 6 gambar) juga di bawah ambang dan tidak terbawa ke test set.
- H2 didukung pada satu seed: pada rentang epoch yang sama, akurasi validasi E2 lebih stabil dan tidak pernah turun di bawah 95,80%.
- H1 tidak didukung: `val_loss` E2 lebih rendah sampai epoch 26, tetapi setelah itu naik ke 0,148 sementara akurasi latih mencapai 99,03%. Pada epoch yang sama rasio `val_loss/train_loss` E2 lebih besar daripada baseline. Overfitting hanya tertunda. Dugaan kami, data latih yang berulang persis setiap epoch lebih berpengaruh daripada skema optimasi; belum diuji.
- Akurasi epoch terakhir E2 (95,80%) lebih tinggi daripada epoch terakhir baseline (95,50%), tetapi keduanya berasal dari epoch yang berbeda (41 dan 55), sehingga tidak setara.
- Early stopping berhenti saat LR masih 5,1 × 10⁻⁵ karena jadwal cosine dihitung untuk 55 epoch, sehingga ekor LR rendah tidak pernah dijalani.
- Banded Chlorosis mengulang pola E1 dan E3: recall naik, precision turun karena 21 gambar kelas lain (10 Brown Rust, 7 Brown Spot) ditebak sebagai kelas ini. Kenaikan F1 Pokkah Boeng berasal dari satu gambar.

**Keterbatasan.** Satu seed, empat hyperparameter diubah sekaligus (ablasi `E2_adam_cosine` belum dijalankan), jadwal cosine terpotong oleh early stopping, dan kelas terkecil di test set hanya 28 gambar (satu gambar = 3,57 poin F1).

**Menjalankan ulang.** Buka notebook di Google Colab (GPU T4). Sel 2: `VARIANT = "E2_adamw_cosine"`, `MODE = "full"`; `RESUME = True` melanjutkan dari `last.pt`. Keluaran di `/content/drive/MyDrive/sugarcane_mobilevit/ckpt_E2_adamw_cosine_full_seed42/`. Durasi terukur 161,1 menit (41 epoch, ±236 detik per epoch).

**Artefak.**

| Berkas | Isi |
|---|---|
| `results/experiments/E2/README.md` | Analisis lengkap E2 |
| `results/experiments/E2/hasil_E2_adamw_cosine_full_seed42.json` | Ringkasan hasil, hyperparameter, dan riwayat 41 epoch |
| `results/experiments/E2/history_E2_adamw_cosine_full_seed42.csv` | Riwayat latih |
| `results/experiments/E2/classification_report_E2_adamw_cosine_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `results/figures/E2/E2_kurva_dan_confusion_matrix.png`, `E2_vs_baseline_kurva.png` | Kurva, confusion matrix, dan overlay melawan baseline |
| `best.pt` / `last.pt` | Bobot model; disimpan di Google Drive, tidak di-commit |

### E3 — Sampling data (rincian)

Lokasi: `notebooks/experiments/E3/E3_sampling_data_mobilevit_colab.ipynb`; hasil dan analisis: [`results/experiments/E3/README.md`](results/experiments/E3/README.md).

**Hipotesis yang diuji.** Meningkatkan peluang terpilihnya kelas minoritas pada data latih akan memperbaiki macro-F1 dan F1 kelas minoritas tanpa mengubah komponen pelatihan lain.

**Konfigurasi.** Seed 42, split 70/15/15 (latih 38.920 gambar setelah lima versi augmentasi offline, validasi 1.668, uji 1.668), `mobilevitv2_100.cvnets_in1k` pralatih ImageNet, input 256 × 256, Adam, learning rate 1 × 10⁻³ selama 50 epoch lalu 1 × 10⁻⁴ selama 5 epoch, batch 16, cross-entropy, empat augmentasi offline. Yang diubah hanya pemuatan data: `shuffle=True` diganti `WeightedRandomSampler` dengan bobot tiap sampel `1/n_c` (`n_c` jumlah sampel kelasnya pada data latih), `replacement=True`, `num_samples = len(train_items)` = 38.920. Checkpoint terbaik dipilih berdasarkan akurasi validasi.

**Mekanisme sampler.** Karena bobotnya berbanding balik dengan jumlah sampel, peluang terpilih tiap kelas menjadi 1/11 (9,09%) dan tidak lagi mengikuti ukuran kelasnya. Nilai harapan jumlah pemilihan per epoch dan proporsi gambar unik yang terpakai, dihitung dari bobot tersebut:

| Kelas | Gambar latih | Porsi baseline | Porsi E3 | Perubahan | Pemilihan per epoch | Gambar unik per epoch |
|---|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 1.645 | 4,23% | 10,89% | 2,6× | 4.239 | 92% |
| Brown Rust | 4.680 | 12,02% | 3,83% | 0,3× | 1.490 | 27% |
| Brown Spot | 7.840 | 20,14% | 2,29% | 0,1× | 889 | 11% |
| Dried leaf | 2.860 | 7,35% | 6,26% | 0,9× | 2.438 | 57% |
| Grassy shoot | 1.210 | 3,11% | 14,81% | 4,8× | 5.763 | 99% |
| Healthy | 4.930 | 12,67% | 3,63% | 0,3× | 1.415 | 25% |
| Pokkah Boeng | 655 | 1,68% | 27,36% | 16,3× | 10.647 | 100% |
| Sett Rot | 2.280 | 5,86% | 7,86% | 1,3× | 3.059 | 74% |
| Smut | 1.105 | 2,84% | 16,22% | 5,7× | 6.311 | 100% |
| Viral Disease | 3.935 | 10,11% | 4,55% | 0,5× | 1.772 | 36% |
| Yellow Leaf | 7.780 | 19,99% | 2,30% | 0,1× | 896 | 11% |

Porsi baseline adalah proporsi kelas pada data latih tanpa sampler. Dua kolom terakhir adalah nilai harapan yang dihitung dari bobot yang dipakai, bukan hasil pengukuran langsung selama pelatihan.

**Hasil.** Selisih = E3 dikurangi baseline, dalam poin persentase.

| Metrik | Baseline | E3 | Selisih |
|---|---:|---:|---:|
| Akurasi uji (best-val) | 95,98% (1.601/1.668) | 95,92% (1.600/1.668) | −0,06 (−1 gambar) |
| Akurasi uji epoch terakhir (ep 55) | 95,50% | 95,50% | 0,00 |
| Macro-F1 (best-val) | 95,38% | 95,57% | +0,19 |
| Macro-F1 (epoch terakhir) | 94,53% | 94,61% | +0,08 |
| Weighted-F1 (best-val) | 95,98% | 95,96% | −0,02 |
| Akurasi validasi puncak | 96,70% (ep 25) | 96,70% (ep 12) | 0,00 |
| `val_loss` minimum | 0,0974 (ep 4) | 0,1030 (ep 12) | +0,0056 |
| Rata-rata akurasi validasi ep 1–55 | 96,02% | 95,59% | −0,43 |
| Simpangan baku akurasi validasi ep 1–55 | 0,43% | 0,67% | +0,24 |
| Epoch dengan akurasi validasi di atas baseline | — | 11 dari 55 | — |
| Waktu GPU T4 | 213,6 menit | 213,3 menit | −0,3 menit |

Capaian terhadap angka paper: 95,92% / 96,45% = 99,45%, memenuhi ambang tugas 91,63%. Selisih terhadap paper −0,53 poin persentase.

F1 per kelas pada test set (best-val), dengan TP dan FP yang dihitung ulang dari `prediksi_test.csv`:

| Kelas | Support | F1 baseline | F1 E3 | Selisih | TP baseline → E3 | FP baseline → E3 |
|---|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 71 | 87,42 | 86,59 | −0,83 | 66 → 71 | 14 → 22 |
| Brown Rust | 201 | 94,33 | 93,75 | −0,58 | 183 → 180 | 4 → 3 |
| Brown Spot | 336 | 97,77 | 97,45 | −0,32 | 329 → 325 | 8 → 6 |
| Dried leaf | 122 | 98,76 | 98,78 | +0,02 | 119 → 121 | 0 → 2 |
| Grassy shoot | 52 | 100,00 | 100,00 | 0,00 | 52 → 52 | 0 → 0 |
| Healthy | 211 | 96,52 | 96,26 | −0,26 | 208 → 206 | 12 → 11 |
| Pokkah Boeng | 28 | 96,55 | 98,25 | +1,70 | 28 → 28 | 2 → 1 |
| Sett Rot | 98 | 100,00 | 100,00 | 0,00 | 98 → 98 | 0 → 0 |
| Smut | 47 | 89,80 | 91,84 | +2,04 | 44 → 45 | 7 → 6 |
| Viral Disease | 169 | 90,74 | 90,52 | −0,22 | 147 → 148 | 8 → 10 |
| Yellow Leaf | 333 | 97,32 | 97,90 | +0,58 | 327 → 326 | 12 → 7 |

**Catatan pembacaan hasil.**

- Selisih akurasi (−0,06) dan macro-F1 (+0,19) berada di bawah ambang klaim tim 0,5 poin, sehingga tidak dapat diklaim sebagai perbaikan.
- Akurasi validasi puncak kedua run identik (96,70%, 1.613/1.668 gambar), hanya berbeda epoch. Pelatihan E3 berhenti efektif pada epoch 12, lalu 43 epoch berikutnya tidak menaikkan akurasi validasi meskipun tetap dijalankan penuh.
- Banded Chlorosis: recall naik dari 92,96% ke 100,00%, tetapi precision turun dari 82,50% ke 76,34%. Pertambahan TP hanya 5 gambar, sedangkan FP bertambah 8 (22 gambar lain diprediksi sebagai kelas ini: 10 Brown Rust, 7 Brown Spot, 4 Viral Disease, 1 Yellow Leaf). F1 kelas ini karena itu turun.
- Smut dan Pokkah Boeng, dua kelas dengan porsi terbesar setelah sampling, adalah satu-satunya kelas yang naik di atas 1 poin. Kelas menengah dan besar yang porsinya dipotong (Brown Rust 12,02% → 3,83%; Viral Disease 10,11% → 4,55%; Healthy 12,67% → 3,63%) seluruhnya turun.
- Jumlah perubahan F1 per kelas secara absolut adalah 6,55 poin, sedangkan perubahan macro-F1 hanya +0,19, sehingga pergeseran terjadi ke dua arah.
- Hipotesis didukung sebagian: macro-F1 naik tipis dan dua kelas minoritas membaik, tetapi akurasi keseluruhan tidak naik, Banded Chlorosis justru memburuk, dan belum ada uji signifikansi.

**Keterbatasan.** Satu seed (42) tanpa ulangan, checkpoint dipilih dari validasi, dan test set berisi 1.668 gambar dengan kelas terkecil 28 gambar (Pokkah Boeng), sehingga satu prediksi yang berubah setara 3,57 poin F1 untuk kelas tersebut. Akibatnya selisih F1 per kelas di bawah sekitar 4 poin untuk kelas kecil tidak dapat dibedakan dari derau.

**Menjalankan ulang.** Buka notebook pada Google Colab dengan runtime GPU T4. Sumber data default `DATA_SOURCE = "gdown"` (folder Drive `1oTdBNIGsf3iMhSKqPJg01GHWFclGet0L` berisi tiga zip), cadangan `"mendeley"` mengunduh dari sumber asli. Dengan `MODE = "full"` pelatihan berjalan 50 + 5 epoch; `RUN_TRAINING` dan `RUN_EVALUATION` bernilai `False` secara default dan harus diaktifkan manual. `RESUME = True` melanjutkan dari `last.pt` bila sesi Colab terputus. Keluaran tersimpan di `/content/drive/MyDrive/tubes dl/hasil_e3_sampling/ckpt_full_seed42/`. Durasi terukur 232,7 detik per epoch, total 213,3 menit untuk 55 epoch.

**Artefak.**

| Berkas | Isi |
|---|---|
| `results/experiments/E3/README.md` | Analisis lengkap E3 |
| `results/experiments/E3/hasil_e3_sampling_seed42.json` | Ringkasan hasil dan riwayat 55 epoch |
| `results/experiments/E3/history_e3_sampling_seed42.csv` | Riwayat latih (epoch, lr, train/val loss dan acc, detik) |
| `results/experiments/E3/classification_report_e3_sampling_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `results/experiments/E3/prediksi_test.csv` | Label sebenarnya dan prediksi pada 1.668 gambar uji |
| `results/figures/E3_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix |
| `best.pt` / `last.pt` | Bobot model; disimpan di Google Drive, tidak di-commit |

### E4 — Augmentasi online (rincian)

Lokasi: `notebooks/experiments/E4/E4_augmentasi_online_mobilevit_colab_quick.ipynb`; hasil dan analisis: [`results/experiments/E4/README.md`](results/experiments/E4/README.md).

**Hipotesis yang diuji.** Augmentasi online (gambar yang sama tampil berbeda tiap epoch) mengecilkan jarak train-val, menstabilkan kurva validasi, dan menaikkan F1 kelas lemah (Banded Chlorosis, Smut, Viral Disease, Brown Rust).

**Konfigurasi.** Seed 42, split 70/15/15 dan augmentasi offline sama dengan baseline, Adam `1e-3`, batch 16, `CrossEntropyLoss`. Ditambahkan pada data latih saja, di GPU per gambar: `RandomResizedCrop` skala 0,7 sampai 1,0, flip H/V p=0,5, `ColorJitter` (brightness/contrast/saturation 0,2, hue 0,02). Tiga varian: `E4_geo_color` (utama), `E4_geo` (crop + flip), `E4_color` (jitter saja).

**Batasan utama: mode quick.** Tiap varian dilatih 8 epoch pertama saja (LR `1e-3`, tanpa tahap `1e-4`), sedangkan baseline yang dibandingkan adalah run penuh 55 epoch. Hasil ini membandingkan varian E4 satu sama lain dan bukan vonis akhir terhadap baseline. Run penuh `E4_geo_color` belum dijalankan.

| Metrik | Baseline (55 ep) | geo+warna | geo | warna |
|---|---:|---:|---:|---:|
| Akurasi uji (best-val) | 95,98% | 95,86% (−0,12) | 96,16% (+0,18) | 95,62% (−0,36) |
| Akurasi uji epoch terakhir | 95,50% (ep 55) | 96,10% (ep 8) | 96,16% (ep 8) | 94,72% (ep 8) |
| Macro-F1 (best-val) | 95,38% | 95,01% (−0,37) | 95,32% (−0,06) | 94,62% (−0,77) |
| Akurasi val puncak (epoch) | 96,70% (25) | 96,82% (7) | 96,40% (8) | 96,52% (4) |
| Gap akurasi latih − val, epoch 8 | +0,37 | −1,67 | −1,42 | +1,35 |
| Rasio val/train loss, epoch 8 | 1,24x | 0,71x | 0,82x | 1,49x |
| Detik per epoch | 233 | 269 | 259 | 262 |

F1 kelas lemah (baseline → geo+warna / geo / warna):

| Kelas | Baseline | geo+warna | geo | warna |
|---|---:|---:|---:|---:|
| Banded Chlorosis | 87,42 | 82,01 | 84,56 | 82,96 |
| Smut | 89,80 | 93,18 | 92,47 | 88,17 |
| Viral Disease | 90,74 | 91,07 | 94,05 | 89,91 |
| Brown Rust | 94,33 | 93,47 | 92,51 | 94,00 |

**Catatan pembacaan hasil.**

- Selisih akurasi −6 sampai +3 gambar (ambang tim 8 gambar) dan macro-F1 −0,06 sampai −0,77 poin: tidak ada perbaikan yang dapat diklaim. Akurasi val berayun hingga 2 poin antar-epoch (geo: 96,04% lalu 94,06%), lebih besar daripada jarak antarvarian pada akurasi val puncak (0,42 poin). Urutan varian menurut val (geo+warna > warna > geo) berbeda dari urutan menurut test (geo > geo+warna > warna), sehingga urutan itu tidak dapat dipercaya pada satu seed.
- Hipotesis overfitting belum dapat diuji: rasio val/train loss baseline di epoch 8 baru 1,24x (7,09x baru terjadi di epoch 55). Varian geometri justru berakurasi latih di bawah val karena gambar latih lebih sulit; train loss geo+warna masih turun (0,143 vs 0,092) dan akurasi val puncak ada di batas jadwal, jadi model belum konvergen.
- Varian warna saja berperilaku seperti baseline (rasio 1,49x vs 1,24x). Efek yang terlihat pada kurva berasal dari crop dan flip (dugaan dari kurva, belum diuji ulang).
- Banded Chlorosis turun di ketiga varian, termasuk `E4_color` tanpa crop, sehingga crop saja bukan penjelasan. Recall Viral Disease naik 86,98% → 93,49% pada kedua varian geometri (+11 gambar benar), perubahan paling konsisten; pada geo+warna precision turun (FP 8 → 20). Kenaikan F1 Smut pada varian geometri berasal dari precision (FP 7 → 0), gambar benar justru 44 → 41.
- Risiko ColorJitter pada kelas berwarna tidak terbukti: Yellow Leaf naik di ketiganya, Brown Spot hampir tidak berubah, dan Brown Rust turun lebih jauh pada varian tanpa jitter. Overhead waktu +11% sampai +15% per epoch.

**Keterbatasan.** 8 epoch, satu seed, pembanding baseline 55 epoch, tanpa uji signifikansi; kelas terkecil 28 gambar di test set (satu gambar = 3,57 poin F1), sehingga selisih F1 kelas kecil di bawah sekitar 4 poin tidak dapat dibedakan dari derau.

**Menjalankan ulang.** Buka notebook di Google Colab (GPU T4). `VARIANT = "all"` dan `MODE = "quick"` menjalankan ketiga varian berurutan (1,78 jam terukur). Untuk hasil sebanding baseline: `VARIANT = "E4_geo_color"`, `MODE = "full"` (±4 jam, `RESUME = True` melanjutkan dari `last.pt`).

**Artefak.**

| Berkas | Isi |
|---|---|
| `results/experiments/E4/README.md` | Analisis lengkap E4 |
| `results/experiments/E4/hasil_{E4_geo_color,E4_geo,E4_color}_quick_seed42.json` | Ringkasan hasil dan riwayat 8 epoch |
| `results/experiments/E4/history_{...}_quick_seed42.csv` | Riwayat latih |
| `results/experiments/E4/classification_report_{...}_quick_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `results/figures/E4/{...}_kurva_dan_confusion_matrix.png`, `{...}_vs_baseline_kurva.png`, `{...}_pratinjau_augmentasi.png` | Kurva, confusion matrix, overlay vs baseline, pratinjau augmentasi |
| `best.pt` / `last.pt` | Bobot model; disimpan di Google Drive, tidak di-commit |

## Luaran

- [ ] Repositori GitHub (tag `v1.0`)
- [ ] Laporan IEEE 4-6 halaman (`report/`)
- [ ] Video YouTube maks. 15 menit: (tautan)
- [ ] Slide presentasi (`docs/slides/`)

## Jadwal

| Tanggal | Kegiatan |
|---------|----------|
| 4 Des | Batas persetujuan paper |
| 9 Des | Coaching clinic 2 (laporan kemajuan) |
| 14 Des, 23.59 WIB | Pengumpulan akhir (repo tag v1.0, laporan, slide, video) |
| 16 Des | Presentasi (5 menit presentasi, 10 menit tanya jawab) |



