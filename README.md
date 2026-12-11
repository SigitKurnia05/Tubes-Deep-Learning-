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
│   └── experiments/        # notebook eksperimen tambahan (E1-E5)
├── src/                    # kode modular (data, models, training, evaluation)
├── configs/                # konfigurasi eksperimen
├── results/                # baseline/, experiments/, figures/
├── report/                 # laporan IEEE 4-6 halaman + figures/
└── docs/                   # slides/ dan video/ (tautan YouTube)
```

## Baseline

`notebooks/01_baseline_sugarcane_mobilevit_colab.ipynb` adalah baseline reproduksi dan acuan implementasi paper: PyTorch, MobileViT-v2-100 berbobot ImageNet, input 256x256, Adam (lr 1e-3 selama 50 epoch, lalu 1e-4 selama 5 epoch), batch 16, split 70/15/15, augmentasi offline hanya pada data latih.

Menjalankan: buka di Google Colab dengan GPU T4, lalu jalankan semua sel dari atas ke bawah. `MODE = "quick"` untuk cek pipeline, `"full"` untuk reproduksi sesuai paper.

## Eksperimen tambahan (E1-E4) dan gabungan (E5)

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
| E4 | **Augmentasi online** | Perubahan tampilan gambar (misalnya warna, arah) yang dilakukan **saat pelatihan**, sehingga setiap epoch gambar yang sama tampil sedikit berbeda. Berbeda dengan augmentasi offline yang dibuat sekali lalu disimpan sebagai file. Hanya untuk data latih. | Hanya augmentasi **offline**: rotasi, equalisasi histogram, noise Gaussian, filter varians (hal. 8) | Offline tetap, **ditambah** online pada `train_dl`: `RandomResizedCrop` skala 0,7-1,0, flip H/V p=0,5, `ColorJitter` (brightness/contrast/saturation 0,2, hue 0,02). Ablasi opsional: geometri saja, warna saja | Baseline overfit sejak epoch 4 (rasio val/train loss 7,09x) karena offline hanya memberi 5 versi tetap per gambar. Data dari 3 sumber dengan cahaya/kamera berbeda (LODO 41-75%). Hipotesis: gap train-val mengecil, F1 Banded Chlorosis, Smut, Viral Disease naik | Muhammad Fajri Firdaus (123140050) | Run penuh `E4_geo_color` (seed 42, 55 epoch, best-val ep 33): akurasi **96,46%** (+0,48 poin, +8 gambar), macro-F1 95,68% (+0,30); epoch terakhir 96,52% (+1,02). Selisih akurasi tepat di bawah ambang 0,5 poin, sehingga **tidak diklaim sebagai perbaikan**. Overfitting berkurang: rasio val/train loss epoch 55 3,69x (baseline 7,09x). F1 naik: Smut +4,58, Viral Disease +3,05, Healthy +1,34; turun: Banded Chlorosis −5,60 (recall 92,96→76,06%). Run quick 8 epoch tiga varian (geo+warna −0,12, geo +0,18, warna −0,36) hanya untuk memilih varian. Rincian pada bagian *E4 — Augmentasi online (rincian)* di bawah. |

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
| E4 — augmentasi online geo+warna (seed 42, 55 epoch, best-val ep 33) | 96,46% | 100,01% | Tercapai (+0,48 poin vs baseline, tepat di bawah ambang klaim 0,5; macro-F1 95,68%; epoch terakhir 96,52%). Angka paper dihitung pada 1.663 gambar uji, kami 1.668 |
| **E5 — gabungan E1 `p=1,0` + E4** (seed 42, 55 epoch, best-val ep 54) | **96,64%** | 100,20% | Tercapai (**+0,66 poin vs baseline, lolos ambang 0,5**; macro-F1 96,12%; ep terakhir 96,70%) |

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

Lokasi: `notebooks/experiments/E4/` (`E4_augmentasi_online_mobilevit_colab_quick.ipynb` untuk tiga varian 8 epoch, `E4_augmentasi_online_mobilevit_colab_geo_color_full.ipynb` untuk run penuh); hasil dan analisis: [`results/experiments/E4/README.md`](results/experiments/E4/README.md).

**Hipotesis yang diuji.** Augmentasi online (gambar yang sama tampil berbeda tiap epoch) mengecilkan jarak train-val, menstabilkan kurva validasi, dan menaikkan F1 kelas lemah (Banded Chlorosis, Smut, Viral Disease, Brown Rust).

**Konfigurasi.** Seed 42, split 70/15/15 dan augmentasi offline sama dengan baseline, Adam `1e-3` (50 epoch) lalu `1e-4` (5 epoch), batch 16, `CrossEntropyLoss`. Ditambahkan pada data latih saja, di GPU per gambar: `RandomResizedCrop` skala 0,7 sampai 1,0, flip H/V p=0,5, `ColorJitter` (brightness/contrast/saturation 0,2, hue 0,02). Varian `E4_geo_color` (utama), `E4_geo`, `E4_color`. Alur: tiga varian dijalankan quick (8 epoch), `E4_geo_color` dipilih dari akurasi **validasi** tertinggi (96,82%), lalu dijalankan penuh 55 epoch. Ablasi `E4_geo` dan `E4_color` tidak dijalankan penuh.

**Hasil run penuh.** Selisih = E4 dikurangi baseline, dalam poin persentase.

| Metrik | Baseline | E4 geo+warna | Selisih |
|---|---:|---:|---:|
| Akurasi uji (best-val) | 95,98% (1.601/1.668) | 96,46% (1.609/1.668) | +0,48 (+8 gambar) |
| Akurasi uji epoch terakhir (ep 55) | 95,50% | 96,52% | +1,02 |
| Macro-F1 (best-val) | 95,38% | 95,68% | +0,30 |
| Macro-F1 (epoch terakhir) | 94,53% | 95,47% | +0,94 |
| Weighted-F1 (best-val) | 95,98% | 96,43% | +0,45 |
| Akurasi val puncak (epoch) | 96,70% (25) | 97,48% (33) | +0,78 |
| Rata-rata akurasi val epoch 51–55 | 96,24% | 96,87% | +0,64 |
| Epoch dengan akurasi val ≥ 96,5% | 5 dari 55 | 32 dari 55 | — |
| `val_loss` minimum (epoch) | 0,0974 (4) | 0,0821 (16) | −0,0153 |
| Rasio val/train loss, epoch 55 | 7,09x | 3,69x | — |
| Gap akurasi latih − val, epoch 55 | +2,65 | +1,26 | — |
| Detik per epoch / total | 233 / 213,6 menit | 258 / 236,7 menit | +11% |

F1 per kelas (best-val), dengan gambar benar dan FP dari classification report:

| Kelas | Support | F1 baseline | F1 E4 | Selisih | Benar baseline → E4 | FP baseline → E4 |
|---|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 71 | 87,42 | 81,82 | −5,60 | 66 → 54 | 14 → 7 |
| Brown Rust | 201 | 94,33 | 95,07 | +0,74 | 183 → 193 | 4 → 12 |
| Brown Spot | 336 | 97,77 | 97,77 | 0,00 | 329 → 329 | 8 → 8 |
| Dried leaf | 122 | 98,76 | 97,48 | −1,28 | 119 → 116 | 0 → 0 |
| Grassy shoot | 52 | 100,00 | 100,00 | 0,00 | 52 → 52 | 0 → 0 |
| Healthy | 211 | 96,52 | 97,86 | +1,34 | 208 → 206 | 12 → 4 |
| Pokkah Boeng | 28 | 96,55 | 96,55 | 0,00 | 28 → 28 | 2 → 2 |
| Sett Rot | 98 | 100,00 | 100,00 | 0,00 | 98 → 98 | 0 → 0 |
| Smut | 47 | 89,80 | 94,38 | +4,58 | 44 → 42 | 7 → 0 |
| Viral Disease | 169 | 90,74 | 93,79 | +3,05 | 147 → 166 | 8 → 19 |
| Yellow Leaf | 333 | 97,32 | 97,74 | +0,42 | 327 → 325 | 12 → 7 |

**Catatan pembacaan hasil.**

- Selisih akurasi uji +0,48 poin (8 gambar) tepat di bawah ambang klaim 0,5 poin pada satu seed, sehingga tidak dapat diklaim sebagai perbaikan; selisih macro-F1 (+0,30) juga di bawahnya. Capaian terhadap paper 100,01% tidak bermakna karena paper memakai 1.663 gambar uji.
- Arah positif didukung beberapa pengamatan terpisah: akurasi epoch terakhir +1,02, kurva validasi yang lebih tinggi sepanjang pelatihan, dan rasio val/train loss yang jauh lebih rendah. Puncak akurasi val 97,48% di epoch 33 menonjol dari epoch di sekitarnya (96,82% di ep 32, 96,10% di ep 34), sehingga pemilihan checkpoint dari puncak itu cenderung optimistis; akurasi uji epoch terakhir (96,52%) hampir sama dengan checkpoint terbaik (96,46%).
- Hipotesis overfitting didukung: `val_loss` E4 tidak naik setelah epoch 16 (rata-rata epoch 17–55: 0,106, baseline 0,135), sedangkan baseline naik dari epoch 4. Akurasi latih E4 lebih rendah dari baseline (gambar latih lebih sulit), train loss akhir 0,030 vs 0,021.
- Hipotesis kelas lemah hanya sebagian sesuai. Smut, Viral Disease, dan Brown Rust naik; **Banded Chlorosis turun paling besar** (recall 92,96% → 76,06%, 12 gambar benar hilang), kebalikan dari hipotesis. Penurunan serupa muncul di ketiga varian quick (−5,41, −2,86, −4,46), termasuk `E4_color` tanpa crop, sehingga bukan efek crop saja. Penyebab belum diuji; confusion matrix per pasangan kelas belum dibaca.
- Viral Disease: gambar benar +19, tetapi FP 8 → 19 sehingga F1 hanya +3,05. Smut: kenaikan F1 berasal dari precision (FP 7 → 0), gambar benar justru 44 → 42. Pergeseran per kelas (Viral Disease +19, Brown Rust +10, Banded Chlorosis −12) jauh lebih besar daripada kenaikan total (+8 gambar).
- Risiko `ColorJitter` pada kelas berwarna tidak terbukti: Yellow Leaf +0,42, Brown Spot 0,00, Brown Rust +0,74.
- Hasil quick (8 epoch): `E4_geo_color` 95,86% (−0,12), `E4_geo` 96,16% (+0,18), `E4_color` 95,62% (−0,36). Selisih antarvarian tidak terpisah dari derau dan urutan menurut val berbeda dari menurut test, sehingga ablasi quick tidak membuktikan komponen mana yang bekerja.

**Keterbatasan.** Satu seed (42) tanpa ulangan, sehingga variasi antar-seed belum terukur dan +0,48 poin tidak dapat dibedakan dari derau; kelas terkecil 28 gambar di test set (satu gambar = 3,57 poin F1); tidak ada uji signifikansi (prediksi per gambar tidak disimpan); hanya `E4_geo_color` yang dijalankan penuh.

**Menjalankan ulang.** Buka notebook run penuh di Google Colab (GPU T4): `VARIANT = "E4_geo_color"`, `MODE = "full"`, `RESUME = True` melanjutkan dari `last.pt` bila sesi terputus. Durasi terukur 258 dtk/epoch, total 236,7 menit.

### E5 — Gabungan E1 dan E4 (rincian)

Lokasi: `notebooks/experiments/E5/E5_gabungan_wce_aug_online_mobilevit_colab.ipynb`; hasil dan analisis: [`results/experiments/E5/README.md`](results/experiments/E5/README.md).

**Yang digabung.** Hanya komponen yang menaikkan akurasi test terhadap baseline: weighted CE `p=1,0` (E1, +0,36) dan augmentasi online (E4, +0,48). E1 `p=0,5`, focal loss, E2, dan E3 tidak dipakai karena tidak menaikkan akurasi. Komponen lain tetap sama dengan baseline (seed 42, split 70/15/15, Adam `1e-3` lalu `1e-4`, batch 16).

| Metrik | Baseline | E1 `p=1,0` | E4 | E5 |
|---|---:|---:|---:|---:|
| Akurasi test | 95,98% | 96,34% | 96,46% | **96,64%** |
| Macro-F1 | 95,38% | 95,66% | 95,68% | **96,12%** |
| Selisih akurasi vs baseline | 0,00 | +0,36 | +0,48 | **+0,66** (11 gambar) |

**Kaveat.**
- Hanya E5 yang lolos ambang 0,5 poin terhadap baseline. Terhadap E1 `p=1,0` (+0,30) dan E4 (+0,18) selisihnya di bawah ambang, jadi belum dapat dikatakan lebih baik dari keduanya secara pasti.
- Akurasi E5 melewati angka paper 0,19 poin (sekitar 3 gambar) dengan jumlah gambar uji berbeda (1.668 dan 1.663), sehingga tidak dibaca sebagai melampaui paper.
- Komponen dipilih berdasarkan hasil test E1 dan E4, jadi angka E5 tidak sepenuhnya bebas dari pemilihan itu. Satu seed, satu run.
- F1 Banded Chlorosis turun 1,36 poin (recall 100%, precision 75,53%); pola ini mirip E1.

**Artefak.**

| Berkas | Isi |
|---|---|
| `results/experiments/E4/README.md` | Analisis lengkap E4 |
| `results/experiments/E4/{hasil,history,classification_report}_E4_geo_color_full_seed42.*` | Run penuh: ringkasan dan riwayat 55 epoch, riwayat latih, F1 per kelas |
| `results/experiments/E4/{hasil,history,classification_report}_{E4_geo_color,E4_geo,E4_color}_quick_seed42.*` | Run quick tiga varian |
| `results/figures/E4/E4_geo_color_full_{kurva_dan_confusion_matrix,vs_baseline_kurva}.png` | Run penuh: kurva, confusion matrix, overlay vs baseline |
| `results/figures/E4/{varian}_quick_*.png`, `{varian}_pratinjau_augmentasi.png` | Run quick dan pratinjau augmentasi |
| `results/experiments/E5/README.md` | Analisis lengkap E5 |
| `results/experiments/E5/hasil_E5_wce_geo_color_full_seed42.json` | Ringkasan hasil dan riwayat 55 epoch |
| `results/experiments/E5/history_E5_wce_geo_color_full_seed42.csv` | Riwayat latih |
| `results/experiments/E5/classification_report_E5_wce_geo_color_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `results/figures/E5/` | Kurva dan confusion matrix, overlay vs baseline, pratinjau augmentasi |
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



