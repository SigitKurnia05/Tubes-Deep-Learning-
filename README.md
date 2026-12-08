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
| E1 | **Loss function** | Fungsi yang mengukur seberapa salah prediksi model. Model belajar dengan memperkecil nilainya. Mengubahnya mengubah **kesalahan mana yang dihukum lebih berat** (misalnya kesalahan pada kelas yang jarang). | `CrossEntropyLoss` biasa, semua kelas diperlakukan sama (hal. 9) | (isi) | (isi) | (isi) | (isi) |
| E2 | **Hyperparameter** | Pengaturan pelatihan yang ditentukan manusia, bukan dipelajari model: jenis optimizer, learning rate, jadwal learning rate, batch size, weight decay. Mengubahnya mengubah **cara dan kecepatan model belajar**. | Adam, LR 1e-3 selama 50 epoch lalu 1e-4 selama 5 epoch, batch 16 (Tabel 4, hal. 10) | `AdamW` (`lr=3e-4`, `wd=1e-2` khusus bobot ≥2D; bias/norm=0) + Linear Warmup 3 epoch (`3e-5`→`3e-4`) + `CosineAnnealingLR` (`3e-4`→`1e-6`) + Early Stopping (`monitor=val_acc`, `patience=15`, `min_epoch=25`, maks. 55 ep) | Baseline mengalami overfitting dini (`val_loss` min 0,0974 di ep 4 lalu naik ke 0,1472; rasio `val/train` 7,09x), `val_acc` berosilasi (`std 0,40%`), dan drop LR ep 51 telat (test acc ep 55 turun ke 95,50%). Hipotesis: `AdamW` + warmup + cosine + early stopping menekan overfitting, menstabilkan validasi, dan meningkatkan test acc/macro-F1 | Sigit Kurnia Hartawan | Test acc **95,80%** (−0,18 poin vs baseline; ep terakhir 95,80% vs 95,50%), macro-F1 **95,18%** (−0,20 poin), val acc puncak **97,06%** (ep 26, min `val_loss` 0,0868), stop ep 41 (hemat 24,6% waktu). Pokkah Boeng +1,70 (98,25%), Brown Rust +0,57 (94,90%), namun Banded Chlorosis −2,42 (85,00%) & Viral Disease −1,25 (89,49%). Selisih <0,5 poin (setara baseline) |
| E3 | **Sampling data** | Cara memilih gambar yang masuk ke tiap batch saat pelatihan. Mengubahnya mengubah **seberapa sering tiap kelas muncul**, tanpa membuat gambar baru. | Batch diacak biasa, tanpa sampler khusus (jumlah per kelas timpang, Tabel 3 hal. 7) | `WeightedRandomSampler` berbobot invers frekuensi kelas, `replacement=True`, 38.920 sampel per epoch; komponen lain tetap mengikuti baseline | Meningkatkan paparan kelas minoritas untuk memperbaiki macro-F1 dan kinerja per kelas | Muhammad Romadhon Santoso (123140031) | Akurasi uji 95,92%; macro-F1 95,57%; F1 Smut 91,84%, Pokkah Boeng 98,25%, Banded Chlorosis 86,59%. |
| E4 | **Augmentasi online** | Perubahan tampilan gambar (misalnya warna, arah) yang dilakukan **saat pelatihan**, sehingga setiap epoch gambar yang sama tampil sedikit berbeda. Berbeda dengan augmentasi offline yang dibuat sekali lalu disimpan sebagai file. Hanya untuk data latih. | Hanya augmentasi **offline**: rotasi, equalisasi histogram, noise Gaussian, filter varians (hal. 8) | Offline tetap, **ditambah** online pada `train_dl`: `RandomResizedCrop` skala 0,7-1,0, flip H/V p=0,5, `ColorJitter` (brightness/contrast/saturation 0,2, hue 0,02). Ablasi opsional: geometri saja, warna saja | Baseline overfit sejak epoch 4 (rasio val/train loss 7,09x) karena offline hanya memberi 5 versi tetap per gambar. Data dari 3 sumber dengan cahaya/kamera berbeda (LODO 41-75%). Hipotesis: gap train-val mengecil, F1 Banded Chlorosis, Smut, Viral Disease naik | Muhammad Fajri Firdaus | (isi) |

Catatan untuk pengisi:
- **Perubahan kami:** tulis tepatnya apa yang diganti dan nilai parameternya.
- **Alasan / hipotesis:** tulis masalah apa di baseline yang ingin diperbaiki (lihat F1 per kelas di `PAPER_TO_CODE.md` bagian 5).
- **Hasil:** isi akurasi test, macro-F1, dan F1 kelas yang disasar, lalu bandingkan dengan baseline (akurasi 95,98%, macro-F1 95,38%).
## Hasil

| Model | Akurasi test | Capaian vs paper | Status |
|-------|-------------|------------------|--------|
| Paper (MobileViT-v2-100) | 96,45% | 100% | target |
| Baseline kami (seed 42, full 55 epoch) | 95,98% | 99,52% | Tercapai |
| E1 | (isi) | (isi) | (isi) |
| E2 (AdamW + Warmup + Cosine + ES, ep 41) | 95,80% | 99,33% | Tercapai (−0,18 poin vs baseline) |
| E3 — weighted sampling (seed 42, 55 epoch) | 95,92% | 99,45% | Tercapai menurut ambang tugas |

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



