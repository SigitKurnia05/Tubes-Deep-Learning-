# PAPER_TO_CODE: Peta Paper ke Kode

**Paper:** Franco-Hernández, Mejía-Domínguez, Rodríguez-Gallo. *Benchmarking vision transformers and convolutional networks for sugarcane leaf disease classification on a consolidated multi-source dataset.* Neural Computing and Applications (2026) 38:782. DOI 10.1007/s00521-026-12536-8

**Kode rujukan penulis:** https://github.com/mfrancohrz/MobileViT-Sugarcane

**Cara membaca:**
- "Hal." adalah halaman PDF paper (sama dengan "Page X of 23" di header).
- "Sel NB" adalah nomor sel di `notebooks/01_baseline_sugarcane_mobilevit_colab.ipynb` (sel 0 = judul, 1 = setup).
- Kolom `src/` diisi setelah notebook dipecah menjadi modul. Saat ini masih kosong.
- Setiap anggota harus bisa menjelaskan seluruh tabel, bukan hanya bagiannya (lingkup tanya jawab, slide 8).

## 1. Ringkasan paper

| Item | Isi | Hal. |
|---|---|---|
| Masalah | Klasifikasi 11 kelas penyakit daun tebu (9 penyakit, daun kering, sehat) | 1, 6 |
| Data | 3 dataset publik Mendeley digabung, total **11.120 gambar** | 6, 7 (Tabel 3) |
| Model terbaik | **MobileViT-v2-100**, transfer learning ImageNet, input 256x256 | 8, 10 |
| Angka target | **Akurasi test 96,45%**, macro-F1 96,15%, weighted-F1 96,46%, test set 1.663 gambar | 11 (Tabel 5), 12 (Tabel 6) |
| Ambang tugas besar | Tercapai bila >= 95% x 96,45% = **91,63%**; Mendekati 86,81% sampai 91,63% | slide dosen |
| Pembanding (benchmark) | 10 model: ResNet50, MobileNetV3Small, ConvNeXt-Tiny, DenseNet201, VGG19, EdgeNeXt-XX-Small, EfficientFormer-L1, EfficientNet-B0, MobileViT-v2-200, MobileViT-v2-100 | 11 (Tabel 5) |
| Kontribusi tambahan | Ablasi, LODO, Grad-CAM, t-SNE, UMAP | 12, 14, 15, 16-17 |

## 2. Peta per lingkup tanya jawab

### Lingkup 1: Pra-pemrosesan data hingga siap dilatih

| Komponen | Isi di paper | Hal. | Sel NB | `src/` | PIC |
|---|---|---|---|---|---|
| 3 dataset | D1 Sugarcane Leaf Image (6.638), D2 Sugarcane Disease (1.961), D3 Sugarcane Leaf Disease (2.521) | 6, 7 (Tabel 3) | 2, 3 | | |
| Penggabungan 11 kelas | D2: hanya kelas yang cocok dengan D1. D3: dipakai penuh. Hasil harus cocok dengan Tabel 3 | 6, 7 (Tabel 3) | 4 | | |
| Pembersihan label Pokkah Boeng | 110 gambar pertama kelas Pokkah Boeng sebenarnya Smut, dibuang (297 menjadi 187) | 6 | 4 (`POKKAH_DROP`) | | |
| Resize | 224x224 untuk 7 model, **256x256** untuk MobileViT-v2 dan EdgeNeXt | 6, 7 | 5 | | |
| Normalisasi piksel ke [0,1] | `transforms.Normalize` | 7 | 7 (`DS.__getitem__`, `/255`) | | |
| Urutan split | Test 15% dipisah **dulu**, lalu augmentasi hanya pada 85% sisanya, lalu split akhir **70/15/15** | 7, 8 | 5 | | |
| Rotasi +-15 derajat | Transformasi affine | 8 | 5 (`aug_rotate`) | | |
| Equalisasi histogram kanal Y | Kontras tanpa mengubah warna | 8 | 5 (`aug_equalize`) | | |
| Noise Gaussian | Noise terkontrol | 8 | 5 (`aug_noise`) | | |
| Filter varians lokal 3x3 | Menonjolkan tekstur | 8 | 5 (`aug_variance`) | | |
| Augmentasi disimpan offline per kelas | Pakai OpenCV, simpan di folder per kelas dan jenis transformasi | 8 | 5 | | |

### Lingkup 2: Definisi model dan fungsi pendukung

| Komponen | Isi di paper | Hal. | Sel NB | `src/` | PIC |
|---|---|---|---|---|---|
| Arsitektur MobileViT-v2 (CNN lokal + ViT global) | Hibrida CNN dan Transformer, Gambar 4 | 8 | 7 (`timm.create_model`) | | |
| Library | PyTorch + `timm` | 8 | 1, 7 | | |
| Bobot pretrained ImageNet | Transfer learning | 8, 10 (Tabel 4) | 7 (`pretrained=True`) | | |
| Kepala klasifikasi 11 kelas | `reset_classifier`, 1 layer linear ke 11 dimensi, lalu Softmax | 8 | 7 (`num_classes=11`) | | |
| Dataset dan DataLoader | Batch 16 | 9, 10 | 7 | | |

### Lingkup 3: Pelatihan dan skema validasi

| Komponen | Isi di paper | Hal. | Sel NB | `src/` | PIC |
|---|---|---|---|---|---|
| Loss | CrossEntropyLoss | 9 | 8 | | |
| Optimizer | Adam | 9 | 8 | | |
| Learning rate dua fase | Fase 1: 1e-3 selama 50 epoch. Fase 2: 1e-4 selama 5 epoch. Total 55 | 10 (Tabel 4), 9 | 2 (`LR1, LR2`), 8 | | |
| Batch size | 16 | 10 (Tabel 4) | 2 | | |
| Validation set | Dipakai untuk tuning dan mendeteksi overfitting | 8 | 8 (`evaluate(val_dl)`) | | |
| Model disimpan | Paper: state akhir model disimpan | 9 | 8, 9 | | |

### Lingkup 4: Pengujian model terlatih

| Komponen | Isi di paper | Hal. | Sel NB | `src/` | PIC |
|---|---|---|---|---|---|
| Test set asli tanpa augmentasi | 15%, 1.663 gambar | 8, 12 (Tabel 6) | 5, 9 | | |
| Accuracy, precision, recall, F1 | Per kelas, macro avg, weighted avg (Pers. 1 sampai 6) | 9 | 9 (`classification_report`) | | |
| Tabel per kelas | Target pembanding Tabel 6 | 12 | 9 | | |
| Confusion matrix | Biasa dan ternormalisasi | 9, 13 (Gambar 6) | 10 | | |
| Kurva latih | Loss dan akurasi per epoch | 10 (Gambar 5) | 10 | | |
| Simpan hasil | - | - | 11 | | |

### Lingkup 5: Modifikasi untuk peningkatan kinerja (eksperimen tambahan)

| Ide | Dasar di paper | Hal. | Sel NB | `src/` | PIC |
|---|---|---|---|---|---|
| Penanganan ketidakseimbangan kelas (weighted loss, oversampling, focal loss) | Paper mengakui belum dilakukan dan menjadikannya future work | 19 | E1 (`notebooks/experiments/E1/`): sel 5b & 8 (`CrossEntropyLoss(weight=w)` untuk $p=1,0$ & $p=0,5$; `FocalLoss` $\gamma=2$). E3 (`notebooks/experiments/E3/`): sel 6–7 (`WeightedRandomSampler` bobot $1/n_c$) | | Muhammad Fadhilah Akbar (E1), Muhammad Romadhon Santoso (E3) |
| Optimasi pelatihan (optimizer, jadwal LR, weight decay, early stopping) | Ablasi paper: skema LR dua fase +0,69 poin; LODO memakai early stopping patience 10 | 10, 12, 14–15 | E2 (`notebooks/experiments/E2/`): sel 2 (`HP`), sel 6 (jadwal LR), sel 8 (`AdamW` + linear warmup 3 ep + cosine + early stopping) | | Sigit Kurnia Hartawan (E2) |
| Generalisasi lintas kondisi / pengurangan overfitting (augmentasi online) | LODO hanya 40,87%, 67,74%, 74,82%; paper hanya memakai augmentasi offline | 8, 14–15, 19 | E4 (`notebooks/experiments/E4/`): sel 6–8 (augmentasi online GPU `RandomResizedCrop`, flip H/V, `ColorJitter`; varian geo+warna & geo saja) | | Muhammad Fajri Firdaus (E4) |
| Gabungan komponen terbaik untuk kelas lemah & akurasi keseluruhan | Kombinasi weighted CE (E1 $p=1,0$) + augmentasi online (E4 geo+warna) | 11–12, 19 | E5 (`notebooks/experiments/E5/`): sel 6–9 (weighted CE $p=1,0$ + augmentasi online geo+warna) | | Tim NeuroTom (E5) |
| Varian model (MobileViT-v2-200 sebagai pembanding) | Tabel 5: 95,91% | 11 | tidak dikerjakan | | |

Kategori eksperimen: E1 loss function, E2 hyperparameter, E3 sampling data, E4 augmentasi online, dan E5 gabungan (E1 $p=1,0$ + E4 geometri+warna). Rincian lengkap ada di `README.md` dan masing-masing `results/experiments/E{1..5}/README.md`:
- **E1 (loss function, `notebooks/experiments/E1/`):** sel 5b menghitung `w_c = (N / (K·n_c)) ** WEIGHT_POWER` dari data latih, sel 8 memakainya di `CrossEntropyLoss` latih (val/test CE biasa), serta pembanding E1c `FocalLoss(gamma=2)`. Hasil: `p=1,0` test **96,34%** (+0,36, macro-F1 95,66%), `p=0,5` test 95,44% (−0,54), focal test 95,98% (0,00); belum lolos ambang 0,5 poin.
- **E2 (hyperparameter, `notebooks/experiments/E2/`):** sel 2 mengatur `HP` (`AdamW`, `lr 3e-4 → 1e-6`, `wd 1e-2` khusus bobot ≥2D, warmup 3 ep) + early stopping (`val_acc`, patience 15, min epoch 25), sel 6 menampilkan jadwal LR, sel 8 menjalankan warmup + cosine per step & early stopping. Hasil: test **95,80%** (−0,18), macro-F1 95,18%, berhenti di epoch 41 (hemat 24,6% waktu); setara baseline, validasi lebih stabil (`std 0,29%`), overfitting hanya tertunda.
- **E3 (sampling data, `notebooks/experiments/E3/`):** sel 6–7 mengganti `shuffle=True` dengan `WeightedRandomSampler` berbobot `1/n_c` (`replacement=True`, 38.920 sampel/epoch). Hasil: test **95,92%** (−0,06), macro-F1 **95,57%** (+0,19), best-val epoch 12; Smut (+2,04) & Pokkah Boeng (+1,70) naik, tetapi Banded Chlorosis turun (−0,83).
- **E4 (augmentasi online, `notebooks/experiments/E4/`):** sel 6–8 menambah augmentasi online GPU (`RandomResizedCrop` 0,7–1,0, flip H/V, `ColorJitter`); tiga varian quick (8 ep), lalu geo+warna dan geo saja dijalankan penuh 55 epoch. Hasil: geo+warna test **96,46%** (+0,48, macro-F1 95,68%), geo saja test **96,40%** (+0,42, ep terakhir 97,06%); keduanya menekan overfitting jelas (rasio val/train loss 3,69× dan 3,07× vs 7,09×), namun belum lolos ambang 0,5 poin dan Banded Chlorosis turun ~5,5 poin di kedua varian.
- **E5 (gabungan E1 $p=1,0$ + E4 geo+warna, `notebooks/experiments/E5/`):** sel 6–9 menggabungkan dua komponen yang menaikkan akurasi test. Hasil: test **96,64%** (**+0,66 poin / +11 gambar**, lolos ambang 0,5 poin pada satu seed), macro-F1 **96,12%** (+0,73), rasio val/train loss 3,09×, gap train−val 0,96 poin.

### Lingkup 6: Protokol pengujian agar sebanding dengan paper

| Aturan | Isi | Hal. | Sel NB | `src/` | PIC |
|---|---|---|---|---|---|
| Test tidak pernah dilatih atau diaugmentasi | Cegah kebocoran data | 7, 8 | 5 | | |
| Ablasi dievaluasi di validation, bukan test | Cegah kebocoran | 12 | - | | |
| Target dan status | 96,45%, ambang 91,63% | 11 | 2 (`PAPER_ACC`), 9 | | |
| Seed | Tidak disebut di paper, baseline pakai `SEED = 42` | - | 2 | | |
| Lingkungan | Paper: laptop CPU i7-8550U, Python 3.9.15. Kita: GPU Colab T4 (kecepatan beda, hasil tidak harus identik) | 10 | 1 | | |

## 3. Bagian paper di luar baseline (referensi untuk laporan dan Q&A)

| Bagian | Isi singkat | Hal. | Dikerjakan? |
|---|---|---|---|
| Ablasi (S2.1 sampai S2.5, Tabel S1 sampai S6) | Kontribusi: transfer learning +6,17 poin, integrasi dataset +2,27, rotasi +1,52, skema LR dua fase +0,69, equalisasi histogram +0,56, resolusi 256 +0,39, noise +0,17, filter varians +0,12. Akurasi validasi optimal 98,57%. Tabel rinci ada di Supplementary | 12, 14 | tidak |
| LODO (Tabel 7) | 3 kelas bersama (Brown Rust, Yellow Leaf, Healthy), Early Stopping patience 10. Hasil: D1 40,87%, D2 67,74%, D3 74,82% | 14, 15 | tidak |
| Grad-CAM (Tabel 8, Gambar 7) | Atensi model pada lesi yang relevan, analisis 3 sampel salah klasifikasi | 15, 16, 17 | tidak |
| t-SNE dan UMAP (Gambar 8) | Klaster per kelas | 16, 17, 18 | tidak |
| Efisiensi inferensi (CPU) | Ukuran model 16,90 MB, memori puncak 808,84 MB, latensi 89,78 ms/gambar | 19 | tidak |

## 4. Asumsi dan ketidaksesuaian yang perlu dicatat di laporan

Dari notebook baseline dan hasil membaca paper:

1. **Parameter augmentasi, seed split, dan 110 gambar Pokkah Boeng yang dibuang tidak tertulis lengkap di paper.** Notebook memakai parameter dari repo penulis dan membuang 110 file pertama menurut urutan nama (sel 4 dan 5).
2. **Pemetaan D3 disimpulkan dari angka Tabel 3, bukan dari teks.** Mosaic menjadi Viral Disease (462) dan RedRot menjadi Brown Spot (518) (sel 4).
3. **Paper tidak konsisten soal jumlah gambar.** Teks (hal. 6) menyebut D2 = 3.358 dan D3 = 2.569 gambar, sedangkan Tabel 3 (hal. 7) memuat 1.961 dan 2.521 setelah penyaringan. Notebook mencocokkan Tabel 3.
4. **Jumlah test set.** Paper melaporkan 1.663 gambar (Tabel 6). Notebook menghasilkan 1.668 (15% dari 11.120, stratified). Selisih 5 gambar.
5. **Resize.** Paper menulis resize dilakukan on-the-fly lewat `transforms.Resize` (hal. 7). Notebook melakukan resize offline dengan `cv2.resize` mengikuti repo penulis.
6. **Pemilihan model.** Paper menyimpan state akhir setelah epoch ke-55 (hal. 9). Notebook memilih checkpoint terbaik berdasarkan validasi dan juga melaporkan epoch terakhir (sel 9), jadi bisa dibandingkan keduanya.
7. **Loss di Gambar 5 paper bernilai sekitar 500** karena memakai jumlah kumulatif antar batch (hal. 10). Notebook melaporkan rata-rata per sampel, jadi skalanya tidak bisa dibandingkan langsung.
8. **AMP (mixed precision) dan GPU** dipakai di notebook, sedangkan paper memakai CPU. Hal ini bisa menimbulkan selisih kecil.

## 5. Hasil baseline vs paper

Sumber: output notebook (sel 9) dan `results/baseline/hasil_full_seed42.json`. Run `MODE = "full"`, seed 42, 55 epoch (50 + 5), GPU Colab T4, sekitar 3,6 jam (±233 dtk/epoch).

| Metrik | Paper | Baseline kami (best-val, epoch 25) | Baseline (epoch 55) | Capaian (best-val) | Status |
|---|---|---|---|---|---|
| Akurasi test | 96,45% | **95,98%** | 95,50% | **99,52%** | **Tercapai** (ambang 91,63%) |
| Macro-F1 | 96,15% | 95,38% | 94,53% | 99,2% | - |
| Weighted-F1 | 96,46% | 95,98% | 95,50% | 99,5% | - |
| Macro precision | 95,88% | 94,86% | - | - | - |
| Macro recall | 96,52% | 96,08% | - | - | - |

Jumlah data: train 38.920 (7.784 asli + 31.136 augmentasi), val 1.668, test 1.668.

Per kelas (test, best-val), dibanding Tabel 6 paper (F1):

| Kelas | F1 kami | F1 paper | Catatan |
|---|---|---|---|
| Banded Chlorosis | 87,42 | 83,78 | kami lebih tinggi, tetap kelas terlemah |
| Smut | 89,80 | 96,84 | selisih terbesar (-7,0), precision 86,27% |
| Viral Disease | 90,74 | 93,21 | recall 86,98% |
| Brown Rust | 94,33 | 95,09 | recall 91,04% |
| Pokkah Boeng | 96,55 | 100 | precision 93,33% (28 sampel) |
| Healthy | 96,52 | 99,29 | |
| Yellow Leaf | 97,32 | 96,73 | |
| Brown Spot | 97,77 | 98,07 | |
| Dried leaf | 98,76 | 95,58 | |
| Grassy shoot | 100 | 99,03 | |
| Sett Rot | 100 | 100 | |

### Penjelasan selisih (-0,47 poin dari paper)

Perlu diverifikasi tim, ini dugaan dari data yang ada:

1. **Seed dan split berbeda.** Paper tidak menyebut seed. Test set kami 1.668, paper 1.663. Dengan test sekecil ini, 1 gambar = 0,06 poin, jadi selisih 0,47 poin setara sekitar 8 gambar.
2. **Smut dan Pokkah Boeng paling jauh dari paper.** Kemungkinan terkait 110 gambar Pokkah Boeng yang dibuang: paper tidak merinci gambar mana, kami membuang 110 file pertama menurut urutan nama (sel 4). Pokkah Boeng dan Smut punya sedikit sampel (28 dan 47 di test), sehingga F1 sangat sensitif.
3. **Satu seed saja.** Val acc berfluktuasi 95,1% sampai 96,7% antar epoch, jadi satu run belum menunjukkan variasi. Menjalankan seed lain (1, 2, 3) akan memberi rentang yang adil.
4. **Perbedaan teknis lain** (poin 5 sampai 8 di bagian 4): resize offline, pemilihan checkpoint, AMP, dan GPU vs CPU.
5. **Epoch terbaik adalah epoch 25 (val 96,70%),** bukan akhir. Fase LR 1e-4 tidak menaikkan akurasi test (95,50% di epoch 55). Ini berbeda dengan klaim paper bahwa fine-tuning fase 2 menyempurnakan model (hal. 10).


