# Hasil Eksperimen E1 — Loss Function (Weighted Cross-Entropy)

- **PIC:** Muhammad Fadhilah Akbar (123140003)
- **Notebook:**
  - [E1_loss_function_wce_p1.0_mobilevit_colab.ipynb](../../../notebooks/experiments/E1/E1_loss_function_wce_p1.0_mobilevit_colab.ipynb) (bobot penuh, `WEIGHT_POWER = 1.0`, run utama)
  - [E1_loss_function_wce_p0.5_mobilevit_colab.ipynb](../../../notebooks/experiments/E1/E1_loss_function_wce_p0.5_mobilevit_colab.ipynb) (bobot lebih lunak, `WEIGHT_POWER = 0.5`, pembanding)
- **Perubahan terhadap baseline:** `CrossEntropyLoss()` menjadi `CrossEntropyLoss(weight=w)` dengan `w_c = (N / (K * n_c)) ** WEIGHT_POWER` (`N` jumlah gambar latih, `K = 11` kelas, `n_c` jumlah gambar latih kelas c). Bobot dihitung hanya dari data latih. Loss validasi dan test tetap `CrossEntropyLoss()` tanpa bobot agar sebanding dengan baseline. Dua run: `WEIGHT_POWER = 1.0` (rumus penuh) dan `0.5` (akar dari rumus itu).
- **Yang dikunci sama dengan baseline:** `SEED = 42`, split stratified 70/15/15 (38.920 / 1.668 / 1.668), `mobilevitv2_100.cvnets_in1k`, input 256×256, Adam `1e-3 -> 1e-4` (50 + 5 epoch), batch 16, 4 augmentasi offline, tanpa sampler khusus, tanpa augmentasi online. Pemilihan checkpoint tetap dari akurasi validasi.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_E1_wce_p1.0_full_seed42.json`, `hasil_E1_wce_p0.5_full_seed42.json` | Ringkasan hasil, bobot kelas, perbandingan per kelas, dan riwayat 55 epoch |
| `history_E1_wce_p1.0_full_seed42.csv`, `history_E1_wce_p0.5_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss dan acc, detik) |
| `classification_report_E1_wce_p1.0_full_seed42.txt`, `classification_report_E1_wce_p0.5_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `../../figures/E1/E1_wce_p1.0_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix (p1.0) |
| `../../figures/E1/E1_wce_p0.5_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix (p0.5) |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive (`sugarcane_mobilevit/ckpt_E1_weighted_CE_p1.0_full_seed42/` dan `..._p0.5_...`) dan tidak di-commit (`.gitignore`).

## Alasan dan Hipotesis

- **Masalah yang dibidik:** kelas terbesar (Brown Spot 2.240, Yellow Leaf 2.222) sekitar 12 kali kelas terkecil (Pokkah Boeng 187; Tabel 3 hal. 7). Paper mengakui belum menangani ketimpangan ini dan menyebut weighted loss sebagai pekerjaan lanjutan (hal. 19). Augmentasi offline diterapkan merata ke semua gambar latih, sehingga rasio antar kelas tidak berubah.
- **Hipotesis (p1.0):** recall kelas jarang naik dan macro-F1 naik lebih besar daripada akurasi.
- **Hipotesis (p0.5):** efek samping bobot penuh (precision Banded Chlorosis turun) berkurang tanpa kehilangan seluruh manfaat di kelas jarang.
- **Risiko yang ditulis sejak awal:** Smut dan Pokkah Boeng di baseline bermasalah di precision, bukan recall; Viral Disease dan Brown Rust adalah kelas besar berbobot di bawah 1.

Bobot kelas yang dipakai (dari data latih):

| Kelas | Bobot p1.0 | Bobot p0.5 |
|---|---:|---:|
| Pokkah Boeng | 5,40 | 2,32 |
| Smut | 3,20 | 1,79 |
| Grassy shoot | 2,92 | 1,71 |
| Banded Chlorosis | 2,15 | 1,47 |
| Sett Rot | 1,55 | 1,25 |
| Dried leaf | 1,24 | 1,11 |
| Viral Disease | 0,90 | 0,95 |
| Brown Rust | 0,76 | 0,87 |
| Healthy | 0,72 | 0,85 |
| Yellow Leaf | 0,45 | 0,67 |
| Brown Spot | 0,45 | 0,67 |

Rasio bobot terbesar/terkecil: ±12× (p1.0) dan ±3,5× (p0.5).

## Ringkasan Hasil (Baseline vs E1 p1.0 vs E1 p0.5 vs Paper)

| Metrik | Baseline (seed 42) | E1 p1.0 | E1 p0.5 | Target Paper |
|---|---:|---:|---:|---:|
| **Akurasi test (best-val)** | 95,98% (1.601/1.668) | **96,34%** (+0,36 poin) | **95,44%** (−0,54 poin) | 96,45% |
| **Akurasi test (epoch terakhir)** | 95,50% | 95,68% | 95,50% | — |
| **Macro-F1 (best-val)** | 95,38% | 95,66% (+0,27) | 94,94% (−0,44) | 96,15% |
| **Weighted-F1 (best-val)** | 95,98% | 96,41% | 95,49% | 96,46% |
| **Macro-F1 (epoch terakhir)** | 94,53% | 94,48% | 94,47% | — |
| **Jumlah salah prediksi test** | 67 | 61 | 76 | — |
| **Capaian vs Paper** | 99,52% (Tercapai) | 99,89% (Tercapai) | 98,96% (Tercapai) | 100% |
| **Best epoch / val acc puncak** | 25 / 96,70% | 10 / 96,64% | 26 / 96,76% | — |
| **Waktu GPU T4** | 213,6 menit | ±210 menit | ±220 menit | — |

Selisih p1.0 terhadap baseline (+0,36 poin, ±6 gambar) dan p0.5 terhadap baseline (−0,54 poin, ±9 gambar) tidak dapat diklaim sebagai perbaikan atau penurunan karena baru satu seed. Selisih p0.5 terhadap p1.0 adalah −0,90 poin (±15 gambar).

## Perbandingan F1 Per Kelas (Test Set, Best-Val)

| Kelas | Support | F1 Baseline | F1 p1.0 | Selisih | F1 p0.5 | Selisih | Precision (base → p1.0 → p0.5) | Recall (base → p1.0 → p0.5) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Banded Chlorosis | 71 | 87,42 | 85,03 | −2,39 | 85,19 | −2,23 | 82,50 → 73,96 → 75,82 | 92,96 → 100,00 → 97,18 |
| Smut | 47 | 89,80 | 90,72 | +0,92 | 90,72 | +0,92 | 86,27 → 88,00 → 88,00 | 93,62 → 93,62 → 93,62 |
| Viral Disease | 169 | 90,74 | 91,02 | +0,28 | 90,85 | +0,11 | 94,84 → 95,45 → 93,71 | 86,98 → 86,98 → 88,17 |
| Brown Rust | 201 | 94,33 | 94,63 | +0,30 | 93,54 | −0,79 | 97,86 → 97,37 → 97,31 | 91,04 → 92,04 → 90,05 |
| Healthy | 211 | 96,52 | 97,22 | +0,70 | 96,04 | −0,48 | 94,55 → 95,02 → 94,50 | 98,58 → 99,53 → 97,63 |
| Pokkah Boeng | 28 | 96,55 | 98,25 | +1,70 | 96,55 | 0,00 | 93,33 → 96,55 → 93,33 | 100,00 → 100,00 → 100,00 |
| Yellow Leaf | 333 | 97,32 | 98,34 | +1,02 | 97,13 | −0,19 | 96,46 → 99,09 → 97,58 | 98,20 → 97,60 → 96,70 |
| Brown Spot | 336 | 97,77 | 98,34 | +0,57 | 96,99 | −0,78 | 97,63 → 100,00 → 98,17 | 97,92 → 96,73 → 95,83 |
| Dried leaf | 122 | 98,76 | 99,19 | +0,43 | 98,37 | −0,39 | 100,00 → 98,39 → 97,58 | 97,54 → 100,00 → 99,18 |
| Grassy shoot | 52 | 100,00 | 100,00 | 0,00 | 100,00 | 0,00 | 100,00 → 100,00 → 100,00 | 100,00 → 100,00 → 100,00 |
| Sett Rot | 98 | 100,00 | 99,49 | −0,51 | 98,99 | −1,01 | 100,00 → 98,99 → 98,00 | 100,00 → 100,00 → 100,00 |

## Analisis Temuan E1

1. **Bobot penuh (p1.0) tidak memberi perbaikan yang dapat diklaim.** Akurasi +0,36 poin dan macro-F1 +0,27 poin berada di bawah ambang 0,5 poin. Hipotesis hanya sebagian sesuai: recall kelas jarang tidak naik karena sudah tinggi di baseline (Smut 93,62, Pokkah Boeng dan Grassy shoot 100), dan macro-F1 naik lebih kecil daripada akurasi, bukan lebih besar seperti dugaan.
2. **Kenaikan di kelas jarang kecil dan rapuh.** F1 Pokkah Boeng +1,70 dan Smut +0,92 pada p1.0 hanya berasal dari selisih satu gambar salah tebak (Pokkah Boeng 2 menjadi 1; Smut 7 menjadi 6), sehingga tidak boleh dibaca sebagai bukti kuat. Kekhawatiran precision Smut dan Pokkah Boeng turun tidak terjadi.
3. **Efek samping di Banded Chlorosis.** Pada p1.0 recall naik dari 92,96% ke 100% (71 dari 71 benar) tetapi precision turun dari 82,50% ke 73,96% (F1 −2,39). Sebanyak 25 gambar kelas lain ditebak sebagai Banded Chlorosis (13 Brown Rust, 7 Brown Spot, 4 Viral Disease, 1 Yellow Leaf); di baseline hanya 14. Dugaan: bobot 2,15 membuat model lebih berani menebak kelas ini, sedangkan Brown Rust dan Brown Spot berbobot kecil sehingga kesalahan pada keduanya dihukum ringan.
4. **Bobot lebih lunak (p0.5) tidak mengurangi efek samping itu.** Precision Banded Chlorosis hanya naik ke 75,82% (22 gambar kelas lain salah masuk: 10 Brown Rust, 7 Brown Spot, 4 Viral Disease, 1 Yellow Leaf; pola sumber sama dengan p1.0), F1 85,19 (vs 85,03 pada p1.0). Dugaan: kebingungan ini lebih terkait kemiripan visual antar kelas (paper hal. 11) daripada besar bobot. Ini dugaan dari pola angka dan belum diuji.
5. **p0.5 kehilangan sebagian keuntungan p1.0.** F1 Pokkah Boeng kembali ke 96,55 (p1.0: 98,25); F1 Smut tetap 90,72; hampir semua kelas besar turun 1 sampai 1,4 poin F1 dibanding p1.0 (Brown Spot −1,35, Yellow Leaf −1,21, Healthy −1,18, Brown Rust −1,09). Akurasi p0.5 turun 0,54 poin dari baseline, tetapi pada epoch terakhir akurasinya sama persis dengan baseline (95,50%), sehingga selisih di checkpoint terbaik kemungkinan dipengaruhi pemilihan checkpoint dan variasi acak.
6. **Viral Disease tetap kelas terlemah** pada kedua pengaturan (recall 86,98% pada p1.0, 88,17% pada p0.5). Gambar yang salah ditebak terbanyak masuk ke Healthy (8 pada p1.0, 7 pada p0.5), lalu Smut (6), Banded Chlorosis (4), dan Brown Rust (4 atau 2). Weighted CE tidak menyelesaikannya; masalahnya kemungkinan bukan jumlah data.
7. **Pola serupa di eksperimen lain.** Banded Chlorosis turun F1 dengan recall naik dan precision turun juga terjadi di E2 dan E3 (lihat README masing-masing), sehingga penyebabnya kemungkinan melekat pada kemiripan kelas, bukan pada loss.

**Kesimpulan.** Weighted CE (p1.0 maupun p0.5) tidak memberi perbaikan yang dapat diklaim pada satu seed; dampaknya lebih berupa pergeseran precision dan recall antar kelas. Laporan sebaiknya memuat ketiga hasil (baseline, p1.0, p0.5) apa adanya.

**Keterbatasan.** Satu seed (42), checkpoint dipilih dari validasi, dan test set 1.668 gambar dengan kelas terkecil 28 gambar (Pokkah Boeng), sehingga satu prediksi berubah setara ±3,6 poin F1 kelas itu. Selisih F1 per kelas di bawah sekitar 4 poin untuk kelas kecil tidak dapat dibedakan dari derau.

**Menjalankan ulang.** Buka notebook di Google Colab dengan GPU T4 dan jalankan semua sel dari atas ke bawah (`MODE = "full"`, ±3,6 jam). `MODE = "quick"` hanya untuk cek pipeline. Ubah `WEIGHT_POWER` di sel konfigurasi untuk nilai pangkat lain; folder hasil otomatis memuat nilainya.
