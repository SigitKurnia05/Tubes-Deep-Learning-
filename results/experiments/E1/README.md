# Hasil Eksperimen E1 — Loss Function (Weighted Cross-Entropy dan Focal Loss)

- **PIC:** Muhammad Fadhilah Akbar (123140003)
- **Notebook:**
  - [E1_loss_function_wce_p1.0_mobilevit_colab.ipynb](../../../notebooks/experiments/E1/E1_loss_function_wce_p1.0_mobilevit_colab.ipynb) (bobot penuh, `WEIGHT_POWER = 1.0`, run utama)
  - [E1_loss_function_wce_p0.5_mobilevit_colab.ipynb](../../../notebooks/experiments/E1/E1_loss_function_wce_p0.5_mobilevit_colab.ipynb) (bobot lebih lunak, `WEIGHT_POWER = 0.5`, pembanding)
  - [E1_loss_function_focal_g2.0_mobilevit_colab.ipynb](../../../notebooks/experiments/E1/E1_loss_function_focal_g2.0_mobilevit_colab.ipynb) (focal loss `FOCAL_GAMMA = 2.0`, tanpa alpha, pembanding)
- **Perubahan terhadap baseline:** `CrossEntropyLoss()` menjadi `CrossEntropyLoss(weight=w)` dengan `w_c = (N / (K * n_c)) ** WEIGHT_POWER` (`N` jumlah gambar latih, `K = 11` kelas, `n_c` jumlah gambar latih kelas c). Bobot dihitung hanya dari data latih. Loss validasi dan test tetap `CrossEntropyLoss()` tanpa bobot agar sebanding dengan baseline. Dua run: `WEIGHT_POWER = 1.0` (rumus penuh) dan `0.5` (akar dari rumus itu).
- **Perubahan tambahan (E1c, focal loss):** `CrossEntropyLoss()` menjadi `FocalLoss(gamma=2.0)`, yaitu `-(1 - p_t)^gamma * log(p_t)` dirata-rata per batch, tanpa alpha (bobot kelas), sehingga gambar yang sudah ditebak benar dengan yakin hampir tidak berkontribusi. Dengan `gamma = 0` hasilnya sama dengan CE biasa (diuji otomatis di notebook). Loss val/test tetap CE biasa agar sebanding; loss latih focal jauh lebih kecil dan tidak sebanding dengan baseline.
- **Yang dikunci sama dengan baseline:** `SEED = 42`, split stratified 70/15/15 (38.920 / 1.668 / 1.668), `mobilevitv2_100.cvnets_in1k`, input 256×256, Adam `1e-3 -> 1e-4` (50 + 5 epoch), batch 16, 4 augmentasi offline, tanpa sampler khusus, tanpa augmentasi online. Pemilihan checkpoint tetap dari akurasi validasi.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_E1_wce_p1.0_full_seed42.json`, `hasil_E1_wce_p0.5_full_seed42.json` | Ringkasan hasil, bobot kelas, perbandingan per kelas, dan riwayat 55 epoch |
| `history_E1_wce_p1.0_full_seed42.csv`, `history_E1_wce_p0.5_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss dan acc, detik) |
| `classification_report_E1_wce_p1.0_full_seed42.txt`, `classification_report_E1_wce_p0.5_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `../../figures/E1/E1_wce_p1.0_kurva_dan_confusion_matrix.png`, `E1_wce_p1.0_vs_baseline_kurva.png` | Kurva latih, confusion matrix, dan overlay melawan baseline (p1.0) |
| `../../figures/E1/E1_wce_p0.5_kurva_dan_confusion_matrix.png`, `E1_wce_p0.5_vs_baseline_kurva.png` | Kurva latih, confusion matrix, dan overlay melawan baseline (p0.5) |
| `hasil_E1_focal_g2.0_full_seed42.json`, `history_E1_focal_g2.0_full_seed42.csv`, `classification_report_E1_focal_g2.0_full_seed42.txt` | Ringkasan hasil (tanpa bobot kelas), riwayat latih, dan laporan per kelas untuk focal loss |
| `../../figures/E1/E1_focal_g2.0_kurva_dan_confusion_matrix.png`, `E1_focal_g2.0_vs_baseline_kurva.png` | Kurva latih, confusion matrix, dan overlay melawan baseline (focal) |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive (`sugarcane_mobilevit/ckpt_E1_weighted_CE_p1.0_full_seed42/`, `..._p0.5_...`, dan `ckpt_E1c_focal_loss_g2.0_full_seed42/`) dan tidak di-commit (`.gitignore`).

## Alasan dan Hipotesis

- **Masalah yang dibidik:** kelas terbesar (Brown Spot 2.240, Yellow Leaf 2.222) sekitar 12 kali kelas terkecil (Pokkah Boeng 187; Tabel 3 hal. 7). Paper mengakui belum menangani ketimpangan ini dan menyebut weighted loss sebagai pekerjaan lanjutan (hal. 19). Augmentasi offline diterapkan merata ke semua gambar latih, sehingga rasio antar kelas tidak berubah.
- **Hipotesis (p1.0):** recall kelas jarang naik dan macro-F1 naik lebih besar daripada akurasi.
- **Hipotesis (p0.5):** efek samping bobot penuh (precision Banded Chlorosis turun) berkurang tanpa kehilangan seluruh manfaat di kelas jarang.
- **Hipotesis (focal, gamma 2):** setelah E1, kesalahan terbesar ternyata kebingungan antar kelas yang mirip, bukan kelas jarang; focal loss memfokuskan gradien pada gambar sulit sehingga precision Banded Chlorosis dan recall Viral Disease membaik dan overfit tertunda. Paper hal. 19 menyebut focal loss sebagai pekerjaan lanjutan.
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

## Ringkasan Hasil (Baseline vs E1 p1.0 vs E1 p0.5 vs E1c Focal vs Paper)

| Metrik | Baseline (seed 42) | E1 p1.0 | E1 p0.5 | E1c Focal (gamma 2) | Target Paper |
|---|---:|---:|---:|---:|---:|
| **Akurasi test (best-val)** | 95,98% (1.601/1.668) | **96,34%** (+0,36 poin) | **95,44%** (−0,54 poin) | **95,98%** (0,00 poin) | 96,45% |
| **Akurasi test (epoch terakhir)** | 95,50% | 95,68% | 95,50% | 95,44% | — |
| **Macro-F1 (best-val)** | 95,38% | 95,66% (+0,27) | 94,94% (−0,44) | 95,18% (−0,20) | 96,15% |
| **Weighted-F1 (best-val)** | 95,98% | 96,41% | 95,49% | 96,03% | 96,46% |
| **Macro-F1 (epoch terakhir)** | 94,53% | 94,48% | 94,47% | 94,34% | — |
| **Jumlah salah prediksi test** | 67 | 61 | 76 | 67 | — |
| **Capaian vs Paper** | 99,52% (Tercapai) | 99,89% (Tercapai) | 98,96% (Tercapai) | 99,52% (Tercapai) | 100% |
| **Best epoch / val acc puncak** | 25 / 96,70% | 10 / 96,64% | 26 / 96,76% | 14 / 96,64% | — |
| **Waktu GPU T4** | 213,6 menit | ±210 menit | ±220 menit | ±220 menit | — |

Selisih p1.0 terhadap baseline (+0,36 poin, ±6 gambar), p0.5 (−0,54 poin, ±9 gambar), dan focal (0,00 poin) tidak dapat diklaim sebagai perbaikan atau penurunan karena baru satu seed. Selisih antar varian: focal terhadap p1.0 −0,36 poin (±6 gambar), focal terhadap p0.5 +0,54 poin (±9 gambar).

## Perbandingan F1 Per Kelas (Test Set, Best-Val)

Kolom precision dan recall berurutan: baseline → p1.0 → p0.5 → focal. Selisih adalah focal dikurangi baseline.

| Kelas | Support | F1 Baseline | F1 p1.0 | F1 p0.5 | F1 Focal | Selisih focal | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Banded Chlorosis | 71 | 87,42 | 85,03 | 85,19 | 85,53 | −1,89 | 82,50 → 73,96 → 75,82 → 77,27 | 92,96 → 100,00 → 97,18 → 95,77 |
| Smut | 47 | 89,80 | 90,72 | 90,72 | 91,67 | +1,87 | 86,27 → 88,00 → 88,00 → 89,80 | 93,62 → 93,62 → 93,62 → 93,62 |
| Viral Disease | 169 | 90,74 | 91,02 | 90,85 | 91,07 | +0,33 | 94,84 → 95,45 → 93,71 → 91,62 | 86,98 → 86,98 → 88,17 → 90,53 |
| Brown Rust | 201 | 94,33 | 94,63 | 93,54 | 94,60 | +0,27 | 97,86 → 97,37 → 97,31 → 97,87 | 91,04 → 92,04 → 90,05 → 91,54 |
| Healthy | 211 | 96,52 | 97,22 | 96,04 | 97,37 | +0,85 | 94,55 → 95,02 → 94,50 → 98,08 | 98,58 → 99,53 → 97,63 → 96,68 |
| Pokkah Boeng | 28 | 96,55 | 98,25 | 96,55 | 94,74 | −1,81 | 93,33 → 96,55 → 93,33 → 93,10 | 100,00 → 100,00 → 100,00 → 96,43 |
| Yellow Leaf | 333 | 97,32 | 98,34 | 97,13 | 97,58 | +0,26 | 96,46 → 99,09 → 97,58 → 98,18 | 98,20 → 97,60 → 96,70 → 97,00 |
| Brown Spot | 336 | 97,77 | 98,34 | 96,99 | 97,61 | −0,16 | 97,63 → 100,00 → 98,17 → 97,90 | 97,92 → 96,73 → 95,83 → 97,32 |
| Dried leaf | 122 | 98,76 | 99,19 | 98,37 | 98,78 | +0,02 | 100,00 → 98,39 → 97,58 → 98,37 | 97,54 → 100,00 → 99,18 → 99,18 |
| Grassy shoot | 52 | 100,00 | 100,00 | 100,00 | 99,05 | −0,95 | 100,00 → 100,00 → 100,00 → 98,11 | 100,00 → 100,00 → 100,00 → 100,00 |
| Sett Rot | 98 | 100,00 | 99,49 | 98,99 | 98,99 | −1,01 | 100,00 → 98,99 → 98,00 → 98,00 | 100,00 → 100,00 → 100,00 → 100,00 |

## Analisis Temuan E1

1. **Bobot penuh (p1.0) tidak memberi perbaikan yang dapat diklaim.** Akurasi +0,36 poin dan macro-F1 +0,27 poin berada di bawah ambang 0,5 poin. Hipotesis hanya sebagian sesuai: recall kelas jarang tidak naik karena sudah tinggi di baseline (Smut 93,62, Pokkah Boeng dan Grassy shoot 100), dan macro-F1 naik lebih kecil daripada akurasi, bukan lebih besar seperti dugaan.
2. **Kenaikan di kelas jarang kecil dan rapuh.** F1 Pokkah Boeng +1,70 dan Smut +0,92 pada p1.0 hanya berasal dari selisih satu gambar salah tebak (Pokkah Boeng 2 menjadi 1; Smut 7 menjadi 6), sehingga tidak boleh dibaca sebagai bukti kuat. Kekhawatiran precision Smut dan Pokkah Boeng turun tidak terjadi.
3. **Efek samping di Banded Chlorosis.** Pada p1.0 recall naik dari 92,96% ke 100% (71 dari 71 benar) tetapi precision turun dari 82,50% ke 73,96% (F1 −2,39). Sebanyak 25 gambar kelas lain ditebak sebagai Banded Chlorosis (13 Brown Rust, 7 Brown Spot, 4 Viral Disease, 1 Yellow Leaf); di baseline hanya 14. Dugaan: bobot 2,15 membuat model lebih berani menebak kelas ini, sedangkan Brown Rust dan Brown Spot berbobot kecil sehingga kesalahan pada keduanya dihukum ringan.
4. **Bobot lebih lunak (p0.5) tidak mengurangi efek samping itu.** Precision Banded Chlorosis hanya naik ke 75,82% (22 gambar kelas lain salah masuk: 10 Brown Rust, 7 Brown Spot, 4 Viral Disease, 1 Yellow Leaf; pola sumber sama dengan p1.0), F1 85,19 (vs 85,03 pada p1.0). Dugaan: kebingungan ini lebih terkait kemiripan visual antar kelas (paper hal. 11) daripada besar bobot. Ini dugaan dari pola angka dan belum diuji.
5. **p0.5 kehilangan sebagian keuntungan p1.0.** F1 Pokkah Boeng kembali ke 96,55 (p1.0: 98,25); F1 Smut tetap 90,72; hampir semua kelas besar turun 1 sampai 1,4 poin F1 dibanding p1.0 (Brown Spot −1,35, Yellow Leaf −1,21, Healthy −1,18, Brown Rust −1,09). Akurasi p0.5 turun 0,54 poin dari baseline, tetapi pada epoch terakhir akurasinya sama persis dengan baseline (95,50%), sehingga selisih di checkpoint terbaik kemungkinan dipengaruhi pemilihan checkpoint dan variasi acak.
6. **Viral Disease tetap kelas terlemah** pada kedua pengaturan (recall 86,98% pada p1.0, 88,17% pada p0.5). Gambar yang salah ditebak terbanyak masuk ke Healthy (8 pada p1.0, 7 pada p0.5), lalu Smut (6), Banded Chlorosis (4), dan Brown Rust (4 atau 2). Weighted CE tidak menyelesaikannya; masalahnya kemungkinan bukan jumlah data.
7. **Pola serupa di eksperimen lain.** Banded Chlorosis turun F1 dengan recall naik dan precision turun juga terjadi di E2 dan E3 (lihat README masing-masing), sehingga penyebabnya kemungkinan melekat pada kemiripan kelas, bukan pada loss.

8. **Focal loss (gamma 2, tanpa alpha) menghasilkan akurasi yang sama dengan baseline.** Akurasi 95,98% identik (1.601/1.668 benar, 67 salah di keduanya), macro-F1 −0,20 poin. Kurva validasi memang lebih datar: val loss (CE biasa) minimum 0,0913 pada epoch 51 dan berakhir 0,0949, sedangkan baseline minimum 0,0974 pada epoch 4 lalu naik ke 0,147. Akurasi test tidak ikut naik.
9. **Kesalahan berpindah antar kelas, tidak berkurang.** Recall Viral Disease naik dari 86,98% ke 90,53% (+6 gambar), perubahan per kelas terbesar di seluruh varian E1, tetapi precision-nya turun dari 94,84% ke 91,62% (F1 +0,33). F1 Smut +1,87 hanya selisih 2 gambar. Banded Chlorosis tetap turun (F1 85,53, −1,89; precision 77,27%): 20 gambar kelas lain ditebak sebagai kelas ini (11 Brown Rust, 4 Brown Spot, 4 Viral Disease, 1 Yellow Leaf), lebih sedikit dari p1.0 (25) dan p0.5 (22) tetapi lebih banyak dari baseline (14). F1 Pokkah Boeng −1,81 berasal dari satu gambar (28 menjadi 27 benar). Healthy: gambar yang salah masuk turun dari 12 menjadi 4, tetapi benar turun dari 208 menjadi 204.
10. **Pola Banded Chlorosis konsisten di ketiga varian loss.** F1 turun di weighted CE p1.0 (−2,39), p0.5 (−2,23), dan focal (−1,89) dengan pola yang sama (recall naik, precision turun karena Brown Rust dan Brown Spot ditebak sebagai Banded Chlorosis). Pola yang sama muncul tanpa memandang bentuk loss, sehingga dugaan kami penyebabnya kemiripan visual antar kelas, bukan fungsi loss. Ini dugaan dari pola angka dan belum diuji.

**Kesimpulan.** Dari empat pengaturan loss (CE biasa, weighted CE p1.0 dan p0.5, focal gamma 2), tidak ada yang memberi perbaikan akurasi atau macro-F1 yang dapat diklaim pada satu seed. Weighted CE dan focal loss lebih berupa memindahkan kesalahan antar kelas daripada mengurangi total kesalahan, dan hasil Banded Chlorosis yang konsisten di ketiganya mendukung dugaan bahwa batas kinerja saat ini dipengaruhi kemiripan antar kelas dan variasi data, bukan bentuk fungsi loss. Laporan sebaiknya memuat keempat hasil apa adanya, dan beberapa seed diperlukan untuk memastikan arah yang sebenarnya.

**Keterbatasan.** Satu seed (42), checkpoint dipilih dari validasi, dan test set 1.668 gambar dengan kelas terkecil 28 gambar (Pokkah Boeng), sehingga satu prediksi berubah setara ±3,6 poin F1 kelas itu. Selisih F1 per kelas di bawah sekitar 4 poin untuk kelas kecil tidak dapat dibedakan dari derau.

**Menjalankan ulang.** Buka notebook di Google Colab dengan GPU T4 dan jalankan semua sel dari atas ke bawah (`MODE = "full"`, ±3,6 jam). `MODE = "quick"` hanya untuk cek pipeline. Ubah `WEIGHT_POWER` (weighted CE) atau `FOCAL_GAMMA` (focal loss) di sel konfigurasi; folder hasil otomatis memuat nilainya.
