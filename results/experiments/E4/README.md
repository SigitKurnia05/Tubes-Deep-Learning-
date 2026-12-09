# Hasil Eksperimen E4 — Augmentasi Online

- **PIC:** Muhammad Fajri Firdaus (123140050)
- **Notebook:** `notebooks/experiments/E4/E4_augmentasi_online_mobilevit_colab_quick.ipynb` (`VARIANT = "all"`, `MODE = "quick"`, perbandingan tiga varian) dan `notebooks/experiments/E4/E4_augmentasi_online_mobilevit_colab_geo_color_full.ipynb` (`VARIANT = "E4_geo_color"`, `MODE = "full"`, 55 epoch, hasil utama). Keluaran sel tersimpan di notebook.
- **Perubahan terhadap baseline:** augmentasi online khusus data latih, ditambahkan di atas 4 augmentasi offline baseline (yang tetap dipakai):

| `VARIANT` | Transformasi online | Peran |
|---|---|---|
| `E4_geo_color` | `RandomResizedCrop(256, scale=(0.7, 1.0))`, flip horizontal p=0,5, flip vertikal p=0,5, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)` | Utama |
| `E4_geo` | crop + flip saja | Ablasi: kontribusi geometri |
| `E4_color` | ColorJitter saja | Ablasi: kontribusi warna |

- **Implementasi:** augmentasi dijalankan di GPU per gambar dalam batch (`GpuOnlineAug`, `aug_impl = gpu_v1`; rumus warna identik dengan `torchvision`, crop memakai `roi_align`). Versi awal di CPU worker butuh 524 dtk/epoch (baseline 233) karena Colab hanya punya 2 vCPU, sehingga diganti. Berkas hasil versi CPU itu sudah tidak ada di repositori.
- **Yang dikunci sama dengan baseline:** `SEED = 42` (sidik jari MD5 test set `7d580b6403d4` sama di ketiga run), split 70/15/15 (val dan test tanpa augmentasi), `mobilevitv2_100.cvnets_in1k`, normalisasi `[0,1]`, Adam `1e-3`, batch 16, `CrossEntropyLoss()`, urutan batch sama dengan baseline.
- **Pemilihan checkpoint:** akurasi validasi tertinggi. Varian untuk run penuh (`E4_geo_color`) dipilih dari akurasi validasi pada run quick, bukan dari test.

## Hasil Utama: run penuh `E4_geo_color` (55 epoch, seed 42)

Jadwal sama dengan baseline: 50 epoch LR `1e-3` lalu 5 epoch LR `1e-4`. Checkpoint terbaik dipilih dari akurasi validasi (epoch 33). Selisih = E4 dikurangi baseline, dalam poin persentase; 1 gambar = 0,06 poin.

| Metrik | Baseline | E4 geo+warna (full) | Selisih | Target Paper |
|---|---:|---:|---:|---:|
| Akurasi test (best-val) | 95,98% (1.601) | 96,46% (1.609) | **+0,48** (+8 gambar) | 96,45% |
| Akurasi test epoch terakhir (ep 55) | 95,50% | 96,52% | +1,02 | — |
| Macro-F1 (best-val) | 95,38% | 95,68% | +0,30 | 96,15% |
| Macro-F1 (epoch terakhir) | 94,53% | 95,47% | +0,94 | — |
| Weighted-F1 (best-val) | 95,98% | 96,43% | +0,45 | 96,46% |
| Akurasi val puncak (epoch) | 96,70% (25) | 97,48% (33) | +0,78 | — |
| `val_loss` minimum (epoch) | 0,0974 (4) | 0,0821 (16) | −0,0153 | — |
| Detik per epoch / total | 233 / 213,6 menit | 258 / 236,7 menit | +11% | — |

**Status capaian: TERCAPAI** (100,01% dari 96,45%, ambang 91,63%). Catatan: angka paper dihitung pada 1.663 gambar uji, angka kami pada 1.668, sehingga selisih +0,01 poin terhadap paper bukan keunggulan yang bermakna.

**Apakah lolos aturan tim (selisih ≥ 0,5 poin)?** Tidak: +0,48 poin berada tepat di bawah ambang, dan itu setara 8 gambar dari 1.668. Pada metrik yang terdaftar (akurasi test pada checkpoint terbaik menurut validasi, satu seed), E4 **tidak boleh diklaim sebagai perbaikan**. Selisih macro-F1 (+0,30) juga di bawah ambang.

Dua hal yang menguatkan arah positif tetapi tidak mengubah status di atas (keduanya pasca-hoc, satu seed):
- Akurasi test pada epoch terakhir 96,52% vs 95,50% (+1,02), di atas ambang. Epoch terakhir tidak dipilih memakai test maupun validasi, sehingga tidak terkena seleksi checkpoint.
- Akurasi validasi epoch 51 sampai 55 rata-rata 96,87% (baseline 96,24%, +0,64), dan kurva validasi E4 lebih tinggi selama pelatihan: 32 dari 55 epoch bernilai ≥ 96,5% (baseline 5 epoch). Puncak 97,48% di epoch 33 adalah satu epoch yang menonjol (epoch 32 dan 34: 96,82% dan 96,10%), jadi pemilihan checkpoint berdasarkan puncak itu sendiri berisiko terlalu optimistis; akurasi test pada checkpoint itu (96,46%) dan pada epoch terakhir (96,52%) hampir sama.

## Analisis

**1. Overfitting berkurang, sesuai hipotesis.** Pada epoch 55, rasio `val_loss`/`train_loss` 3,69x (baseline 7,09x) dan gap akurasi latih dikurangi val +1,26 poin (baseline +2,65). Hal yang sama pada epoch 50 (sebelum LR turun): rasio 1,87x vs 3,32x, gap +0,48 vs +2,04. `val_loss` E4 tetap rendah (0,098 sampai 0,109 pada epoch 50 sampai 55, baseline 0,128 sampai 0,149) dan tidak naik setelah epoch 16 seperti baseline sejak epoch 4. Simpangan baku populasi akurasi val epoch 10 sampai 50: 0,35 vs 0,41, hanya sedikit lebih stabil. Train loss akhir lebih tinggi (0,030 vs 0,021): model latih sedikit lebih sulit menghafal. Hasil quick (8 epoch) tidak bisa menjawab ini karena rasio baseline di epoch 8 baru 1,24x; run penuh bisa.

**2. Perubahan di test lebih kecil daripada perubahan di validasi.** Akurasi val naik 0,78 poin pada puncak dan 0,64 pada rata-rata epoch 51-55, tetapi test hanya +0,48 (best-val) dan +1,02 (epoch terakhir). Kenaikan di val pada puncak sebagian dipengaruhi seleksi epoch (ambil maksimum dari 55 epoch), sehingga lebih kecil kemungkinannya terbawa ke test.

**3. F1 kelas lemah (baseline → E4 full).**

| Kelas | F1 baseline | F1 E4 | Selisih | Precision | Recall | Gambar benar (dari n) | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 87,42 | 81,82 | **−5,60** | 82,50 → 88,52 | 92,96 → 76,06 | 66 → 54 (71) | 14 → 7 |
| Smut | 89,80 | 94,38 | +4,58 | 86,27 → 100,00 | 93,62 → 89,36 | 44 → 42 (47) | 7 → 0 |
| Viral Disease | 90,74 | 93,79 | +3,05 | 94,84 → 89,73 | 86,98 → 98,22 | 147 → 166 (169) | 8 → 19 |
| Brown Rust | 94,33 | 95,07 | +0,74 | 97,86 → 94,15 | 91,04 → 96,02 | 183 → 193 (201) | 4 → 12 |
| Pokkah Boeng | 96,55 | 96,55 | 0,00 | 93,33 | 100,00 | 28 (28) | 2 → 2 |

- **Hipotesis sebagian terbukti.** Smut, Viral Disease, dan Brown Rust naik; Pokkah Boeng tetap. Tetapi **Banded Chlorosis turun paling besar (−5,60)**, kebalikan dari hipotesis. Recall-nya jatuh dari 92,96% ke 76,06% (12 gambar benar hilang, 17 dari 71 gambar terlewat), meski precision naik. Tren ini sama di quick (−5,41, −2,86, −4,46 pada tiga varian), jadi bukan kebetulan satu run. Ini terjadi juga pada `E4_color` tanpa crop, sehingga tidak bisa dikaitkan ke crop saja. Penyebab belum diuji; dugaan: pita kuning pucat yang tipis kehilangan kontras bila saturasi dan kecerahan diacak, atau kelas ini lebih banyak ditebak sebagai kelas lain bergejala mirip. Matriks kebingungan per pasangan kelas belum diperiksa untuk run ini.
- **Viral Disease: recall naik +19 gambar benar**, tetapi FP naik 8 → 19, sehingga F1 hanya +3,05. Pola serupa Brown Rust: recall naik, precision turun. Model cenderung memprediksi kelas ini lebih sering.
- **Smut: +4,58 F1 berasal dari precision** (tanpa satu pun FP), sedangkan gambar Smut yang benar justru turun 44 → 42 dari 47. Satu gambar di kelas 47 gambar = 2,1 poin recall, jadi kenaikan ini kecil bila dihitung dalam gambar.
- Kelas lain: Healthy +1,34 (FP 12 → 4), Dried leaf −1,28 (recall 97,54 → 95,08, 3 gambar lebih banyak terlewat), Yellow Leaf +0,42, Brown Spot 0,00.
- Jumlah gambar benar naik 8 (1.601 → 1.609), tetapi pergeseran per kelas lebih besar daripada total: Viral Disease +19, Brown Rust +10, Banded Chlorosis −12. Perbaikan di satu kelas dibayar di kelas lain.

**4. Risiko ColorJitter pada kelas berwarna tidak terbukti.** Yellow Leaf +0,42, Brown Spot 0,00, Brown Rust +0,74. Hue dibatasi ±0,02 dan pratinjau tidak menampakkan pergeseran warna yang mengubah makna gejala. Banded Chlorosis adalah kelas berwarna yang turun, tetapi sebabnya belum dipisahkan dari efek geometri.

**5. Biaya.** 258 dtk/epoch vs 233 (+11%); total 236,7 menit vs 213,6 menit. Augmentasi GPU murah dibanding versi CPU awal (524 dtk/epoch).

## Kesimpulan

Augmentasi online `E4_geo_color` menekan overfitting secara terukur (rasio val/train loss 3,69x vs 7,09x, kurva validasi lebih tinggi dan lebih halus) dan memberi akurasi test 96,46% (+0,48 poin), macro-F1 95,68% (+0,30), sama dengan angka paper. Karena selisih akurasi test pada metrik terdaftar tepat di bawah ambang 0,5 poin (8 gambar) pada satu seed, hasilnya **belum boleh diklaim sebagai perbaikan**; yang bisa dikatakan: arahnya positif dan konsisten antara akurasi epoch terakhir, kurva validasi, dan rasio loss. Biayanya ada pada Banded Chlorosis (F1 −5,60), yang memburuk di semua run E4. Untuk memutuskan perbaikan nyata, diperlukan seed tambahan; satu seed tidak cukup membedakan +0,48 dari derau.

## Hasil pendahulu: run quick (8 epoch, tiga varian)

Dijalankan untuk memilih varian untuk run penuh dan sebagai ablasi. Hanya 8 epoch pertama (LR `1e-3`), dibandingkan dengan baseline 55 epoch, sehingga tidak setara dan tidak dipakai sebagai vonis. Pemilihan `E4_geo_color` untuk run penuh didasarkan pada akurasi val tertinggi (96,82%).

| Metrik | Baseline (55 ep) | geo+warna | geo | warna |
|---|---:|---:|---:|---:|
| Akurasi test (best-val) | 95,98% (1.601) | 95,86% (1.599) | 96,16% (1.604) | 95,62% (1.595) |
| Selisih akurasi | — | −0,12 (−2 gambar) | +0,18 (+3 gambar) | −0,36 (−6 gambar) |
| Akurasi test epoch terakhir (ep 8) | 95,50% (ep 55) | 96,10% | 96,16% | 94,72% |
| Macro-F1 (best-val) | 95,38% | 95,01% (−0,37) | 95,32% (−0,06) | 94,62% (−0,77) |
| Akurasi val puncak (epoch) | 96,70% (25) | 96,82% (7) | 96,40% (8) | 96,52% (4) |
| Detik per epoch | 233 | 269 | 259 | 262 |

Temuan quick: (1) selisih antarvarian tidak terpisah dari derau (−6 sampai +3 gambar; urutan varian menurut val berbeda dari menurut test; akurasi val berayun hingga 2 poin antar-epoch), sehingga **ablasi quick tidak membuktikan komponen mana yang bekerja**. (2) `E4_color` berperilaku seperti baseline (rasio val/train loss epoch 8: 1,49x vs 1,24x); pengaruh pada kurva datang dari crop dan flip (dugaan dari kurva). (3) Banded Chlorosis turun di ketiga varian (82,01; 84,56; 82,96 vs 87,42). (4) Recall Viral Disease naik 86,98% → 93,49% pada kedua varian geometri. (5) Hipotesis overfitting tidak dapat diuji di 8 epoch karena rasio baseline di epoch 8 baru 1,24x.

## Keterbatasan

- **Satu seed (42)** untuk run penuh; selisih +0,48 poin (8 gambar) tidak dapat dibedakan dari variasi antar-seed. Variasi antar-seed belum diukur.
- Test set 1.668 gambar, kelas terkecil 28 gambar (Pokkah Boeng): satu gambar = 3,57 poin F1 kelas itu, sehingga selisih F1 per kelas di bawah ±4 poin pada kelas kecil tidak dapat dibedakan dari derau. Selisih Banded Chlorosis (−12 gambar benar dari 71) dan Viral Disease (+19 dari 169) lebih besar daripada itu.
- Hanya `E4_geo_color` yang dijalankan penuh; ablasi geo dan warna hanya 8 epoch, jadi kontribusi tiap komponen terhadap hasil penuh belum terpisah.
- Tidak ada uji signifikansi (prediksi per gambar tidak disimpan).
- Urutan ColorJitter di GPU tetap (brightness, contrast, saturation, hue); torchvision mengacaknya.

## Berkas

| Berkas | Isi |
|---|---|
| `hasil_E4_geo_color_full_seed42.json`, `history_E4_geo_color_full_seed42.csv`, `classification_report_E4_geo_color_full_seed42.txt` | Run penuh: ringkasan dan riwayat 55 epoch, riwayat latih, F1 per kelas |
| `hasil_{VARIANT}_quick_seed42.json`, `history_{VARIANT}_quick_seed42.csv`, `classification_report_{VARIANT}_quick_seed42.txt` | Run quick tiga varian (`VARIANT` = `E4_geo_color` / `E4_geo` / `E4_color`) |
| `../../figures/E4/E4_geo_color_full_kurva_dan_confusion_matrix.png` | Run penuh: kurva latih dan confusion matrix |
| `../../figures/E4/E4_geo_color_full_vs_baseline_kurva.png` | Run penuh: overlay loss, akurasi val, dan gap terhadap baseline |
| `../../figures/E4/{VARIANT}_quick_kurva_dan_confusion_matrix.png`, `{VARIANT}_quick_vs_baseline_kurva.png` | Run quick |
| `../../figures/E4/{VARIANT}_pratinjau_augmentasi.png` | Contoh hasil augmentasi online (diperkecil) |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit.
