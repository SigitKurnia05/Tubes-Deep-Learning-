# Hasil Eksperimen E4 — Augmentasi Online

- **PIC:** Muhammad Fajri Firdaus (123140050)
- **Notebook:** `E4_augmentasi_online_mobilevit_colab_quick.ipynb` (`VARIANT = "all"`, `MODE = "quick"`, tiga varian 8 epoch), `E4_augmentasi_online_mobilevit_colab_geo_color_full.ipynb` (`VARIANT = "E4_geo_color"`, `MODE = "full"`), dan `E4_augmentasi_online_mobilevit_colab_geo_full.ipynb` (`VARIANT = "E4_geo"`, `MODE = "full"`). Keluaran sel tersimpan di notebook.
- **Perubahan terhadap baseline:** augmentasi online khusus data latih, ditambahkan di atas 4 augmentasi offline baseline (yang tetap dipakai):

| `VARIANT` | Transformasi online | Peran |
|---|---|---|
| `E4_geo_color` | `RandomResizedCrop(256, scale=(0.7, 1.0))`, flip horizontal p=0,5, flip vertikal p=0,5, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)` | Utama |
| `E4_geo` | crop + flip saja | Ablasi: kontribusi geometri |
| `E4_color` | ColorJitter saja | Ablasi: kontribusi warna |

- **Implementasi:** augmentasi dijalankan di GPU per gambar dalam batch (`GpuOnlineAug`, `aug_impl = gpu_v1`; rumus warna identik dengan `torchvision`, crop memakai `roi_align`). Versi awal di CPU worker butuh 524 dtk/epoch (baseline 233) karena Colab hanya punya 2 vCPU, sehingga diganti. Berkas hasil versi CPU itu sudah tidak ada di repositori.
- **Yang dikunci sama dengan baseline:** `SEED = 42` (sidik jari MD5 test set `7d580b6403d4` sama di ketiga run), split 70/15/15 (val dan test tanpa augmentasi), `mobilevitv2_100.cvnets_in1k`, normalisasi `[0,1]`, Adam `1e-3`, batch 16, `CrossEntropyLoss()`, urutan batch sama dengan baseline.
- **Pemilihan checkpoint:** akurasi validasi tertinggi. Varian untuk run penuh pertama (`E4_geo_color`) dipilih dari akurasi validasi pada run quick, bukan dari test. Run penuh kedua (`E4_geo`) dijalankan sebagai ablasi yang diputuskan setelah melihat hasil itu; notasinya menjadi: pilihan awal dari validasi, lalu ablasi pasca-hoc.

## Hasil Utama: dua run penuh 55 epoch (seed 42)

Jadwal sama dengan baseline: 50 epoch LR `1e-3` lalu 5 epoch LR `1e-4`. Checkpoint dari akurasi validasi. Selisih = E4 dikurangi baseline dalam poin persentase; 1 gambar = 0,06 poin.

| Metrik | Baseline | geo+warna (ep 33) | geo (ep 46) |
|---|---:|---:|---:|
| Akurasi test (best-val) | 95,98% (1.601) | 96,46% (1.609) | 96,40% (1.608) |
| Selisih vs baseline | — | +0,48 (+8 gambar) | +0,42 (+7 gambar) |
| Akurasi test epoch terakhir (ep 55) | 95,50% | 96,52% | **97,06%** |
| Macro-F1 (best-val) | 95,38% | 95,68% (+0,30) | 95,33% (−0,05) |
| Macro-F1 (epoch terakhir) | 94,53% | 95,47% | **96,14%** (+1,61) |
| Weighted-F1 (best-val) | 95,98% | 96,43% | 96,35% |
| Akurasi val puncak (epoch) | 96,70% (25) | 97,48% (33) | 97,12% (46) |
| `val_loss` minimum (epoch) | 0,0974 (4) | 0,0821 (16) | 0,0863 (**55**) |
| Rasio val/train loss, ep 55 | 7,09x | 3,69x | 3,07x |
| Gap akurasi latih − val, ep 55 | +2,65 | +1,26 | +1,29 |
| Epoch dengan akurasi val ≥ 96,5% | 5 dari 55 | 32 dari 55 | 26 dari 55 |
| Rata-rata akurasi val ep 51–55 | 96,24% | 96,87% | 96,95% |
| Detik per epoch / total | 233 / 213,6 menit | 258 / 236,7 menit | 231 / 212,1 menit |

Capaian terhadap angka paper (96,45%): 100,01% (geo+warna) dan 99,95% (geo); keduanya TERCAPAI menurut ambang tugas. Angka paper dihitung pada 1.663 gambar uji, kami 1.668, sehingga kedekatan itu tidak dibaca sebagai melampaui paper.

**Status aturan tim (selisih ≥ 0,5 poin):** tidak satu pun lolos. +0,48 dan +0,42, keduanya di bawah ambang pada metrik terdaftar (akurasi best-val, satu seed). Selisih macro-F1 juga di bawahnya.

## Pertanyaan ablasi yang didaftarkan sebelum run `geo`

Sebelum run `E4_geo` dijalankan, kriterianya dicatat: bila F1 Banded Chlorosis `E4_geo` turun sebesar `E4_geo_color`, maka `ColorJitter` bukan penyebab penurunan; bila `E4_geo` kembali ke baseline (87,42), maka jitter warna penyebabnya.

**Hasilnya menjawab kriteria pertama.** F1 Banded Chlorosis 81,89 (geo) melawan 81,82 (geo+warna), selisih 0,07 poin atau 0 gambar; keduanya sekitar 5,5 poin di bawah baseline. Recall 73,24% (geo) dan 76,06% (geo+warna), precision 92,86% dan 88,52%. Karena varian **tanpa** jitter warna turun sama besar, dugaan bahwa saturasi dan kecerahan yang diacak menggeser warna pita pucat **gugur**. Penurunan itu melekat pada augmentasi online secara umum, paling mungkin pada `RandomResizedCrop` dan flip, dan belum dipisahkan lebih lanjut.

## Analisis

**1. Jitter warna tidak memberi manfaat terukur, tetapi menambah biaya.** Kedua run penuh praktis sama: selisih akurasi test 0,06 poin (1 gambar), macro-F1 0,35 poin. `E4_geo` malah lebih tinggi pada epoch terakhir (97,06% vs 96,52%). Biayanya 258 dtk/epoch vs 231 (+12%); `E4_geo` bahkan lebih murah daripada baseline (231 vs 233) karena hanya crop dan flip. Kesimpulan praktis: untuk data ini, `E4_geo` layak dipilih daripada `E4_geo_color` karena hasil test setara dengan waktu lebih murah. Ini bacaan angka, bukan klaim keunggulan; selisihnya di bawah derau.

**2. Overfitting berkurang di kedua varian, sesuai hipotesis.** Rasio val/train loss pada epoch 55: 3,69x (geo+warna) dan 3,07x (geo) melawan 7,09x baseline. Gap akurasi latih−val 1,26 dan 1,29 poin melawan 2,65. `val_loss` tidak naik seperti baseline (rata-rata epoch 17–55: 0,106 dan 0,107 melawan 0,135). Akurasi validasi ≥ 96,5% pada 32 dan 26 epoch (baseline 5). Ini temuan yang paling konsisten di E4 dan tidak bergantung pada pemilihan checkpoint.

**3. `E4_geo` belum konvergen pada 55 epoch.** `val_loss` minimum ada di **epoch terakhir** (0,0863), bukan di tengah, dan akurasi test epoch terakhir 97,06% adalah angka tertinggi di seluruh eksperimen repositori ini (E5 best-val 96,64%). Akurasi val puncak 97,12% di epoch 46 dan pada 20 epoch terakhir stabil di 96,22 sampai 97,12 (simpangan baku 0,26), sementara `val_loss` terus turun sampai akhir. Pemilihan checkpoint berdasarkan puncak akurasi val karena itu bisa jatuh pada epoch yang kurang stabil, dan angka best-val 96,40% kemungkinan meremehkan potensi varian ini. Namun epoch terakhir bukan metrik terdaftar, jadi 97,06% dilaporkan sebagai informasi, bukan klaim.

**4. Banded Chlorosis: satu-satunya efek yang konsisten, dan arahnya negatif.** Turun di kelima run E4 (−5,60 dan −5,53 pada dua run penuh; −5,41, −2,86, −4,46 pada tiga run quick). Penurunannya di sisi recall (92,96% → 73,24% dan 76,06%) dengan precision justru naik (82,50% → 92,86% dan 88,52%) dan FP turun (14 → 4 dan 7): model menjadi terlalu konservatif untuk kelas ini. Kebalikannya, pada E5 (bobot kelas + augmentasi online) recall kelas ini 100%, dan pada E1 (bobot kelas saja) juga 100%. Pola tiga run itu konsisten dengan penjelasan bahwa bobot kelas mengangkat recall yang dijatuhkan augmentasi, tetapi ini pengamatan lintas eksperimen, bukan uji terkontrol.

**5. F1 per kelas pada kedua run penuh.**

| Kelas | n | F1 baseline | geo+warna | geo | Benar base → geo+warna → geo | FP base → geo+warna → geo |
|---|---:|---:|---:|---:|---|---|
| Banded Chlorosis | 71 | 87,42 | 81,82 | 81,89 | 66 → 54 → 52 | 14 → 7 → 4 |
| Brown Rust | 201 | 94,33 | 95,07 | 94,55 | 183 → 193 → 191 | 4 → 12 → 12 |
| Brown Spot | 336 | 97,77 | 97,77 | 98,07 | 329 → 329 → 331 | 8 → 8 → 8 |
| Dried leaf | 122 | 98,76 | 97,48 | 99,18 | 119 → 116 → 121 | 0 → 0 → 1 |
| Grassy shoot | 52 | 100,00 | 100,00 | 100,00 | 52 → 52 → 52 | 0 → 0 → 0 |
| Healthy | 211 | 96,52 | 97,86 | 98,10 | 208 → 206 → 206 | 12 → 4 → 3 |
| Pokkah Boeng | 28 | 96,55 | 96,55 | 94,92 | 28 → 28 → 28 | 2 → 2 → 3 |
| Sett Rot | 98 | 100,00 | 100,00 | 99,49 | 98 → 98 → 98 | 0 → 0 → 1 |
| Smut | 47 | 89,80 | 94,38 | 91,84 | 44 → 42 → 45 | 7 → 0 → 6 |
| Viral Disease | 169 | 90,74 | 93,79 | 93,06 | 147 → 166 → 161 | 8 → 19 → 16 |
| Yellow Leaf | 333 | 97,32 | 97,74 | 97,58 | 327 → 325 → 323 | 12 → 7 → 6 |

Kedua varian menaikkan Smut, Viral Disease, Healthy, dan Brown Rust/Spot, serta menurunkan Banded Chlorosis dan (pada geo) Pokkah Boeng. Viral Disease naik terutama di recall (86,98% → 98,22% dan 95,27%), Brown Rust juga (91,04% → 96,02% dan 95,02%), keduanya diikuti kenaikan FP. Jumlah gambar benar hanya naik 8 dan 7 dari 1.668, jauh lebih kecil daripada pergeseran per kelas (Viral Disease +19 dan +14, Banded Chlorosis −12 dan −14). Artinya perbaikan di beberapa kelas dibayar di kelas lain.

**6. Risiko jitter pada kelas berwarna tidak terbukti** (Yellow Leaf +0,42 dan +0,26; Brown Spot 0,00 dan +0,30; Brown Rust +0,74 dan +0,22). Satu-satunya kelas berwarna yang turun adalah Banded Chlorosis, dan turunnya juga terjadi tanpa jitter.

## Hasil pendahulu: run quick 8 epoch (tiga varian)

Dipakai untuk memilih varian untuk run penuh pertama. Hanya 8 epoch pertama (LR `1e-3`), pembanding baseline 55 epoch, sehingga tidak setara.

| Metrik | Baseline (55 ep) | geo+warna | geo | warna |
|---|---:|---:|---:|---:|
| Akurasi test (best-val) | 95,98% | 95,86% (−0,12) | 96,16% (+0,18) | 95,62% (−0,36) |
| Macro-F1 (best-val) | 95,38% | 95,01% | 95,32% | 94,62% |
| Akurasi val puncak (epoch) | 96,70% (25) | 96,82% (7) | 96,40% (8) | 96,52% (4) |
| Detik per epoch | 233 | 269 | 259 | 262 |

Temuan quick: selisih antarvarian tidak terpisah dari derau; urutan menurut val berbeda dari menurut test; `E4_color` berperilaku seperti baseline (rasio val/train loss epoch 8: 1,49x vs 1,24x); Banded Chlorosis turun di ketiga varian; hipotesis overfitting belum dapat diuji pada 8 epoch. Yang penting: **pemilihan `E4_geo_color` dari val quick (96,82%) tidak terbukti lebih baik pada run penuh**, karena `E4_geo` menghasilkan akurasi test yang setara. Ini contoh bahwa pemilihan varian dari quick pada satu seed tidak dapat diandalkan.

## Kesimpulan

Augmentasi online menekan overfitting secara konsisten di kedua varian penuh (rasio val/train loss 3,07 sampai 3,69x melawan 7,09x) dan menaikkan akurasi test 0,42 sampai 0,48 poin, tetapi keduanya di bawah ambang klaim 0,5 poin, sehingga belum boleh disebut perbaikan pada satu seed. Jitter warna tidak memberi manfaat terukur (+0,06 poin terhadap geo, 1 gambar) dan menambah 12% waktu per epoch. Penurunan Banded Chlorosis sekitar 5,5 poin F1 terjadi juga tanpa jitter, jadi bukan akibat perubahan warna; penurunan itu di sisi recall dan tampaknya diimbangi bobot kelas pada E5. Langkah berikutnya: pengulangan dengan seed lain, dan bila ingin mengejar Banded Chlorosis, menguji `RandomResizedCrop` secara terpisah dari flip.

## Keterbatasan

- **Satu seed (42).** Selisih 0,42 sampai 0,48 poin (7 sampai 8 gambar) tidak dapat dibedakan dari variasi antar-seed; variasi antar-seed belum diukur.
- Kelas terkecil 28 gambar di test set (Pokkah Boeng): satu gambar = 3,57 poin F1 untuk kelas itu, sehingga selisih F1 kelas kecil di bawah ±4 poin tidak dapat dibedakan dari derau. Banded Chlorosis (−14 gambar benar dari 71) dan Viral Disease (+19 dari 169) melewati batas itu.
- Ablasi komponen di dalam "geometri" (crop vs flip) belum dipisahkan; run quick tidak cukup untuk itu.
- Tidak ada uji signifikansi (prediksi per gambar tidak disimpan).
- Urutan ColorJitter di GPU tetap (brightness, contrast, saturation, hue); torchvision mengacaknya.

## Berkas

| Berkas | Isi |
|---|---|
| `{hasil,history,classification_report}_E4_geo_color_full_seed42.*` | Run penuh geo+warna: ringkasan, riwayat 55 epoch, F1 per kelas |
| `{hasil,history,classification_report}_E4_geo_full_seed42.*` | Run penuh geo: idem |
| `{hasil,history,classification_report}_{E4_geo_color,E4_geo,E4_color}_quick_seed42.*` | Run quick tiga varian |
| `../../figures/E4/E4_geo_color_full_{kurva_dan_confusion_matrix,vs_baseline_kurva}.png` | Run penuh geo+warna |
| `../../figures/E4/E4_geo_full_{kurva_dan_confusion_matrix,vs_baseline_kurva}.png` | Run penuh geo |
| `../../figures/E4/{varian}_quick_*.png`, `{varian}_pratinjau_augmentasi.png` | Run quick dan pratinjau augmentasi (diperkecil) |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit.
