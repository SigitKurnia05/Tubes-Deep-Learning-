# Hasil Eksperimen E4 — Augmentasi Online

- **PIC:** Muhammad Fajri Firdaus (123140050)
- **Notebook:** `notebooks/experiments/E4/E4_augmentasi_online_mobilevit_colab_quick.ipynb` (`VARIANT = "all"`, `MODE = "quick"`, keluaran sel sudah tersimpan di notebook)
- **Perubahan terhadap baseline:** augmentasi online khusus data latih, ditambahkan di atas 4 augmentasi offline baseline (yang tetap dipakai):

| `VARIANT` | Transformasi online | Peran |
|---|---|---|
| `E4_geo_color` | `RandomResizedCrop(256, scale=(0.7, 1.0))`, flip horizontal p=0,5, flip vertikal p=0,5, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)` | Utama |
| `E4_geo` | crop + flip saja | Ablasi: kontribusi geometri |
| `E4_color` | ColorJitter saja | Ablasi: kontribusi warna |

- **Implementasi:** augmentasi dijalankan di GPU per gambar dalam batch (`GpuOnlineAug`, `aug_impl = gpu_v1`; rumus warna identik dengan `torchvision`, crop memakai `roi_align`). Versi awal di CPU worker butuh 524 dtk/epoch (baseline 233) karena Colab hanya punya 2 vCPU, sehingga diganti. Berkas hasil versi CPU itu sudah tidak ada di repositori.
- **Yang dikunci sama dengan baseline:** `SEED = 42` (sidik jari MD5 test set `7d580b6403d4` sama di ketiga run), split 70/15/15 (val dan test tanpa augmentasi), `mobilevitv2_100.cvnets_in1k`, normalisasi `[0,1]`, Adam `1e-3`, batch 16, `CrossEntropyLoss()`, urutan batch sama dengan baseline.
- **Pemilihan checkpoint:** akurasi validasi tertinggi. Varian utama untuk run penuh dipilih dari validasi, bukan test.

## Status: baru mode quick (8 epoch), belum run penuh

Ketiga varian hanya dilatih **8 epoch pertama** dari jadwal baseline (LR 1e-3, tanpa tahap LR 1e-4). Baseline yang dibandingkan adalah baseline penuh 55 epoch (checkpoint epoch 25). Perbandingan ini **tidak setara**: model E4 dihentikan sebelum konvergen, sedangkan baseline sudah 55 epoch. Hasil di bawah dipakai untuk membandingkan antarvarian E4 dan menguji kelayakan, bukan sebagai vonis akhir terhadap baseline. Run penuh (`VARIANT = "E4_geo_color"`, `MODE = "full"`, ±3,6 sampai 4 jam di T4) belum dijalankan.

## Ringkasan Hasil

Selisih = E4 dikurangi baseline penuh, dalam poin persentase. Test set 1.668 gambar, 1 gambar = 0,06 poin.

| Metrik | Baseline (55 ep) | E4 geo+warna | E4 geo | E4 warna | Target Paper |
|---|---:|---:|---:|---:|---:|
| Akurasi test (best-val) | 95,98% (1.601) | 95,86% (1.599) | 96,16% (1.604) | 95,62% (1.595) | 96,45% |
| Selisih akurasi | — | −0,12 (−2 gambar) | +0,18 (+3 gambar) | −0,36 (−6 gambar) | — |
| Akurasi test epoch terakhir (ep 8) | 95,50% (ep 55) | 96,10% | 96,16% | 94,72% | — |
| Macro-F1 (best-val) | 95,38% | 95,01% (−0,37) | 95,32% (−0,06) | 94,62% (−0,77) | 96,15% |
| Weighted-F1 (best-val) | 95,98% | 95,85% | 96,17% | 95,57% | 96,46% |
| Akurasi val puncak (epoch) | 96,70% (25) | 96,82% (7) | 96,40% (8) | 96,52% (4) | — |
| Detik per epoch | 233 | 269 | 259 | 262 | — |

Baseline delapan epoch pertama (dari `history_full_seed42.csv`): akurasi val puncak 96,52% (epoch 4), 237 dtk/epoch. Akurasi test baseline pada epoch 8 tidak disimpan, sehingga tidak ada pembanding test yang setara dengan quick.

## Status Capaian

**TERCAPAI menurut ambang tugas** (≥ 95% dari 96,45%, yaitu 91,63%): 99,39% (geo+warna), 99,70% (geo), 99,14% (warna). Tidak ada varian yang melewati aturan tim (selisih ≥ 0,5 poin), jadi **tidak ada yang boleh diklaim sebagai perbaikan maupun penurunan**.

## Analisis

**1. Perbedaan antarvarian tidak terpisah dari derau.** Selisih akurasi test ketiga varian terhadap baseline −6 sampai +3 gambar, semuanya di bawah ambang 8 gambar. Selisih antarvarian paling besar 9 gambar (geo vs warna). Akurasi validasi per epoch berayun hingga 2 poin (geo: 96,04% di epoch 2, 94,06% di epoch 3), lebih besar daripada jarak antarvarian pada akurasi val puncak (96,40 sampai 96,82, selisih 0,42 poin atau 7 gambar). Simpangan baku populasi akurasi val epoch 4 sampai 8: baseline 0,25; geo+warna 0,73; geo 0,56; warna 0,60. Urutan varian menurut val (geo+warna > warna > geo) berbeda dari urutan menurut test (geo > geo+warna > warna). Karena pemilihan checkpoint memakai maksimum val pada satu seed, urutan ini tidak dapat dipercaya.

**2. Hipotesis overfitting belum dapat diuji di 8 epoch.** Alasan hipotesis adalah rasio val/train loss 7,09x pada epoch 55 baseline. Di epoch 8 baseline rasionya baru 1,24x, sehingga overfitting yang mau ditekan belum muncul. Yang terlihat justru kebalikannya pada varian geometri: akurasi latih lebih rendah daripada akurasi val (gap −1,67 poin untuk geo+warna, −1,42 untuk geo, baseline +0,37) dan rasio val/train loss 0,71 dan 0,82. Penyebabnya wajar: gambar latih dibuat lebih sulit, sedangkan val tidak diaugmentasi. Train loss geo+warna di epoch 8 masih 0,143 (baseline 0,092) dan terus turun, akurasi val puncak ada di epoch 7 dan 8 (batas jadwal), sehingga model belum konvergen. Apakah gap benar mengecil di epoch 55 hanya bisa dijawab oleh run penuh.

**3. Geometri yang berpengaruh, warna hampir tidak.** `E4_color` berperilaku seperti baseline: akurasi latih epoch 8 96,32% (baseline 96,48%), rasio val/train loss 1,49x (baseline 1,24x), akurasi val epoch 8 turun ke 94,96%. Pengaruh yang jelas pada kurva latih hanya muncul pada dua varian yang memakai crop dan flip. Ini dugaan dari kurva, belum diuji dengan ulangan seed.

**4. Kelas lemah baseline (F1 baseline → E4 geo+warna / geo / warna).**

| Kelas | Baseline | Geo+warna | Geo | Warna |
|---|---:|---:|---:|---:|
| Banded Chlorosis | 87,42 | 82,01 (−5,41) | 84,56 (−2,86) | 82,96 (−4,46) |
| Smut | 89,80 | 93,18 (+3,38) | 92,47 (+2,67) | 88,17 (−1,63) |
| Viral Disease | 90,74 | 91,07 (+0,33) | 94,05 (+3,31) | 89,91 (−0,83) |
| Brown Rust | 94,33 | 93,47 (−0,86) | 92,51 (−1,82) | 94,00 (−0,33) |
| Pokkah Boeng | 96,55 | 96,55 (0,00) | 94,92 (−1,63) | 98,25 (+1,70) |

- Hipotesis (Banded Chlorosis, Smut, Viral Disease naik) hanya sebagian sesuai. **Banded Chlorosis turun di ketiga varian**, termasuk `E4_color` yang tidak mengubah geometri. Recall-nya turun di geo+warna dan warna (92,96% → 80,28% dan 78,87%, 71 gambar). Kelas ini bercirikan pita kuning pucat yang tipis. Karena `E4_color` yang tanpa crop juga turun, crop saja bukan penjelasannya. Dugaan: saturasi dan kecerahan yang diacak mengurangi kontras pita pucat, atau derau satu seed. Belum diuji.
- **Smut:** kenaikan F1 pada varian geometri berasal dari precision, bukan recall. Geo+warna: kesalahan prediksi masuk (FP) turun dari 7 ke 0, tetapi gambar Smut yang benar turun dari 44 ke 41 dari 47. Kenaikan 3,38 poin F1 setara selisih beberapa gambar pada kelas berisi 47 gambar.
- **Viral Disease:** recall naik dari 86,98% ke 93,49% pada kedua varian geometri (147 → 158 gambar benar, +11), tidak pada warna (147). Ini perubahan paling konsisten dan paling besar di antara semua kelas. Pada geo+warna, precision turun (FP 8 → 20) sehingga F1 hanya +0,33. Penyebabnya belum diketahui dan tidak diuji di sini.
- Brown Rust turun di ketiga varian (−0,33 sampai −1,82), recall geo 89,05% (22 gambar salah, baseline 18).

**5. Risiko ColorJitter pada kelas berwarna tidak terbukti.** Yellow Leaf naik di ketiganya (+0,28, +0,70, +0,42), Brown Spot hampir tidak berubah (−0,14, +0,01, +0,44), Brown Rust turun (lihat di atas), tetapi `E4_geo` tanpa jitter turun lebih jauh daripada `E4_color`. Penurunan Brown Rust karena itu tidak bisa dikaitkan dengan warna. Pada pratinjau, hue ±0,02 tidak menimbulkan pergeseran warna yang mengubah makna gejala.

**6. Biaya.** 259 sampai 269 dtk/epoch dibanding 233 untuk baseline (+11% sampai +15%), jadi augmentasi GPU murah. Satu run penuh geo+warna diperkirakan 55 × 269 dtk ≈ 4,1 jam.

## Kesimpulan sementara

Pada mode quick dan satu seed, augmentasi online tidak menghasilkan perbedaan akurasi yang dapat dibedakan dari derau (−0,36 sampai +0,18 poin, di bawah ambang 0,5), dan macro-F1 sedikit lebih rendah (−0,06 sampai −0,77). Satu-satunya pola yang konsisten antar varian: Banded Chlorosis memburuk di ketiganya dan recall Viral Disease naik pada kedua varian geometri. Hipotesis utama (gap train-val mengecil, F1 kelas lemah naik) tidak dapat diputuskan karena jadwal hanya 8 epoch dan model belum konvergen. Keputusan akhir menunggu run penuh `E4_geo_color` (varian val tertinggi); hasil quick ini tidak boleh dilaporkan sebagai hasil akhir E4.

## Keterbatasan

- 8 epoch, satu seed, tanpa tahap LR 1e-4; pembanding baseline adalah run 55 epoch.
- Test set 1.668 gambar, kelas terkecil 28 gambar (Pokkah Boeng): satu gambar = 3,57 poin F1 kelas itu, sehingga selisih F1 per kelas di bawah ±4 poin pada kelas kecil tidak dapat dibedakan dari derau.
- Tidak ada uji signifikansi (prediksi per gambar tidak disimpan).
- Urutan ColorJitter di GPU tetap (brightness, contrast, saturation, hue); torchvision mengacaknya.

## Berkas

`{VARIANT}` = `E4_geo_color` / `E4_geo` / `E4_color`.

| Berkas | Isi |
|---|---|
| `hasil_{VARIANT}_quick_seed42.json` | Ringkasan hasil dan riwayat 8 epoch |
| `history_{VARIANT}_quick_seed42.csv` | Riwayat latih (epoch, lr, train/val loss dan acc, detik) |
| `classification_report_{VARIANT}_quick_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `../../figures/E4/{VARIANT}_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix |
| `../../figures/E4/{VARIANT}_vs_baseline_kurva.png` | Overlay loss, akurasi val, dan gap terhadap baseline (8 epoch pertama) |
| `../../figures/E4/{VARIANT}_pratinjau_augmentasi.png` | Contoh hasil augmentasi online (diperkecil) |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit.
