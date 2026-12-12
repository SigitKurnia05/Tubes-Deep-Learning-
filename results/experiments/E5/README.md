# Hasil Eksperimen E5: Gabungan E1 (Weighted CE) dan E4 (Augmentasi Online)

- **Notebook:** `notebooks/experiments/E5/E5_gabungan_wce_aug_online_mobilevit_colab.ipynb` (output run penuh tersimpan di notebook).
- **Perubahan terhadap baseline:** dua komponen sekaligus, yaitu `CrossEntropyLoss` berbobot kelas `w_c = (N / (K · n_c))^p` dengan `p = 1,0` untuk loss latih (dari E1), dan augmentasi online per gambar di GPU pada data latih (dari E4): `RandomResizedCrop` skala 0,7 sampai 1,0, flip horizontal dan vertikal p=0,5, `ColorJitter` 0,2 (hue 0,02). Loss validasi dan test memakai CE biasa tanpa bobot.
- **Komponen yang dikunci sama dengan baseline:** seed 42, split 70/15/15 (1.668 val, 1.668 test, sidik jari MD5 test set `7d580b6403d4`), 38.920 gambar latih setelah augmentasi offline, `mobilevitv2_100.cvnets_in1k`, resolusi 256 × 256, Adam `1e-3` (50 epoch) lalu `1e-4` (5 epoch), batch 16, pemilihan checkpoint dari akurasi validasi.
- **Dasar pemilihan komponen:** hanya E1 `p=1,0` (+0,36) dan E4 (+0,48) yang naik terhadap baseline pada test set. E1 `p=0,5`, focal loss, E2, dan E3 tidak dipakai. Karena pemilihan memakai hasil test, angka E5 bukan estimasi yang bebas dari pemilihan itu.

## Ringkasan Hasil

Selisih dalam poin persentase, E5 dikurangi pembanding.

| Metrik | Baseline | E1 `p=1,0` | E4 | **E5** | Selisih vs baseline | Target paper |
|---|---:|---:|---:|---:|---:|---:|
| Akurasi test (best-val) | 95,98% | 96,34% | 96,46% | **96,64%** (1.612/1.668) | **+0,66** (+11 gambar) | 96,45% |
| Akurasi test (epoch terakhir) | 95,50% | 95,68% | 96,52% | 96,70% | +1,20 | — |
| Macro-F1 (best-val) | 95,38% | 95,66% | 95,68% | **96,12%** | +0,73 | 96,15% |
| Weighted-F1 (best-val) | 95,98% | — | — | 96,72% | +0,74 | 96,46% |
| Epoch terbaik / akurasi validasi | 25 / 96,70% | — | 33 / 97,48% | 54 / 97,12% | — | — |
| Detik per epoch | ±233 | — | 258 | 243 | — | — |

Akurasi E5 setara 100,20% angka paper. Selisih +0,19 poin terhadap paper sekitar tiga gambar dan jumlah gambar uji berbeda (1.668 dan 1.663), sehingga tidak dibaca sebagai melampaui paper.

## Status Capaian

**TERCAPAI (≥ 95% angka paper) dan lolos aturan tim.** Selisih +0,66 poin terhadap baseline melewati ambang 0,5 poin (sekitar delapan gambar), sehingga boleh disebut perbaikan pada satu seed. Terhadap E1 `p=1,0` selisihnya +0,30 poin, terhadap E4 geo+warna +0,18 poin, dan terhadap E4 geo saja +0,24 poin; semuanya di bawah ambang, jadi belum dapat dikatakan lebih baik dari eksperimen tunggal itu secara pasti.

## Hasil Per Kelas

| Kelas | F1 baseline (%) | F1 E5 (%) | Selisih | Precision E5 (%) | Recall E5 (%) | Sampel uji |
|---|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 87,42 | 86,06 | −1,36 | 75,53 | 100,00 | 71 |
| Smut | 89,80 | 91,84 | +2,04 | 88,24 | 95,74 | 47 |
| Viral Disease | 90,74 | 93,45 | +2,71 | 94,01 | 92,90 | 169 |
| Brown Rust | 94,33 | 95,36 | +1,03 | 98,93 | 92,04 | 201 |
| Healthy | 96,52 | 97,86 | +1,34 | 98,10 | 97,63 | 211 |
| Pokkah Boeng | 96,55 | 98,25 | +1,70 | 96,55 | 100,00 | 28 |
| Yellow Leaf | 97,32 | 97,72 | +0,40 | 98,77 | 96,70 | 333 |
| Brown Spot | 97,77 | 98,05 | +0,28 | 99,09 | 97,02 | 336 |
| Dried leaf | 98,76 | 99,19 | +0,43 | 98,39 | 100,00 | 122 |
| Grassy shoot | 100,00 | 100,00 | 0,00 | 100,00 | 100,00 | 52 |
| Sett Rot | 100,00 | 99,49 | −0,51 | 98,99 | 100,00 | 98 |

## Analisis Singkat

- **Overfitting berkurang.** Rasio val/train loss akhir 3,09x (baseline 7,08x; E4 3,69x) dan selisih akurasi latih dan validasi +0,96 poin (baseline +2,65; E4 +1,26). Loss latih E5 berbobot dan memakai gambar teraugmentasi, jadi tidak persis sebanding dengan baseline.
- **Kurang stabil di fase lr 1e-3.** Simpangan baku akurasi validasi (epoch ≥ 4) 0,95 melawan 0,39 pada baseline, dengan penurunan tajam misalnya 93,59% di epoch 18. Setelah lr turun ke `1e-4` akurasi validasi stabil di 96,94 sampai 97,12%.
- **Banded Chlorosis tetap turun** (F1 −1,36; recall 100%, precision 75,53%). Pola ini mirip E1 (recall naik, precision turun) dan berbeda dari E4 (recall 76,06%, precision 88,52%). Dugaan: bobot kelas yang besar (sekitar 2,15x) mendorong recall, sedangkan augmentasi tidak memperbaiki precision. Dugaan ini belum diuji.
- **Kaveat.** Satu seed dan satu run. Sebelum klaim dipakai lebih jauh, selisih +0,66 poin perlu dicek dengan seed lain.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_E5_wce_geo_color_full_seed42.json` | Ringkasan hasil dan riwayat latih per epoch |
| `history_E5_wce_geo_color_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss dan acc, detik) |
| `classification_report_E5_wce_geo_color_full_seed42.txt` | Precision, recall, dan F1 per kelas pada test set, plus perbandingan F1 vs baseline dan paper |
| `../../figures/E5/E5_wce_geo_color_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix |
| `../../figures/E5/E5_wce_geo_color_vs_baseline_kurva.png` | Overlay loss, akurasi validasi, dan gap vs baseline |
| `../../figures/E5/E5_wce_geo_color_pratinjau_augmentasi.png` | Contoh hasil augmentasi online |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit (`.gitignore`).
