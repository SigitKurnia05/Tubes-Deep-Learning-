# Hasil Eksperimen E3 — Sampling Data

- **PIC:** Muhammad Romadhon Santoso / 123140031.
- **Notebook:** `notebooks/experiments/E3/E3_sampling_data_mobilevit_colab.ipynb`.
- **Perubahan terhadap baseline:** pengacakan biasa (`shuffle=True`) diganti dengan `WeightedRandomSampler`. Bobot setiap sampel adalah `1 / n_c`, dengan `n_c` merupakan jumlah sampel kelas tersebut pada data latih setelah augmentasi offline. Parameter yang digunakan adalah `replacement=True` dan `num_samples=len(train_items)`.
- **Komponen yang dipertahankan:** seed 42, split 70/15/15, 38.920 sampel latih setelah augmentasi, 1.668 gambar validasi, 1.668 gambar uji, `mobilevitv2_100.cvnets_in1k` pretrained ImageNet, resolusi 256 × 256, Adam, batch 16, cross-entropy, dan empat augmentasi offline. Learning rate 0,001 selama 50 epoch, kemudian 0,0001 selama 5 epoch.
- **Pemilihan checkpoint:** akurasi validasi tertinggi; data uji tidak digunakan untuk memilih checkpoint.

## Tujuan dan Hipotesis

Menguji apakah peningkatan peluang pemilihan kelas minoritas dapat memperbaiki macro-F1 dan kinerja kelas minoritas tanpa mengubah komponen pelatihan lainnya. Sampling dengan pengembalian menyeimbangkan paparan kelas dalam ekspektasi, bukan menjamin keseimbangan setiap batch. Sebagian gambar dapat terpilih berulang dalam satu epoch.

## Ringkasan Hasil

Selisih dinyatakan dalam poin persentase dan dihitung sebagai E3 dikurangi baseline.

| Metrik | Baseline (seed 42) | E3 (best-val) | Selisih | Target Paper |
|---|---:|---:|---:|---:|
| Akurasi uji | 95,98% | 95,92% | −0,06 | 96,45% |
| Akurasi uji epoch terakhir | 95,50% | 95,50% | 0,00 | — |
| Macro-F1 | 95,38% | 95,57% | +0,19 | 96,15% |
| Weighted-F1 | 95,98% | 95,96% | −0,02 | 96,46% |
| Epoch terbaik | 25 | 12 | — | — |

Akurasi validasi terbaik E3 adalah 96,70% pada epoch 12. Pelatihan selesai 55 epoch, dengan jumlah durasi epoch sekitar 3,55 jam, di luar persiapan data dan evaluasi akhir. Selisih akurasi dan macro-F1 dihitung dari nilai JSON sebelum pembulatan; weighted-F1 mengacu pada classification report yang telah dibulatkan.

## Status Capaian

**TERCAPAI menurut ambang tugas, tetapi belum melampaui akurasi paper maupun baseline.**

- Target akurasi paper: 96,45%.
- Ambang capaian tugas: 95% dari angka paper, yaitu 91,63%.
- Akurasi E3: 95,92%, setara 99,45% dari angka paper.
- Selisih terhadap paper: −0,53 poin persentase.
- Selisih terhadap baseline: −0,06 poin persentase.

Status capaian reproduksi tidak berarti metode E3 lebih baik daripada baseline. Macro-F1 meningkat secara numerik, tetapi peningkatan ini belum menunjukkan keunggulan yang konsisten atau signifikan secara statistik.

## Hasil Per Kelas

| Kelas | F1 baseline (%) | F1 E3 (%) | Precision E3 (%) | Recall E3 (%) | Sampel uji |
|---|---:|---:|---:|---:|---:|
| Banded Chlorosis | 87,42 | 86,59 | 76,34 | 100,00 | 71 |
| Brown Rust | 94,33 | 93,75 | 98,36 | 89,55 | 201 |
| Brown Spot | 97,77 | 97,45 | 98,19 | 96,73 | 336 |
| Dried leaf | 98,76 | 98,78 | 98,37 | 99,18 | 122 |
| Grassy shoot | 100,00 | 100,00 | 100,00 | 100,00 | 52 |
| Healthy | 96,52 | 96,26 | 94,93 | 97,63 | 211 |
| Pokkah Boeng | 96,55 | 98,25 | 96,55 | 100,00 | 28 |
| Sett Rot | 100,00 | 100,00 | 100,00 | 100,00 | 98 |
| Smut | 89,80 | 91,84 | 88,24 | 95,74 | 47 |
| Viral Disease | 90,74 | 90,52 | 93,67 | 87,57 | 169 |
| Yellow Leaf | 97,32 | 97,90 | 97,90 | 97,90 | 333 |

## Pembahasan dan Kesimpulan

F1 Smut dan Pokkah Boeng meningkat, sedangkan F1 beberapa kelas lain menurun. Recall Banded Chlorosis mencapai 100%, tetapi precision menjadi 76,34%, sehingga F1 kelas tersebut justru lebih rendah daripada baseline. Hal ini menunjukkan pertukaran antara kemampuan mendeteksi kelas minoritas dan kesalahan pemberian label pada kelas lain.

Eksperimen E3 memenuhi ambang capaian reproduksi yang ditetapkan tugas, tetapi belum melampaui akurasi makalah rujukan maupun baseline. Weighted sampling meningkatkan macro-F1 secara numerik dengan sedikit penurunan akurasi keseluruhan. Hipotesis memperoleh dukungan terbatas pada beberapa kelas, bukan peningkatan menyeluruh.

Hasil hanya berasal dari satu seed. Jumlah sampel uji kelas minoritas kecil, sehingga perubahan sedikit prediksi dapat memengaruhi F1. Ambang praktis akurasi proyek tidak otomatis berlaku pada F1 per kelas dan bukan bukti signifikansi statistik.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_e3_sampling_seed42.json` | Ringkasan hasil dan riwayat latih per epoch |
| `history_e3_sampling_seed42.csv` | Riwayat latih (epoch, lr, train/val loss & acc, detik) |
| `classification_report_e3_sampling_seed42.txt` | Precision, recall, dan F1 per kelas pada test set |
| `prediksi_test.csv` | Label sebenarnya dan prediksi checkpoint terbaik pada 1.668 gambar uji |
| `best.pt` / `last.pt` | Bobot model terbaik menurut validasi dan checkpoint epoch terakhir; diabaikan Git |
| `../../figures/E3/E3_kurva_dan_confusion_matrix.png`, `E3_vs_baseline_kurva.png` | Kurva latih, confusion matrix, dan overlay melawan baseline |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive dan tidak di-commit (`.gitignore`).

## Verifikasi

Riwayat JSON dan CSV konsisten untuk 55 epoch. Akurasi dan macro-F1 yang dihitung ulang dari 1.668 prediksi cocok dengan JSON. Salinan tujuh berkas hasil telah dibandingkan dengan unduhan menggunakan SHA-256. Pemeriksaan ini memverifikasi konsistensi artefak, bukan menjalankan ulang pelatihan atau inferensi checkpoint. Audit identitas gambar antar-split dan duplikasi lintas split belum dilakukan dalam pemeriksaan hasil ini.
