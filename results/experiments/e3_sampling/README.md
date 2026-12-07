# Hasil Eksperimen E3: Sampling Data

## Tujuan dan hipotesis

Eksperimen E3 menguji pengaruh penyeimbangan peluang pemilihan kelas terhadap kinerja MobileViT-v2-100 pada klasifikasi 11 kelas daun tebu. Strategi pengacakan biasa pada baseline diganti dengan `WeightedRandomSampler` berbobot invers frekuensi kelas. Hipotesisnya, peningkatan paparan kelas minoritas dapat meningkatkan macro-F1 dan recall kelas minoritas, meskipun akurasi keseluruhan belum tentu meningkat.

## Rancangan eksperimen

- Model: `mobilevitv2_100.cvnets_in1k`, pretrained ImageNet, kepala klasifikasi 11 kelas.
- Seed: 42; resolusi masukan: 256 × 256; batch size: 16.
- Data latih: 38.920 sampel, mencakup gambar asli dan augmentasi offline.
- Data validasi: 1.668 gambar; data uji: 1.668 gambar.
- Optimizer: Adam; loss: cross-entropy.
- Jadwal pelatihan: learning rate 0,001 selama 50 epoch, kemudian 0,0001 selama 5 epoch.
- Intervensi: bobot setiap sampel adalah invers jumlah sampel kelasnya pada data latih; `replacement=True` dan `num_samples=len(train_items)`.
- Validasi dan pengujian tidak menggunakan weighted sampling.
- Checkpoint terbaik dipilih berdasarkan akurasi validasi, bukan akurasi uji.

Sampling dengan pengembalian menyeimbangkan paparan kelas dalam ekspektasi, bukan menjamin komposisi seimbang pada setiap batch. Sebuah gambar dapat dipilih berulang, sedangkan gambar lain dapat tidak terpilih dalam suatu epoch. Jumlah sampel per epoch tetap sama dengan baseline. Split, augmentasi offline, arsitektur, optimizer, dan jadwal pelatihan dirancang tetap mengikuti baseline.

Notebook eksperimen: [03_e3_sampling.ipynb](../../../notebooks/experiments/03_e3_sampling.ipynb).

## Hasil utama

| Metrik | Baseline | E3 | Selisih E3 − baseline |
|---|---:|---:|---:|
| Akurasi uji checkpoint terbaik (%) | 95,98 | 95,92 | −0,06 poin persentase |
| Macro-F1 checkpoint terbaik (%) | 95,38 | 95,57 | +0,19 poin persentase |
| Weighted-F1 checkpoint terbaik (%) | 95,98 | 95,96 | −0,02 poin persentase |
| Akurasi uji epoch terakhir (%) | 95,50 | 95,50 | 0,00 poin persentase |
| Epoch checkpoint terbaik | 25 | 12 | — |

Akurasi validasi terbaik E3 adalah 96,70% pada epoch 12. Jumlah durasi yang tercatat untuk 55 epoch adalah sekitar 3,55 jam; angka ini tidak mencakup seluruh waktu persiapan data dan evaluasi akhir.

Akurasi uji E3 mencapai 99,45% dari angka target paper sebesar 96,45%. Dengan ambang capaian reproduksi 95% dari angka paper, status reproduksi tetap **tercapai**. Status tersebut tidak berarti E3 mengungguli baseline.

Sumber angka utama: JSON hasil, CSV riwayat, dan classification report dalam folder ini; baseline berasal dari `results/baseline/`. Selisih akurasi dan macro-F1 dihitung menggunakan nilai JSON sebelum pembulatan. Weighted-F1 mengacu pada classification report yang telah dibulatkan.

## Hasil per kelas

Precision, recall, dan F1 dinyatakan dalam persen. Jumlah sampel mengacu pada data uji.

| Kelas | Precision E3 | Recall E3 | F1 baseline | F1 E3 | Sampel |
|---|---:|---:|---:|---:|---:|
| Banded Chlorosis | 76,34 | 100,00 | 87,42 | 86,59 | 71 |
| Brown Rust | 98,36 | 89,55 | 94,33 | 93,75 | 201 |
| Brown Spot | 98,19 | 96,73 | 97,77 | 97,45 | 336 |
| Dried leaf | 98,37 | 99,18 | 98,76 | 98,78 | 122 |
| Grassy shoot | 100,00 | 100,00 | 100,00 | 100,00 | 52 |
| Healthy | 94,93 | 97,63 | 96,52 | 96,26 | 211 |
| Pokkah Boeng | 96,55 | 100,00 | 96,55 | 98,25 | 28 |
| Sett Rot | 100,00 | 100,00 | 100,00 | 100,00 | 98 |
| Smut | 88,24 | 95,74 | 89,80 | 91,84 | 47 |
| Viral Disease | 93,67 | 87,57 | 90,74 | 90,52 | 169 |
| Yellow Leaf | 97,90 | 97,90 | 97,32 | 97,90 | 333 |

## Pembahasan

1. Macro-F1 meningkat secara numerik, tetapi akurasi dan weighted-F1 sedikit menurun. Hasil ini menunjukkan adanya perubahan keseimbangan kinerja antarkelas, bukan peningkatan menyeluruh.
2. F1 Smut dan Pokkah Boeng meningkat. Namun, jumlah sampel uji kedua kelas kecil sehingga perubahan prediksi pada sedikit gambar dapat memengaruhi F1 secara nyata.
3. Recall Banded Chlorosis mencapai 100%, tetapi precision turun menjadi 76,34%. Model mengenali seluruh sampel kelas tersebut, tetapi lebih sering memberi label Banded Chlorosis pada gambar kelas lain; F1 akhirnya lebih rendah daripada baseline.
4. F1 Brown Rust, Brown Spot, Healthy, dan Viral Disease menurun. Dengan demikian, manfaat sampling tidak merata pada seluruh kelas.
5. Hasil satu seed ini belum cukup untuk menyimpulkan peningkatan yang konsisten atau signifikan secara statistik. Ambang praktis akurasi proyek sebesar 0,5 poin tidak otomatis berlaku untuk macro-F1 atau F1 per kelas, dan bukan uji signifikansi.

**Kesimpulan:** E3 memberikan peningkatan numerik macro-F1 serta F1 beberapa kelas minoritas, terutama Smut dan Pokkah Boeng, tetapi tidak meningkatkan akurasi keseluruhan. Hipotesis memperoleh dukungan terbatas pada run seed 42 ini; generalisasi hasil memerlukan pengujian tambahan.

## Berkas hasil

| Berkas | Isi |
|---|---|
| `hasil_e3_sampling_seed42.json` | Konfigurasi ringkas, metrik utama, dan riwayat pelatihan |
| `history_e3_sampling_seed42.csv` | Learning rate, loss, akurasi train/validasi, dan durasi setiap epoch |
| `classification_report_e3_sampling_seed42.txt` | Precision, recall, F1, dan jumlah sampel per kelas |
| `prediksi_test.csv` | Label sebenarnya dan prediksi checkpoint terbaik pada data uji |
| `best.pt` | Bobot checkpoint terbaik berdasarkan validasi; tersedia lokal dan diabaikan Git |
| `last.pt` | Checkpoint epoch terakhir beserta optimizer, riwayat, dan konfigurasi; tersedia lokal dan diabaikan Git |
| [kurva_confusion_matrix.png](../../figures/e3_sampling/kurva_confusion_matrix.png) | Kurva pelatihan dan confusion matrix ternormalisasi |

Sumber unduhan: [folder hasil Google Drive](https://drive.google.com/drive/folders/1dUtJ6O1Epba6PbHEALpQnBfHHj6vCl1d).

## Verifikasi dan keterbatasan

- Riwayat JSON dan CSV konsisten untuk seluruh 55 epoch.
- Akurasi dan macro-F1 dihitung ulang dari 1.668 baris prediksi dan cocok dengan JSON.
- Ketujuh berkas yang disalin ke repositori telah dibandingkan dengan unduhan menggunakan SHA-256.
- Pemeriksaan tersebut memverifikasi konsistensi artefak, bukan menjalankan ulang inferensi checkpoint atau pelatihan.
- Kesamaan jumlah sampel tidak dengan sendirinya membuktikan kesamaan identitas gambar antar-run. Audit identitas split dan duplikasi gambar lintas split belum dilakukan dalam pemeriksaan hasil ini.
- Hasil masih terbatas pada satu seed dan satu test set; tidak ada klaim signifikansi statistik.
