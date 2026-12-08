# Hasil Eksperimen E2 — Hyperparameter

- **PIC:** Sigit Kurnia Hartawan (123140033)
- **Notebook:** [E2_hyperparameter_mobilevit_colab.ipynb](../../../notebooks/experiments/E2/E2_hyperparameter_mobilevit_colab.ipynb)
- **Varian yang dijalankan:** `E2_adamw_cosine`, `MODE = "full"`, seed 42. Varian ablasi `E2_adam_cosine` (Adam + cosine tanpa weight decay) tersedia di notebook tetapi **belum dijalankan**.

## Perubahan terhadap baseline

| Komponen | Baseline (mengikuti paper, Tabel 4 hal. 10) | E2 (`E2_adamw_cosine`) |
|---|---|---|
| Optimizer | `Adam`, tanpa weight decay | `AdamW`, `weight_decay = 1e-2` hanya untuk bobot ≥2D (Conv/Linear, 4,36 juta parameter); bias dan lapisan normalisasi `wd = 0` (0,03 juta parameter) |
| Learning rate puncak | `1e-3` | `3e-4` |
| Jadwal learning rate | Dua fase bertangga: `1e-3` ep 1–50, lalu `1e-4` ep 51–55 | Linear warmup 3 epoch per step (`3e-5` → `3e-4`), lalu `CosineAnnealing` per step ke `1e-6`, direncanakan untuk 55 epoch |
| Lama pelatihan | Selalu 55 epoch | Early stopping: `monitor = val_acc`, `patience = 15`, aktif setelah `min_epoch = 25`, `min_delta = 0`, maksimal 55 epoch |

**Yang dikunci sama dengan baseline:** `SEED = 42`, split stratified 70/15/15 (latih 38.920 gambar termasuk 4 augmentasi offline, validasi 1.668, uji 1.668; MD5 test set `7d580b6403d4`, identik dengan baseline), `mobilevitv2_100.cvnets_in1k` pralatih ImageNet, input 256×256, normalisasi `[0,1]`, batch 16, `CrossEntropyLoss()` tanpa bobot, `shuffle=True` tanpa sampler khusus, tanpa augmentasi online, AMP pada GPU T4, checkpoint dipilih dari akurasi validasi.

**Catatan protokol.** Empat hyperparameter diubah sekaligus (optimizer, weight decay, LR puncak, jadwal LR) ditambah early stopping. Semuanya masih dalam satu kategori (hyperparameter), tetapi efek masing-masing komponen **tidak dapat dipisahkan** dari run ini.

## Alasan dan hipotesis

Masalah yang terlihat di baseline (`results/baseline/history_full_seed42.csv`):

1. `val_loss` minimum sudah tercapai di epoch 4 (0,0974), lalu cenderung naik hingga 0,1472 di epoch 55 dengan puncak 0,1872 di epoch 29. Rasio `val_loss / train_loss` di epoch 55 mencapai 7,09×.
2. Akurasi validasi berayun antar-epoch (simpangan baku 0,40% pada epoch 4–50, rentang 95,1%–96,7%).
3. Penurunan LR ke `1e-4` di epoch 51 tidak menaikkan akurasi uji (95,98% di checkpoint terbaik epoch 25, 95,50% di epoch 55).

Makalah rujukan juga melaporkan bahwa skema LR dua fase menyumbang +0,69 poin pada ablasinya (hal. 12, 14), sehingga jadwal LR memang berpengaruh pada model ini.

**Hipotesis:** `AdamW` dengan LR puncak lebih kecil, warmup, dan cosine annealing, ditambah early stopping, (H1) menekan overfitting, (H2) menstabilkan akurasi validasi, dan (H3) menaikkan akurasi uji dan macro-F1.

## Berkas di folder ini

| Berkas | Isi |
|---|---|
| `hasil_E2_adamw_cosine_full_seed42.json` | Ringkasan hasil, hyperparameter, F1 per kelas, dan riwayat 41 epoch |
| `history_E2_adamw_cosine_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss dan acc, detik) |
| `classification_report_E2_adamw_cosine_full_seed42.txt` | Precision, recall, F1 per kelas pada test set dan perbandingan dengan baseline dan paper |
| `../../figures/E2/E2_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix (jumlah gambar) E2 |
| `../../figures/E2/E2_vs_baseline_kurva.png` | Overlay loss, akurasi validasi, dan rasio `val_loss/train_loss` E2 melawan baseline |

Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive (`sugarcane_mobilevit/ckpt_E2_adamw_cosine_full_seed42/`) dan tidak di-commit.

## Ringkasan hasil

Selisih = E2 dikurangi baseline, dalam poin persentase.

| Metrik | Baseline | E2 | Selisih | Paper |
|---|---:|---:|---:|---:|
| Akurasi uji (best-val) | 95,98% (1.601/1.668, ep 25) | 95,80% (1.598/1.668, ep 26) | −0,18 (−3 gambar) | 96,45% |
| Akurasi uji (epoch terakhir) | 95,50% (ep 55) | 95,80% (ep 41) | +0,30 | — |
| Macro-F1 (best-val) | 95,38% | 95,18% | −0,20 | 96,15% |
| Macro-F1 (epoch terakhir) | 94,53% | 94,75% | +0,22 | — |
| Weighted-F1 (best-val) | 95,98% | 95,85% | −0,13 | 96,46% |
| Macro precision / recall (best-val) | 94,86% / 96,08% | 94,57% / 96,02% | −0,29 / −0,06 | 95,88% / 96,52% |
| Capaian terhadap paper | 99,52% | 99,33% | −0,19 | 100% |
| Akurasi validasi puncak | 96,70% (ep 25) | 97,06% (ep 26) | +0,36 (+6 gambar) | — |
| `val_loss` minimum | 0,0974 (ep 4) | 0,0868 (ep 22) | −0,0106 | — |
| Rata-rata akurasi / `val_loss` validasi ep 1–26 | 95,99% / 0,1224 | 96,53% / 0,1022 | +0,54 / −0,0202 | — |
| Simpangan baku akurasi validasi ep 4–41 | 0,40% | 0,29% | −0,11 | — |
| Rasio `val_loss/train_loss` ep 26 | 2,17× | 2,51× | — | — |
| Rasio `val_loss/train_loss` ep 41 | 4,04× | 8,40× | — | — |
| Akurasi latih ep 41 | 97,97% | 99,03% | +1,06 | — |
| Epoch berjalan, waktu GPU T4 | 55 ep, 213,6 menit | 41 ep, 161,1 menit | −52,5 menit (−24,6%) | — |

Capaian: 95,80% / 96,45% = 99,33%, memenuhi ambang tugas 91,63% (**Tercapai**).

## F1 per kelas (test set, best-val)

| Kelas | Support | F1 baseline | F1 E2 | Selisih | Precision E2 | Recall E2 | F1 paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 71 | 87,42 | 85,00 | −2,42 | 76,40 | 95,77 | 83,78 |
| Smut | 47 | 89,80 | 89,36 | −0,44 | 89,36 | 89,36 | 96,84 |
| Viral Disease | 169 | 90,74 | 89,49 | −1,25 | 90,85 | 88,17 | 93,21 |
| Brown Rust | 201 | 94,33 | 94,90 | +0,57 | 97,38 | 92,54 | 95,09 |
| Healthy | 211 | 96,52 | 96,24 | −0,28 | 95,35 | 97,16 | 99,29 |
| Pokkah Boeng | 28 | 96,55 | 98,25 | +1,70 | 96,55 | 100,00 | 100,00 |
| Yellow Leaf | 333 | 97,32 | 97,90 | +0,58 | 97,61 | 98,20 | 96,73 |
| Brown Spot | 336 | 97,77 | 97,58 | −0,19 | 99,38 | 95,83 | 98,07 |
| Dried leaf | 122 | 98,76 | 98,78 | +0,02 | 98,37 | 99,18 | 95,58 |
| Grassy shoot | 52 | 100,00 | 100,00 | 0,00 | 100,00 | 100,00 | 99,03 |
| Sett Rot | 98 | 100,00 | 99,49 | −0,51 | 98,99 | 100,00 | 100,00 |

Sumber kesalahan utama dari confusion matrix E2 (70 salah prediksi dari 1.668):

| Kelas | Kesalahan yang paling banyak |
|---|---|
| Banded Chlorosis (sebagai prediksi) | 21 gambar kelas lain ditebak Banded Chlorosis (baseline 14): 10 Brown Rust, 7 Brown Spot, 3 Viral Disease, 1 Yellow Leaf |
| Viral Disease (sebagai label) | 20 dari 169 salah: 8 ditebak Healthy, 5 Smut, 3 Banded Chlorosis, 2 Brown Rust, 2 Yellow Leaf |
| Viral Disease (sebagai prediksi) | 15 gambar kelas lain ditebak Viral Disease (baseline 8): 4 Smut, 4 Yellow Leaf, 3 Healthy, 2 Banded Chlorosis, 2 Brown Spot |
| Brown Rust (sebagai label) | 15 dari 201 salah, 10 di antaranya ditebak Banded Chlorosis |

## Analisis

**H1 (menekan overfitting): tidak didukung.** Overfitting tertunda tetapi tidak berkurang.

- `val_loss` E2 lebih rendah dan minimumnya datang lebih lambat (0,0868 di epoch 22 melawan 0,0974 di epoch 4). Sampai epoch 26 rata-rata `val_loss` E2 0,1022, lebih rendah daripada baseline 0,1224.
- Setelah epoch 26, `val_loss` E2 naik dari 0,087 ke 0,148 di epoch 41, sedangkan `train_loss` terus turun ke 0,0177. Pada epoch yang sama, rasio `val_loss/train_loss` E2 justru lebih besar daripada baseline (epoch 26: 2,51× melawan 2,17×; epoch 41: 8,40× melawan 4,04×), dan akurasi latih E2 lebih tinggi (99,03% melawan 97,97%). Panel kanan `E2_vs_baseline_kurva.png` memperlihatkan garis E2 berada di atas baseline sejak sekitar epoch 22.
- Dugaan kami, `weight_decay = 1e-2` terlalu lemah untuk mengimbangi data latih yang berulang persis setiap epoch (4 augmentasi offline statis), dan LR yang terus mengecil membuat model makin pas pada data latih. Dugaan ini belum diuji.

**H2 (menstabilkan akurasi validasi): didukung pada satu seed.** Simpangan baku akurasi validasi pada rentang epoch yang sama (4–41) turun dari 0,40% ke 0,29%. Akurasi validasi E2 tidak pernah turun di bawah 95,80%, sedangkan baseline turun hingga 95,14% di epoch 41. Rata-rata akurasi validasi epoch 1–26 naik 0,54 poin.

**H3 (menaikkan akurasi uji dan macro-F1): tidak didukung.** Akurasi uji 95,80% dan macro-F1 95,18% berselisih −0,18 dan −0,20 poin, di bawah ambang klaim tim 0,5 poin (sekitar 8 gambar). Hasil E2 **setara** dengan baseline, bukan perbaikan dan bukan penurunan.

**Catatan pembacaan hasil.**

- Akurasi validasi puncak naik 0,36 poin (6 gambar), tetapi angka ini juga di bawah ambang 0,5 poin. Akurasi validasi puncak cenderung optimistis karena checkpoint dipilih dari nilai validasi tertinggi, dan kenaikan ini tidak terbawa ke test set.
- Akurasi uji epoch terakhir E2 sama dengan checkpoint terbaiknya (95,80%), sedangkan baseline turun 0,48 poin (95,98% → 95,50%). Perbandingan ini tidak setara: model terakhir E2 berasal dari epoch 41 dan model terakhir baseline dari epoch 55. Kesamaan 95,80% pada dua checkpoint E2 juga bisa kebetulan; macro-F1 keduanya berbeda (95,18% dan 94,75%).
- Early stopping menghentikan pelatihan di epoch 41 saat LR masih 5,1 × 10⁻⁵ (17% dari puncak), karena jadwal cosine dihitung untuk 55 epoch. Ekor LR rendah menuju `1e-6` tidak pernah dijalani, sehingga run ini tidak menguji jadwal cosine secara utuh. Penghematan waktu 24,6% adalah manfaat praktis yang terukur.
- Per kelas, F1 naik pada Pokkah Boeng (+1,70), Yellow Leaf (+0,58), dan Brown Rust (+0,57), serta turun pada Banded Chlorosis (−2,42) dan Viral Disease (−1,25). Kenaikan Pokkah Boeng berasal dari satu gambar (FP 2 → 1). Banded Chlorosis mengulang pola E1 dan E3: recall naik (92,96% → 95,77%, +2 gambar) tetapi precision turun (82,50% → 76,40%) karena FP bertambah dari 14 ke 21, terutama dari Brown Rust dan Brown Spot. Pada Viral Disease recall naik tipis (86,98% → 88,17%, +2 gambar) tetapi FP hampir dua kali lipat (8 → 15).
- Karena pola Banded Chlorosis yang sama muncul pada perubahan loss (E1), sampling (E3), dan hyperparameter (E2), dugaan kami penyebabnya kemiripan visual Banded Chlorosis dengan Brown Rust dan Brown Spot, bukan komponen pelatihan tertentu. Dugaan ini belum diuji.

## Kesimpulan E2

`AdamW` + warmup + cosine + early stopping memberi akurasi uji yang setara dengan baseline (95,80%, −0,18 poin; capaian 99,33% dari paper), validasi yang lebih stabil, dan waktu latih 24,6% lebih singkat. Perubahan ini tidak menekan overfitting: pada epoch yang sama, jarak `val_loss` dan `train_loss` E2 lebih besar daripada baseline. Untuk model dan data ini, mengubah skema optimasi saja tidak menaikkan akurasi uji.

## Keterbatasan

- Satu seed (42) tanpa ulangan dan tanpa uji signifikansi.
- Empat hyperparameter diubah sekaligus, sehingga tidak diketahui komponen mana yang berpengaruh. Varian ablasi `E2_adam_cosine` belum dijalankan.
- Early stopping memotong jadwal cosine di epoch 41, sehingga jadwal yang direncanakan tidak berjalan penuh.
- Kelas terkecil di test set hanya 28 gambar (Pokkah Boeng), sehingga satu prediksi setara 3,57 poin F1. Selisih F1 di bawah sekitar 4 poin untuk kelas kecil tidak dapat dibedakan dari derau.

## Saran lanjutan

1. Jalankan `E2_adam_cosine` untuk memisahkan efek jadwal LR dari efek `AdamW` dan weight decay.
2. Samakan panjang jadwal cosine dengan lama pelatihan sebenarnya (misalnya cosine untuk 40 epoch tanpa early stopping), agar ekor LR rendah ikut diuji.
3. Coba weight decay lebih besar (misalnya `5e-2`) atau gabungkan dengan augmentasi online (E4), karena overfitting tampaknya lebih dipengaruhi data latih yang berulang daripada skema optimasi.
4. Ulangi dengan beberapa seed sebelum menyimpulkan selisih di bawah 0,5 poin.

## Menjalankan ulang

Buka notebook di Google Colab dengan runtime GPU T4 dan jalankan semua sel berurutan. Di sel 2 atur `VARIANT = "E2_adamw_cosine"` (atau `"E2_adam_cosine"` untuk ablasi) dan `MODE = "full"` (`"quick"` = 8 epoch untuk cek pipeline). `RESUME = True` melanjutkan dari `last.pt` bila sesi terputus. Keluaran tersimpan di `/content/drive/MyDrive/sugarcane_mobilevit/ckpt_{VARIANT}_{MODE}_seed42/`; salin berkas `json`, `csv`, dan `txt` ke folder ini dan `png` ke `results/figures/E2/`. Durasi terukur rata-rata 236 detik per epoch, 161,1 menit untuk 41 epoch.

Letak perubahan di notebook: sel 2 (konfigurasi `HP` dan early stopping), sel 6 (pratinjau jadwal LR), sel 8 (`build_optimizer` dengan pemisahan decay/no-decay, warmup + cosine per step, early stopping), sel 9 (evaluasi test dan perbandingan dengan baseline dan paper), sel 10 (kurva, confusion matrix, diagnostik overfitting), sel 11 (simpan hasil).
