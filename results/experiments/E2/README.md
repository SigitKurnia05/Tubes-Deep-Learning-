# Hasil Eksperimen E2 — Hyperparameter

- **PIC:** Sigit Kurnia Hartawan (123140033)
- **Notebook:** [E2_hyperparameter_mobilevit_colab.ipynb](../../../notebooks/experiments/E2/E2_hyperparameter_mobilevit_colab.ipynb)
- **Perubahan terhadap baseline (`E2_adamw_cosine`):**
  - **Optimizer & Weight Decay:** `Adam` (`wd=0`) → **`AdamW`** (`weight_decay=1e-2` khusus bobot Conv/Linear ≥2D; bias & layer normalisasi `wd=0`, total 4,36M parameter *decay* / 0,03M *no_decay*).
  - **Peak Learning Rate:** `1e-3` → **`3e-4`**.
  - **LR Schedule:** Step 2 fase (`1e-3` ep 1–50 → `1e-4` ep 51–55) → **Linear Warmup 3 epoch (`3e-5 → 3e-4`) + `CosineAnnealingLR` (`3e-4 → 1e-6`)** per step.
  - **Early Stopping:** Tidak ada (selalu 55 epoch) → **`monitor=val_acc`, `patience=15`, aktif setelah `min_epoch=25`** (maks. 55 epoch).
- **Yang dikunci sama dengan baseline:** `SEED = 42`, split stratified 70/15/15 (train 38.920 dgn 4 augmentasi offline, val 1.668, test 1.668; MD5 test set `7d580b6403d4`), `mobilevitv2_100.cvnets_in1k`, input 256×256, normalisasi `[0,1]`, `batch=16`, `CrossEntropyLoss()`, tanpa sampler khusus, tanpa augmentasi online.

## Berkas di Folder Ini

| Berkas | Isi |
|---|---|
| `hasil_E2_adamw_cosine_full_seed42.json` | Ringkasan hasil, hyperparameter, F1 per kelas, dan riwayat 41 epoch |
| `history_E2_adamw_cosine_full_seed42.csv` | Riwayat latih (epoch, lr, train/val loss & acc, detik) |
| `classification_report_E2_adamw_cosine_full_seed42.txt` | Laporan per kelas & perbandingan langsung vs baseline dan paper |
| `../../figures/E2/E2_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix E2 |
| `../../figures/E2/E2_vs_baseline_kurva.png` | Overlay loss, val_acc, dan rasio overfitting E2 vs baseline |

> Bobot model (`best.pt` / `last.pt`) disimpan di Google Drive (`sugarcane_mobilevit/ckpt_E2_adamw_cosine_full_seed42/`) dan tidak di-commit (`.gitignore`).

## Ringkasan Hasil (Baseline vs E2 vs Paper)

| Metrik | Baseline (seed 42) | E2 (`E2_adamw_cosine`) | Selisih (E2 − Base) | Target Paper |
|---|---:|---:|---:|---:|
| **Akurasi test (best-val)** | 95,98% (1.601/1.668) | **95,80%** (1.598/1.668) | −0,18 poin (−3 gambar) | 96,45% |
| **Akurasi test (epoch terakhir)** | 95,50% (ep 55) | **95,80%** (ep 41) | **+0,30 poin** (drop `0,00`) | — |
| **Macro-F1 (best-val)** | 95,38% | **95,18%** | −0,20 poin | 96,15% |
| **Macro-F1 (epoch terakhir)** | 94,53% | **94,75%** | **+0,22 poin** | — |
| **Weighted-F1 (best-val)** | 95,98% | **95,85%** | −0,13 poin | 96,46% |
| **Capaian vs Paper** | 99,52% (Tercapai) | **99,33% (Tercapai)** | −0,19 poin | 100% |
| **Val acc puncak** | 96,70% (ep 25) | **97,06%** (ep 26) | **+0,36 poin** | — |
| **Min `val_loss`** | 0,0974 (ep 4) | **0,0868** (ep 22) | **−0,0106** | — |
| **Rata-rata `val_acc` / `val_loss` (ep 1–26)** | 95,99% / 0,1224 | **96,53% / 0,1022** | **+0,54 poin / −0,0202** | — |
| **Stabilitas (`std val_acc`, ep ≥ 4)** | 0,40% (ep 4–50) | **0,29%** (ep 4–41) | lebih stabil | — |
| **Epoch berjalan & waktu GPU T4** | 55 ep (213,6 mnt) | **41 ep (161,1 mnt)** | **hemat 52,5 mnt (24,6%)** | — |

## Perbandingan F1-Score Per Kelas (Test Set, Best-Val)

| Kelas | Support | Baseline F1 (%) | E2 F1 (%) | Selisih | Precision E2 | Recall E2 | Paper F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banded Chlorosis | 71 | 87,42 | 85,00 | −2,42 | 76,40 | 95,77 | 83,78 |
| Smut | 47 | 89,80 | 89,36 | −0,44 | 89,36 | 89,36 | 96,84 |
| Viral Disease | 169 | 90,74 | 89,49 | −1,25 | 90,85 | 88,17 | 93,21 |
| Brown Rust | 201 | 94,33 | **94,90** | +0,57 | 97,38 | 92,54 | 95,09 |
| Healthy | 211 | 96,52 | 96,24 | −0,28 | 95,35 | 97,16 | 99,29 |
| Pokkah Boeng | 28 | 96,55 | **98,25** | **+1,70** | 96,55 | 100,00 | 100,00 |
| Yellow Leaf | 333 | 97,32 | **97,90** | +0,58 | 97,61 | 98,20 | 96,73 |
| Brown Spot | 336 | 97,77 | 97,58 | −0,19 | 99,38 | 95,83 | 98,07 |
| Dried leaf | 122 | 98,76 | **98,78** | +0,02 | 98,37 | 99,18 | 95,58 |
| Grassy shoot | 52 | 100,00 | 100,00 | 0,00 | 100,00 | 100,00 | 99,03 |
| Sett Rot | 98 | 100,00 | 99,49 | −0,51 | 98,99 | 100,00 | 100,00 |

## Analisis Temuan E2

1. **Kualitas validasi, stabilitas, dan efisiensi meningkat jelas:**
   - Dibanding baseline yang `val_loss`-nya sudah mulai memburuk sejak epoch 5 (`0,0974` di ep 4 → `0,1219` di ep 25), `AdamW` + Linear Warmup + Cosine Annealing berhasil menjaga `val_loss` di bawah `0,10` hingga epoch 26 (minimum **`0,0868`** di ep 22) dan mendorong puncak `val_acc` naik dari `96,70%` menjadi **`97,06%`** (rata-rata `val_acc` ep 1–26 naik dari `95,99%` menjadi `96,53%`).
   - Standar deviasi `val_acc` menyusut dari `0,40%` menjadi **`0,29%`**, menunjukkan pelatihan jauh lebih stabil tanpa lonjakan loss sebesar baseline (`0,1872`).
   - **Early Stopping** aktif di epoch 41 sehingga menghemat **52,5 menit (24,6% waktu GPU T4)**, sementara akurasi test pada epoch terakhir bertahan di **`95,80%`** (tanpa penurunan dari best-val; melampaui epoch terakhir baseline `95,50%` sebesar `+0,30` poin).
2. **Akurasi test set setara baseline (bukan penurunan maupun perbaikan bermakna):**
   - Akurasi test best-val E2 (`95,80%`, 1.598/1.668 benar) berselisih **−0,18 poin (3 gambar)** terhadap baseline (`95,98%`, 1.601/1.668 benar) dan macro-F1 berselisih **−0,20 poin** (`95,18%` vs `95,38%`). Karena jauh di bawah ambang klaim tim `0,50` poin (~8 gambar) pada satu seed, performa generalisasi test E2 dan baseline berada pada rentang yang setara (capaian tetap **99,33%** dari target paper → **Tercapai**).
3. **Pergeseran kesalahan antar-kelas (Confusion Matrix):**
   - E2 memperbaiki beberapa kelas minoritas dan menengah: **Pokkah Boeng** (+1,70 → `98,25%`), **Yellow Leaf** (+0,58 → `97,90%`), dan **Brown Rust** (+0,57 → `94,90%`).
   - Sebaliknya, **Banded Chlorosis** turun −2,42 poin (`87,42% → 85,00%`): meskipun recall naik (`92,96% → 95,77%`), jumlah *false positive* ke kelas ini naik dari 14 menjadi 21 gambar (10 Brown Rust, 7 Brown Spot, 3 Viral Disease, 1 Yellow Leaf) sehingga precision turun (`82,50% → 76,40%`). Pada **Viral Disease**, recall sedikit naik (`86,98% → 88,17%`), tetapi precision turun (`94,84% → 90,85%`) akibat 4 Smut dan 4 Yellow Leaf salah terprediksi ke kelas ini.
4. **Kenapa akurasi test belum melampaui paper (96,45%) meski validasi mencapai 97,06%?**
   - Pelatihan yang lebih halus dengan `lr=3e-4` mendorong model menghafal data latih lebih dalam (`train_acc` mencapai `98,25%` di ep 26 dan **`99,03%`** di ep 41; rasio `val_loss/train_loss` meningkat hingga **`8,40×`** dibanding `7,09×` baseline).
   - Temuan ini menunjukkan bahwa dengan 4 augmentasi offline yang statis dan berulang persis di setiap epoch, **mengubah skema optimasi dan `weight_decay = 1e-2` saja belum cukup menembus batas generalisasi pada test set** — perbaikan lebih lanjut lebih bergantung pada variasi data saat pelatihan (domain E4: augmentasi online) dan penanganan ambiguitas visual/ketimpangan kelas (domain E1/E3), serta evaluasi multi-seed untuk mengukur variansi split.
