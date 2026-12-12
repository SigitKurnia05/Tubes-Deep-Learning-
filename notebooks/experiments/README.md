# Notebook Eksperimen Tambahan (E1–E4)

Setiap anggota memegang satu eksperimen dengan aturan bersama:
- Pakai split, preprocessing, dan **`SEED = 42`** yang sama persis dengan [01_baseline_sugarcane_mobilevit_colab.ipynb](../01_baseline_sugarcane_mobilevit_colab.ipynb).
- Ubah **satu kategori saja** sesuai pembagian di `README.md`.
- Pisahkan folder checkpoint Google Drive (`ckpt_E1_...`, `ckpt_E2_...`, `ckpt_E3_...`, `ckpt_E4_...`) agar tidak menimpa baseline.

## Konvensi Penamaan Berkas

| ID | Kategori | Lokasi Notebook | Folder Hasil | Status |
|---|---|---|---|---|
| E1 | Loss function | `E1/E1_loss_function_wce_p1.0_mobilevit_colab.ipynb`, `E1/E1_loss_function_wce_p0.5_mobilevit_colab.ipynb`, `E1/E1_loss_function_focal_g2.0_mobilevit_colab.ipynb` | `results/experiments/E1/` | Selesai (weighted CE p1.0 test 96,34%, p0.5 test 95,44%; focal gamma 2 test 95,98%) |
| E2 | Hyperparameter | `E2/E2_hyperparameter_mobilevit_colab.ipynb` | `results/experiments/E2/` | Selesai (test 95,80%, val 97,06%, ep 41) |
| E3 | Sampling data | `E3/E3_sampling_data_mobilevit_colab.ipynb` | `results/experiments/E3/` | Selesai, hasil tersedia |
| E4 | Augmentasi online | `E4/E4_augmentasi_online_mobilevit_colab_quick.ipynb` (tiga varian, 8 epoch), `E4/E4_augmentasi_online_mobilevit_colab_geo_color_full.ipynb`, `E4/E4_augmentasi_online_mobilevit_colab_geo_full.ipynb` | `results/experiments/E4/` | Selesai (geo+warna test 96,46%, geo saja 96,40%, ep terakhir 97,06%; quick 8 epoch untuk memilih varian) |
| E5 | Gabungan E1 (Weighted CE `p=1,0`) + E4 | `E5/E5_gabungan_wce_aug_online_mobilevit_colab.ipynb` | `results/experiments/E5/` | Selesai, hasil tersedia |

Setelah run Colab selesai, salin:
- `hasil_*.json`, `history_*.csv`, `classification_report_*.txt` → `results/experiments/E{1..4}/`
- Grafik kurva & confusion matrix (`.png`) → `results/figures/` (dan `report/figures/` untuk yang dipakai di laporan)
- Jangan commit bobot model (`*.pt` / `*.pth`, sudah diabaikan `.gitignore`).
