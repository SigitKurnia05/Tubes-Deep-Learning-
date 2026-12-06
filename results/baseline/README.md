# Hasil baseline

Reproduksi MobileViT-v2-100 (`timm`: `mobilevitv2_100.cvnets_in1k`), `MODE = "full"`, seed 42, 55 epoch (50 epoch LR 1e-3, 5 epoch LR 1e-4), GPU Colab T4, sekitar 233 detik per epoch (±3,6 jam).

| Berkas | Isi |
|---|---|
| `hasil_full_seed42.json` | Ringkasan hasil dan riwayat latih per epoch (dari notebook sel 11) |
| `history_full_seed42.csv` | Riwayat yang sama dalam bentuk tabel (epoch, lr, train/val loss dan acc, detik) |
| `classification_report.txt` | Laporan per kelas pada test set (keluaran sel 9) |
| `best.pt` | Bobot model terbaik menurut validasi (epoch 25). 17,7 MB. **Diabaikan git** (`*.pt` di `.gitignore`) |
| `../figures/baseline_kurva_dan_confusion_matrix.png` | Kurva latih dan confusion matrix (keluaran sel 10) |

## Ringkasan

| Metrik | Nilai |
|---|---|
| Akurasi test (best-val, epoch 25) | 95,98% |
| Akurasi test (epoch 55) | 95,50% |
| Macro-F1 (best-val) | 95,38% |
| Weighted-F1 (best-val) | 95,98% |
| Target paper | 96,45% |
| Capaian | 99,52% (Tercapai, ambang 91,63%) |
| Jumlah data | train 38.920, val 1.668, test 1.668 |

## Memuat model

```python
import timm, torch
model = timm.create_model("mobilevitv2_100.cvnets_in1k", pretrained=False, num_classes=11)
model.load_state_dict(torch.load("results/baseline/best.pt", map_location="cpu"))
model.eval()
```

Urutan kelas (indeks 0 sampai 10): Banded Chlorosis, Brown Rust, Brown Spot, Dried leaf, Grassy shoot, Healthy, Pokkah Boeng, Sett Rot, Smut, Viral Disease, Yellow Leaf. Piksel dinormalisasi ke [0,1] (dibagi 255), tanpa mean/std tambahan.

`last.pt` (checkpoint epoch 55 beserta optimizer, 53 MB) tidak disalin. Berkas itu hanya untuk melanjutkan pelatihan, dan masih ada di `sugarcane_mobilevit.zip`.
