# Data

Dataset tidak disimpan di repositori (besar, ±1,6 GB). Unduh tiga zip dari Mendeley Data, lalu letakkan di `data/raw/`:

| Berkas zip | Sumber |
|-----------|--------|
| Sugarcane Leaf Image Dataset.zip (utama) | https://data.mendeley.com/datasets/9twjtv92vk/1 |
| Sugarcane Disease Dataset.zip | https://data.mendeley.com/datasets/7fbnxcbnhp/1 |
| Sugarcane Leaf Disease Dataset.zip | https://data.mendeley.com/datasets/9424skmnrk/1 |

Hasil pra-pemrosesan (resize, split, augmentasi) ditulis ke `data/processed/`. Kedua folder diabaikan oleh git.

Notebook baseline juga dapat mengunduh data sendiri (`DATA_SOURCE = "mendeley"` atau `"gdown"`).
