# Laporan

Laporan teknis Tugas Besar Pembelajaran Mendalam (IF25-40401), format IEEE, 4 sampai 6 halaman.

## Berkas

| Berkas | Isi |
|---|---|
| `laporan.tex` | Sumber laporan dalam LaTeX (kelas `IEEEtran`, A4, dua kolom) |
| `laporan.pdf` | Hasil kompilasi untuk pratinjau |
| `figures/` | Gambar yang dipakai di laporan |
| `IEEE-Paper-Template-Stima-2026.doc` | Template asli (Word) milik ITB yang ditautkan di slide tugas besar, disimpan sebagai acuan format |

## Sumber template

Template yang ditautkan pada slide spesifikasi tugas besar ("template: disini"):

**IEEE-Paper-Template-Stima-2026.doc**
https://informatika.stei.itb.ac.id/~rinaldi.munir/Stmik/2025-2026/IEEE-Paper-Template-Stima-2026.doc

Template ini berasal dari laman mata kuliah di Program Studi Teknik Informatika, Sekolah Teknik Elektro dan Informatika, Institut Teknologi Bandung (di dalam berkasnya tertulis "Makalah IF2211 Strategi Algoritma, Semester II Tahun 2025/2026"). Kami hanya memakai format dan susunan bagiannya. Isi contoh di dalam template tidak dipakai.

Berkas `.doc` asli disalin apa adanya ke repositori ini sebagai acuan. Hak ciptanya tetap pada pembuatnya.

## Versi LaTeX

`laporan.tex` adalah pembuatan ulang format template tersebut dalam LaTeX. Ini bukan berkas resmi dari ITB. Kesesuaian dengan template Word:

| Unsur template | Di `laporan.tex` |
|---|---|
| Kertas A4, dua kolom, gaya IEEE | `\documentclass[conference,a4paper]{IEEEtran}` |
| Judul, penulis dengan NIM, afiliasi, e-mail | `\title`, `\author` (afiliasi diganti ke ITERA) |
| Abstrak tanpa simbol atau sitasi | Angka persen ditulis "persen" |
| Keywords | `IEEEkeywords` |
| Heading bernomor Romawi, subheading huruf | `\section`, `\subsection` |
| Bagian *Video Link at Youtube* dan *Acknowledgment* tanpa nomor | `\section*` |
| Referensi bernomor dalam kurung siku | `thebibliography` dengan `\cite` |
| Bagian *Pernyataan* bebas plagiasi | `\section*{Pernyataan}`, kalimat diubah ke bentuk "kami" |
| Footer berisi nama mata kuliah | `\cfoot`, diubah ke "Laporan Tugas Besar IF25-40401 Pembelajaran Mendalam, Semester Ganjil Tahun 2026/2027" |

Penyesuaian dari template asli (perlu dicek anggota):
- Afiliasi diganti dari ITB ke ITERA (Fakultas Teknologi Industri), dan ditambah kelas serta nama kelompok.
- Semester di footer ("Ganjil Tahun 2026/2027") adalah dugaan dari tanggal tugas. Mohon dicek.
- Format dua kolom, ukuran huruf, dan margin mengikuti bawaan `IEEEtran`. Hasilnya tidak identik piksel demi piksel dengan template Word.

## Mengisi dan mengompilasi

Bagian yang belum diisi ditandai teks merah **[ISI: ...]**. Hapus semua penanda itu sebelum dikumpulkan. Pencarian cepat: `\isi{`.

```
cd report
pdflatex laporan.tex
pdflatex laporan.tex
```

Dua kali agar sitasi dan referensi silang terselesaikan. Berkas bantu (`.aux`, `.log`, dan sejenisnya) tidak perlu di-commit.

Persyaratan dari template yang perlu diingat:
- Judul dan abstrak tidak memakai simbol, karakter khusus, atau matematika, dan tanpa sitasi.
- Singkatan didefinisikan saat pertama muncul.
- Tabel dan gambar diletakkan di atas atau bawah kolom, dan dirujuk di teks sebelum muncul.
- Pernyataan bebas plagiasi diisi kota dan tanggal, lalu ditandatangani anggota. Pastikan isinya benar sebelum ditandatangani.
- Panjang akhir 4 sampai 6 halaman (draf kerangka saat ini baru 3 halaman karena bagian eksperimen belum diisi).
