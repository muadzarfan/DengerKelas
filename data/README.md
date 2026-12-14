# Data

DengerKelas memakai rekaman bahasa Indonesia dari FLEURS. Rekaman DEMAND dipakai untuk menguji pengaruh noise.

- `raw/` untuk arsip dataset dan audio sumber.
- `processed/` untuk data olahan yang dibuat secara lokal.
- `manifests/` berisi indeks rekaman, split, transkrip, dan konfigurasi noise yang dipakai eksperimen.

Jalankan `python -m src.data.prepare --stage all` dari root repo setelah memasang `requirements.txt`. Audio dan bobot model disimpan terpisah dari Git. [Manifest dataset](manifests/README.md)
