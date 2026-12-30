# DengerKelas

DengerKelas menampilkan takarir langsung berbahasa Indonesia dari satu mikrofon. Aplikasi berjalan lokal dengan FastAPI, WebSocket, dan Whisper Tiny multilingual pada CPU INT8. Profil bawaan menggunakan model pralatih dari konfigurasi `configs/streaming.json`.

Branch ini dipakai untuk pengembangan. [Versi utama](https://github.com/muadzarfan/DengerKelas/tree/main) memuat aplikasi dengan timestamp dan hasil final test Whisper Tiny.

## Fine-tuning Whisper Small di Kaggle

Buka [notebook Kaggle](notebooks/whisper_small_kaggle.ipynb) dengan GPU dan Internet aktif. Kode dan manifest diambil dari GitHub. Audio FLEURS Indonesia diunduh dari sumbernya. Tidak perlu menyiapkan ZIP di Drive.

Satu epoch melatih decoder dengan 2.538 rekaman train. Encoder dibekukan. WER dan CER diukur sebelum dan sesudah training pada 345 rekaman validation yang sama. Hasil dan model disimpan di direktori output Kaggle. Model demo tidak berubah otomatis.

## Jalankan aplikasi

Buka PowerShell di folder repo. Jika lingkungan Python dan model sudah tersedia, jalankan:

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Buka [DengerKelas di localhost](http://127.0.0.1:7860/), pilih **Denger sekarang** → **Mulai dengerin**, lalu izinkan akses mikrofon. Pilih **Selesai** untuk memproses sisa audio dan membaca atau mengunduh transkrip Word. Tekan Ctrl+C di terminal untuk menghentikan server.

### Instalasi pertama di Windows

Gunakan Python 3.12. Buat lingkungan virtual dan pasang dependensi dengan versi yang dikunci untuk Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/step2-windows-py312.lock.txt
```

Unduh model satu kali dengan koneksi internet. Perintah berikut memakai revisi dan daftar berkas dari [manifest model Tiny](data/manifests/step2_model.json). Setelah unduhan selesai, jalankan perintah peluncuran di atas.

```powershell
.\.venv\Scripts\python.exe -c "import json; from pathlib import Path; from huggingface_hub import snapshot_download; m=json.loads(Path('data/manifests/step2_model.json').read_text(encoding='utf-8')); snapshot_download(m['artifact_repository'], revision=m['revision'], allow_patterns=list(m['files']), local_dir='data/checkpoints/whisper-tiny-ct2', token=False)"
```

## Isi repo

| Lokasi | Isi |
| --- | --- |
| `app/` | Halaman web, perekaman mikrofon, server, dan ekspor transkrip |
| `src/streaming/` | Pemrosesan audio, inferensi, dan stabilisasi takarir |
| `src/data/`, `data/manifests/` | Persiapan data, resep augmentasi, dan identitas aset |
| `src/training/`, `src/evaluation/` | Pelatihan, pemulihan checkpoint, evaluasi, dan replay |
| `configs/`, `requirements/`, `tests/` | Konfigurasi, dependensi per lingkungan, dan pengujian |
| `docs/`, `notebooks/` | Panduan teknis dan notebook eksperimen |

Bobot model untuk aplikasi berada di `data/checkpoints/`. Checkpoint proses pelatihan berada di `checkpoints/`, sedangkan log dan keluaran eksperimen lokal berada di `results/`.

## Panduan dan bukti eksperimen

- **Aplikasi** — [Profil Whisper Small, stabilisasi, dan replay](docs/PANDUAN_STREAMING.md) serta [laporan kelayakan streaming](docs/STEP2_STREAMING_FEASIBILITY.md).
- **Dataset** — [Persiapan FLEURS dan DEMAND](docs/STEP3_DATA_PREPARATION.md), [dataset card](docs/DATASET_CARD.md), dan [sumber serta lisensi](docs/DATA_SOURCES_AND_LICENSES.md).
- **Pelatihan** — [Verifikasi CPU Whisper Tiny](docs/STEP4_TRAINING_PIPELINE.md) dan [kode training Whisper Small](src/training/whisper_small.py).

## Pengujian

Untuk suite Python lengkap, gunakan dependensi di `requirements/step4-windows-py312-cpu.lock.txt` dan `requirements/deployment.txt`. Tes klien memakai Node.js.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/client_lifecycle.test.cjs
```
