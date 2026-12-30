# DengerKelas

## 1. Pendahuluan

DengerKelas mengubah penjelasan kelas berbahasa Indonesia menjadi caption yang bisa dibaca langsung. Setelah sesi selesai, mahasiswa bisa membaca ulang transkrip di browser atau mengunduhnya sebagai dokumen Word.

## 2. Deskripsi Kasus

Audio dari mikrofon dikirim bertahap ke server. Model Whisper memproses audio dan memperbarui caption selama sesi berjalan. Pengguna bisa menjeda, melanjutkan, atau memulai ulang sesi. Demo saat ini memakai Whisper Small multilingual pada CPU.

## 3. Deskripsi Data

Eksperimen memakai FLEURS bahasa Indonesia dengan 2.538 rekaman train, 345 validation, dan 678 test. DEMAND dipakai untuk membuat kondisi uji dengan noise. [Struktur dan sumber data](data/README.md)

## 4. Analisis Performa

Hasil final test berikut berasal dari 678 rekaman FLEURS yang sama per kondisi. WER mengukur kesalahan kata dan CER mengukur kesalahan karakter. Semakin kecil angkanya, semakin baik.

| Model | Clean WER / CER | 15 dB WER / CER | 5 dB WER / CER |
|---|---:|---:|---:|
| P0 · Whisper Tiny pretrained | 77,42% / 35,91% | 103,09% / 53,08% | 180,80% / 119,85% |
| B · Fine-tuning baseline | 43,73% / 15,95% | 47,79% / 17,02% | 94,21% / 48,78% |
| E1 · Learning rate lebih rendah | 46,94% / 16,49% | 50,46% / 18,94% | 94,19% / 52,22% |
| E2 · Noise augmentation | 44,63% / 15,32% | 50,17% / 19,28% | 86,65% / 44,34% |

B punya WER paling rendah pada audio bersih dan 15 dB. E2 punya WER paling rendah pada 5 dB. Pada uji lokal terpisah, Whisper Small di demo menghasilkan WER 13,49% pada 12 potongan audio bersih dan 34,21% pada satu replay bising sepanjang 29 detik. Uji lokal ini memakai sampel yang berbeda dari final test.

## 5. Kode

- [`app/`](app/README.md) — cara menjalankan demo, alur mikrofon, dan unduhan transkrip.
- [`src/`](src) — pemuatan data, model, training, dan evaluasi.
- [`config/`](config) — pengaturan demo, data, dan profil eksperimen.
- [`notebooks/`](notebooks) — notebook eksplorasi dan eksperimen.
- [`outputs/`](outputs) — folder untuk model lokal, log, dan plot.
- [`report/`](report/README.md) — tempat PDF laporan dan presentasi.

Panduan menjalankan website ada di [README aplikasi](app/README.md).

### Fine-tuning Whisper Small di Kaggle

1. Unduh [notebook Whisper Small](https://raw.githubusercontent.com/muadzarfan/DengerKelas/main/notebooks/whisper_small_kaggle.ipynb) dan impor ke Kaggle. Aktifkan GPU dan Internet.
2. Jalankan semua sel dengan `SMOKE_TEST = True`. Uji ini menggunakan 8 rekaman train dan 2 validation untuk memeriksa satu update model.
3. Setelah uji berhasil, ubah ke `SMOKE_TEST = False` dan jalankan ulang. Decoder dilatih selama satu epoch dengan encoder dibekukan. WER dan CER sebelum dan sesudah training diukur pada 345 rekaman validation yang sama.

[Notebook](notebooks/whisper_small_kaggle.ipynb) mengambil [kode training dari GitHub](https://github.com/muadzarfan/DengerKelas/blob/fa8547c8d84dd2f3bf051b5455d56a652f456b4d/src/training/whisper_small.py) pada revisi tetap dan mengunduh FLEURS Indonesia dari sumbernya. Simpan hasil di `/kaggle/working/whisper-small/` sebelum sesi berakhir. Checkpoint baru tersedia setelah satu epoch selesai. Model hasil training tidak langsung dipakai oleh website.

### Eksperimen Whisper Tiny

Siapkan data dan model Whisper Tiny sesuai [panduan data](data/README.md). Setelah itu jalankan training dan evaluasi dengan Python 3.12 dari root repo.

```powershell
python -m src.train --profile B
$best = Get-Content outputs/models/B/best.json -Raw | ConvertFrom-Json
python -m src.evaluate --checkpoint "outputs/models/B/$($best.checkpoint)"
```

Pilih profil `E1` atau `E2` untuk eksperimen lainnya. Checkpoint dengan WER validation terendah tercatat di `outputs/models/<profil>/best.json`. Gunakan path checkpoint tersebut untuk evaluasi model terbaik.
