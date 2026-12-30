# Panduan streaming

Jalankan perintah dari direktori utama DengerKelas setelah menyelesaikan [instalasi aplikasi](../README.md). Profil bawaan membaca `configs/streaming.json`. Variabel `DENGERKELAS_CONFIG`, `DENGERKELAS_MODEL_PATH`, `DENGERKELAS_DEVICE`, dan `DENGERKELAS_COMPUTE_TYPE` dapat mengganti konfigurasinya.

Teks sementara masih dapat direvisi. Aplikasi memindahkan kata yang cocok pada dua hasil pengenalan berturut-turut ke riwayat. Gunakan `DENGERKELAS_STABILIZE_CAPTIONS=0` untuk mencoba tampilan berbasis jendela lama.


## Preview dengan Whisper Small

Preview ini memakai Whisper Small multilingual dalam format CTranslate2, dengan caption stabil dan interval pembaruan 2 detik. Model diuji di CPU. [Model card dan revisi yang diuji](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120)

Jika folder model belum tersedia, unduh dari folder proyek.

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small', revision='536b0662742c02347bc0e980a01041f333bce120', local_dir='data/checkpoints/whisper-small-ct2', allow_patterns=['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt'], token=False)"
```

Jalankan preview dari folder proyek.

```powershell
$env:DENGERKELAS_CONFIG = (Join-Path $PWD 'configs/streaming.small.json')
.\.venv\Scripts\python.exe -u -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 7875 --ws websockets-sansio --ws-max-size 768000 --ws-max-queue 4
```

Buka [preview lokal](http://127.0.0.1:7875/). Pada 12 potongan FLEURS validation bersih dengan simulasi live, WER turun dari **27,9% (E2)** ke **13,5% (Small)**. Pada replay terpisah sepanjang **29,2 detik** dengan noise DEMAND OHALLWAY 5 dB, WER turun dari **50,0%** ke **34,2%** dan caption pertama muncul setelah **3,1 detik (E2)** dan **6,1 detik (Small)**. Angka ini berasal dari uji lokal terbatas dengan audio yang sama per perbandingan. Akurasi audio kelas yang direkam langsung masih perlu diukur.

Profil E2 dan Small memakai jadwal pembaruan berbeda. Angka di atas membandingkan kedua konfigurasi lengkap. Setelah mencoba Small, jalankan `Remove-Item Env:DENGERKELAS_CONFIG` untuk kembali ke konfigurasi bawaan di terminal tersebut.

## Replay audio lokal

Replay Step 2 memakai satu klip dari split train FLEURS. Siapkan WAV sesuai `data/manifests/step2_fixture.json` di `data/fixtures/fleurs_id_sample.wav`. Perintah kedua mengulang klip dengan jeda untuk menguji sesi panjang. Ringkasan setiap sesi tersimpan di `results/step2/`.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.replay
.\.venv\Scripts\python.exe -m src.evaluation.replay --seconds 125
```

## Evaluasi stabilitas caption

Bandingkan kedua metode tampilan pada keluaran decoder yang sama untuk replay validation bersih dan 5 dB. Perintah ini menulis ringkasan ke `results/caption-stability/summary.json`.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.caption_stability --model data/checkpoints/whisper-tiny-e2-477-ct2
```

## Preview melalui HTTPS

Sajikan antarmuka dan WebSocket audio di origin HTTPS yang sama. Isi `DENGERKELAS_PUBLIC_ORIGIN` dengan origin tersebut dan arahkan `DENGERKELAS_MODEL_PATH` ke direktori model CTranslate2. Server memproses takarir di memori dan melayani satu sesi mikrofon pada satu waktu.
