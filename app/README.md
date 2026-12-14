# Demo DengerKelas

Jalankan perintah berikut dari root repo dengan Python 3.12 dan virtual environment yang aktif.

```powershell
python -m pip install -r app/requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small', revision='536b0662742c02347bc0e980a01041f333bce120', local_dir='data/checkpoints/whisper-small-ct2', allow_patterns=['model.bin','config.json','tokenizer.json','vocabulary.txt'], token=False)"
python -m app.app
```

Buka [DengerKelas di laptop](http://127.0.0.1:7860/). Pilih **Denger sekarang**, klik **Mulai dengerin**, lalu izinkan mikrofon. **Pause** menjeda pengambilan audio. Klik **Selesai** untuk membaca transkrip di browser atau mengunduhnya sebagai dokumen Word.

Demo memakai Whisper Small multilingual dalam format CTranslate2 INT8 dan berjalan di CPU. Pengaturan demo ada di [config.yaml](../config/config.yaml).
