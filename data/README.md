# Data

DengerKelas memakai rekaman bahasa Indonesia dari FLEURS. Rekaman DEMAND dipakai untuk menguji pengaruh noise.

- `raw/fleurs/` untuk `train.tsv`, `dev.tsv`, dan `test.tsv`. Ekstrak WAV dari arsip FLEURS Indonesia ke `raw/fleurs/audio/train/`, `raw/fleurs/audio/dev/`, dan `raw/fleurs/audio/test/`. [FLEURS Indonesia](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/id_id)
- `raw/demand/` untuk WAV kanal pertama dari `OOFFICE`, `OHALLWAY`, dan `PCAFETER` masing-masing di `ch01.wav` dalam folder nama lingkungan tersebut. [DEMAND](https://zenodo.org/records/1227121)
- `processed/` untuk manifest lokal yang dihasilkan dari data sumber.

Jalankan perintah berikut dari root repo dengan virtual environment Python 3.12 aktif.

```powershell
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-tiny', revision='169d4a4341b33bc18d8881c4b69c2e104e1cc0af', local_dir='outputs/models/whisper-tiny', allow_patterns=['*.json','merges.txt','model.safetensors'], token=False)"
python -m src.data_loader
```
