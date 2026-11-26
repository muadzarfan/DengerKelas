# DengerKelas — Indonesian Speech Recognition with LSTM

Muadz Arfan · Computer Science, Semester 5

## 1. Introduction

DengerKelas turns spoken Indonesian into captions to help students follow a class. For this project, I trained a small Long Short-Term Memory (LSTM) network from scratch to transcribe short recordings. The existing live caption app uses Whisper. [Whisper guide](WHISPER_GUIDE.md)

## 2. Case Description

The input is a short recording of one person speaking Indonesian. The output is the sentence they said, written in lowercase. I split the audio into short frames and converted each frame into 64 log-Mel features. Two LSTM layers read the frames in order and predict characters.

I used Connectionist Temporal Classification (CTC) as the training loss because the dataset gives a transcript for the whole clip without timestamps for individual characters. During prediction, the decoder takes the most likely character at each frame, merges repeated predictions, and removes the CTC blanks.

## 3. Data Description

I used the Indonesian subset (`id_id`) of Google's FLEURS dataset. Each example contains a 16 kHz mono recording and its transcript. I kept the original train and validation splits and used the recordings that passed the project's data checks. I lowercased the transcripts, removed accents and punctuation, and kept letters, digits, and spaces. [FLEURS dataset card](https://huggingface.co/datasets/google/fleurs)

| Split | Recordings | Audio | Purpose |
|---|---:|---:|---|
| Training | 2,538 | 8.88 hours | Learn from audio and transcripts |
| Validation | 345 | 1.14 hours | Measure errors and pick a checkpoint |

FLEURS contains sentences read aloud. A classroom has different conditions, including background noise and people speaking more spontaneously. [Data preparation notes](docs/DATASET_CARD.md)

## 4. Performance Analysis

I trained the model for 12 epochs on a laptop CPU using AdamW, a batch size of 24, and a learning rate of 0.002. I measured word error rate (WER) and character error rate (CER) on the validation split. Both count how many edits are needed to match the reference, divided by the number of reference words or characters. Lower is better. CER was calculated without spaces.

| Epoch | Training CTC loss | Validation WER | Validation CER |
|---|---:|---:|---:|
| 1 | 3.462 | 100.00% | 100.00% |
| 5 | 2.512 | 100.00% | 72.23% |
| 12 (best) | 1.369 | **97.95%** | **47.68%** |

Epoch 12 had the lowest WER. The run took about 7 minutes and 25 seconds. The model learned to recognize parts of words, but it still made many spelling and spacing errors. For example, it joined `di atas` as `diatas` in this validation clip.

| Reference | LSTM prediction |
|---|---|
| `air tumpah di atas tanggul di bagian selebar 100 kaki` | `a ungpan diatas tan mudipadin sele balaratus pa ti` |

I would still need much better word accuracy before using this model for class captions. These scores are from clean validation recordings. [Full validation results](experiments/lstm/validation_results.json)

## 5. Coding

The training script loads the audio, extracts the features, trains the LSTM, and calculates validation WER and CER. The model has 236,326 parameters. It has two LSTM layers with 128 hidden units each, followed by a linear layer that scores 37 characters and one CTC blank. [Training script](experiments/lstm/train.py)

Run these commands from the repository root with Python 3.12 and an active virtual environment.

```bash
python -m pip install -r requirements/lstm.txt
python -m experiments.lstm.train --prepare-data
python -m experiments.lstm.train
```

The data command downloads only the official training and validation archives (about 1.9 GB before extraction). Skip it if you already prepared the audio for DengerKelas. The training command creates `results/lstm/` with the best checkpoint and per-record validation predictions. Use `--output results/lstm-repeat` to run it again in a new folder.
