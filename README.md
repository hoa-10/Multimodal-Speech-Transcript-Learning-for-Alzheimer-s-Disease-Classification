# Multimodal Speech-Transcript Alzheimer's Detection

This repo is scaffolded for paired audio + transcript Alzheimer's detection.

Target task:

- Binary classification: `AD` vs `Control`
- Optional regression: MMSE score

The ADReSS train folder is already integrated:

```text
ADReSS-IS2020-data/train
```

The active manifest path is:

```text
data/processed/adress_train_manifest.csv
```

Manifest format:

```csv
sample_id,subject_id,audio_path,transcript_path,label,mmse,age,gender,split
S001,S001,ADReSS-IS2020-data/train/Full_wave_enhanced_audio/cc/S001.wav,ADReSS-IS2020-data/train/transcription/cc/S001.cha,Control,,74,male,train
```

Build the manifest again if the dataset folder changes:

```powershell
conda activate env
python scripts/build_adress_manifest.py
```

Run the multimodal speech-text model:

```powershell
conda activate env
python scripts/train_multimodal.py --config configs/multimodal_gated.yaml
```
