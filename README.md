---
title: VoxSplit Neural AI
emoji: 🎙️
colorFrom: cyan
colorTo: indigo
sdk: docker
app_port: 7860
---

# VoxSplit Neural AI (HTDemucs + SepFormer)

Full-stack neural audio & video voice separator:
1. **HTDemucs** separates vocals from instruments (`drums`, `bass`, `other`).
2. **SpeechBrain SepFormer** separates overlapping singers (`voice_1.wav` vs `voice_2.wav`).
3. **Reattach** mixes your chosen voice back onto the clean instrumental stems.

## Deploy on Hugging Face Spaces (Free Docker Space)
Push this repo to GitHub and connect it to a Hugging Face Docker Space, or run locally:
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```
