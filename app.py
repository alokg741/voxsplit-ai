import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from speechbrain.inference.separation import SepformerSeparation as separator

app = FastAPI(title="VoxSplit Neural AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_DIR = Path("/tmp/voxsplit_jobs")
JOBS_DIR.mkdir(parents=True, exist_ok=True)
SEPFORMER_DIR = Path("/tmp/pretrained_sepformer")

_sepformer_model = None


def get_sepformer():
    global _sepformer_model
    if _sepformer_model is None:
        _sepformer_model = separator.from_hparams(
            source="speechbrain/sepformer-wsj02mix",
            savedir=str(SEPFORMER_DIR),
        )
    return _sepformer_model


def run_demucs(input_path: Path, out_dir: Path) -> dict:
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "-n", "htdemucs",
        "-o", str(out_dir),
        str(input_path),
    ]
    subprocess.run(cmd, check=True)
    stem_dir = out_dir / "htdemucs" / input_path.stem
    return {
        "vocals": stem_dir / "vocals.wav",
        "drums": stem_dir / "drums.wav",
        "bass": stem_dir / "bass.wav",
        "other": stem_dir / "other.wav",
    }


def separate_two_voices(vocals_wav: Path, out_dir: Path):
    model = get_sepformer()
    wav, sr = torchaudio.load(str(vocals_wav))
    mono = wav.mean(dim=0, keepdim=True)
    mono_8k = torchaudio.functional.resample(mono, sr, 8000) if sr != 8000 else mono
    est_sources = model.separate_batch(mono_8k)
    v1 = est_sources[:, :, 0].squeeze(0).cpu()
    v2 = est_sources[:, :, 1].squeeze(0).cpu()
    if sr != 8000:
        v1 = torchaudio.functional.resample(v1.unsqueeze(0), 8000, sr).squeeze(0)
        v2 = torchaudio.functional.resample(v2.unsqueeze(0), 8000, sr).squeeze(0)
    v1_path = out_dir / "voice_1.wav"
    v2_path = out_dir / "voice_2.wav"
    sf.write(str(v1_path), v1.numpy(), sr)
    sf.write(str(v2_path), v2.numpy(), sr)
    return v1_path, v2_path


def reattach_instruments(voice_path: Path, stems: dict, out_path: Path):
    v, sr = sf.read(str(voice_path))
    drums, _ = sf.read(str(stems["drums"]))
    bass, _ = sf.read(str(stems["bass"]))
    other, _ = sf.read(str(stems["other"]))
    inst = drums + bass + other
    if inst.ndim == 2 and v.ndim == 1:
        v = np.stack([v, v], axis=-1)
    min_len = min(len(v), len(inst))
    mixed = np.clip(v[:min_len] + inst[:min_len], -0.98, 0.98)
    sf.write(str(out_path), mixed, sr)


@app.post("/api/separate")
async def separate_audio(
    file: UploadFile = File(...),
    keep_voice: int = Form(1),
):
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "input.wav").name
    in_path = job_dir / safe_name
    with open(in_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        stems = run_demucs(in_path, job_dir)
        v1_path, v2_path = separate_two_voices(stems["vocals"], job_dir)
        chosen = v1_path if keep_voice == 1 else v2_path
        reattached = job_dir / f"voice_{keep_voice}_reattached.wav"
        reattach_instruments(chosen, stems, reattached)

        # Combine drums + other for Band stem
        drums, sr = sf.read(str(stems["drums"]))
        other, _ = sf.read(str(stems["other"]))
        band_path = job_dir / "band.wav"
        sf.write(str(band_path), np.clip(drums + other, -0.98, 0.98), sr)

        return {
            "job_id": job_id,
            "stems": {
                "voice1": f"/api/jobs/{job_id}/voice_1.wav",
                "voice2": f"/api/jobs/{job_id}/voice_2.wav",
                "bass": f"/api/jobs/{job_id}/bass.wav",
                "band": f"/api/jobs/{job_id}/band.wav",
                "reattached": f"/api/jobs/{job_id}/voice_{keep_voice}_reattached.wav",
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/jobs/{job_id}/{filename}")
async def get_stem(job_id: str, filename: str):
    if filename in ("bass.wav",):
        # Find htdemucs bass.wav
        matches = list((JOBS_DIR / job_id / "htdemucs").glob("*/bass.wav"))
        if matches:
            return FileResponse(matches[0], media_type="audio/wav", filename=filename)
    target = JOBS_DIR / job_id / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Stem not found")
    return FileResponse(target, media_type="audio/wav", filename=filename)


app.mount("/", StaticFiles(directory="static", html=True), name="static")
