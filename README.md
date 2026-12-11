# MIDI Remaster Lab

**Repo:** [https://github.com/btranTFT/MIDIremapANDgen](https://github.com/btranTFT/MIDIremapANDgen)

Transform MIDI files into console-style audio using soundfont synthesis (Baseline) or AI generation (ML mode). Supports SNES, GBA, NDS, and Wii soundfonts.

## Prerequisites

Install these on your machine before running the app. Baseline operation does
not require PyTorch or torchaudio.

| Requirement | Purpose |
|-------------|---------|
| **Node.js 18+** | Frontend (React + Vite) |
| **Python 3.11** | Backend + optional ML (AudioCraft works best on 3.11) |
| **FluidSynth** | Renders MIDI to WAV using `.sf2` soundfonts |
| **LAME** | Converts WAV to MP3 |

### Installing FluidSynth and LAME

- **Windows**: Download [FluidSynth](https://github.com/FluidSynth/fluidsynth/releases) and [LAME](https://lame.sourceforge.io/), add their folders to your system `PATH`.
- **macOS**: `brew install fluid-synth lame`
- **Linux**: `sudo apt install fluidsynth lame` (or your distro’s equivalent)

Verify from a terminal:

```bash
fluidsynth --version
lame --version
```

---

## Quick start (run locally)

### 1. Clone the repo

```bash
git clone https://github.com/btranTFT/MIDIremapANDgen.git
cd MIDIremapANDgen
```

### 2. Backend

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

Start the API (from the `backend` folder):

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8001
```

Leave this terminal open. Users should see:

- `Uvicorn running on http://0.0.0.0:8001`
- `[API] ML router mounted at /api/remaster_ml` (if ML deps are installed) or `ML router not available` (baseline-only)

### 3. Frontend

In a **second terminal**:

```bash
cd frontend
npm install
npm run dev
```

Then open **http://localhost:3000** in your browser.

### Optional: one-command development launchers

The repository also includes launchers that create the backend virtual environment,
install baseline dependencies, start both servers, and warn if FluidSynth or
LAME is missing.

Windows:

```powershell
.\scripts\start.ps1
# Add optional ML dependencies:
.\scripts\start.ps1 -InstallML
```

macOS/Linux:

```bash
bash scripts/start.sh
# Add optional ML dependencies:
INSTALL_ML=1 bash scripts/start.sh
```

---

## Project layout

```
MIDIremapANDgen/
├── backend/                 # FastAPI API + MIDI/audio pipeline
│   ├── src/
│   │   ├── api.py           # Main app, /api/remaster, soundfonts, health
│   │   ├── api_ml.py        # /api/remaster_ml, ML health, available soundfonts
│   │   ├── ml_inference.py  # MusicGen load + generate_with_chroma
│   │   ├── audio_renderer.py
│   │   ├── schema.py        # Validation, upload limits, safe filenames
│   │   ├── log_events.py    # Event logging for UI
│   │   ├── instrument_classifier.py
│   │   ├── instrument_mapper.py
│   │   ├── feature_extractor.py
│   │   ├── soundfonts/      # Per–soundfont .sf2 paths (snes, gba, nds, wii)
│   │   └── evaluation/      # Quantitative evaluation metrics
│   │       ├── melody_similarity.py  # Pearson correlation of pitch contours
│   │       ├── pics.py               # Pitch-Interval Contour Similarity (MIREX)
│   │       ├── onset_alignment.py    # Onset alignment F-measure (Bello 2005)
│   │       └── fad.py                # Fréchet Audio Distance (Kilgour 2019)
│   ├── tests/               # Unit + integration tests
│   │   ├── test_api.py      # API endpoint tests
│   │   ├── test_pics.py     # PICS metric tests
│   │   ├── test_fad.py      # FAD metric tests (no torch required)
│   │   ├── test_ml_checkpoint.py  # Checkpoint loading tests
│   │   └── conftest.py      # Shared fixtures (minimal MIDI)
│   ├── data/soundfonts/     # Runtime .sf2 files (snes, gba, nds, wii)
│   ├── requirements.txt    # Core Python deps for the baseline API
│   └── requirements-ml.txt # Optional Torch/torchaudio ML dependencies
├── frontend/                # React + Vite UI
│   ├── src/
│   │   ├── App.tsx          # Upload, mode toggle, soundfont pills, results
│   │   ├── main.tsx
│   │   ├── styles.css
│   │   ├── api.ts           # API client, health, request-id
│   │   ├── UploadPanel.tsx
│   │   ├── ResultPanel.tsx
│   │   ├── LogsPanel.tsx
│   │   └── ErrorBoundary.tsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts       # Port 3000, proxy to backend 8001
├── scripts/                 # Evaluation and benchmarking utilities
│   ├── run_evaluation.py    # RQ1: content-preservation metrics on a MIDI corpus
│   └── benchmark_runtime.py # RQ3: per-style wall-clock latency benchmarks
├── data/
│   └── eval_corpus/         # Open-licensed MIDI files for evaluation
├── MLtraining/              # Local MusicGen fine-tuning scripts + checkpoints
│   ├── musicgen_training_local.py      # SNES
│   ├── musicgen_training_*_local.py    # GBA, NDS, Wii; PS2 archived research
│   ├── requirements_local.txt
│   └── README.md            # Checkpoint naming, status, training notes
├── MLcolabtraining/         # Colab-oriented training scripts (same per–soundfont)
│   └── musicgen_training*.py
├── .gitignore
├── README.md                # This file
└── requirements.txt        # Root deps (includes backend/requirements.txt)
```

---

## Modes

- **Baseline**: MIDI → analysis & remap → FluidSynth → WAV → LAME → MP3. No ML; only backend `requirements.txt` and FluidSynth/LAME needed.
- **ML**: The baseline mapper remaps the uploaded MIDI, renders it with the selected SoundFont, and encodes an MP3. MusicGen Melody decodes that MP3 for conditioning and generates a full-length final MP3. Compatible checkpoints are optional.

---

## Evaluation & Testing

### Running tests

Frontend tests and the production build:

```bash
cd frontend
npm test
npm run build
```

Core backend tests run from `backend` with the venv active:

```bash
python -m pytest tests/ -v -m "not slow"

# Include slow tests (requires FluidSynth + LAME on PATH)
python -m pytest tests/ -v
```

The survey, prepared-audio, and objective-evaluation tests use optional audio
analysis dependencies. Install them into the backend Python 3.11 environment:

```bash
python -m pip install -r evaluation/requirements-evaluation.txt
```

### Evaluation metrics

The evaluation package (`backend/src/evaluation/`) implements four quantitative metrics:

| Metric | Module | What it measures | Research Question |
|--------|--------|-----------------|-------------------|
| **Pitch-Interval Contour Similarity (PICS)** | `pics.py` | Whether the melody's shape (up/down/same pattern) is preserved after remapping. Transposition-invariant. | RQ1 |
| **Melody Contour Similarity** | `melody_similarity.py` | Pearson correlation of raw pitch sequences (secondary check). | RQ1 |
| **Onset Alignment F-measure** | `onset_alignment.py` | Whether note timing is preserved (precision, recall, F-measure within a tolerance window). | RQ1 |
| **Fréchet Audio Distance (FAD)** | `fad.py` | Whether ML-generated audio statistically resembles real console-era recordings. Requires torch + torchaudio + a reference audio set. | RQ4 |

### Running the evaluation corpus

From the repo root with the backend venv active:

```bash
# Run content-preservation metrics on all styles
python scripts/run_evaluation.py --corpus data/eval_corpus

# Specific styles, with CSV output
python scripts/run_evaluation.py --corpus data/eval_corpus --styles snes gba --output results/eval.csv

# Runtime benchmarks
python scripts/benchmark_runtime.py --corpus data/eval_corpus --styles snes
```

The evaluation runner computes PICS, Pearson melody similarity, and onset F-measure for each MIDI file × style pair, and prints a per-style summary table.

---

## Optional: ML generation

To use the **ML** mode in the app:

1. **Python 3.11** is recommended (AudioCraft compatibility).
2. Install the optional ML dependencies:
   ```bash
   cd backend
   pip install -r requirements-ml.txt
   pip install git+https://github.com/facebookresearch/audiocraft.git
   ```
   AudioCraft remains a separate source installation because it is not a core
   backend dependency.
3. Run the backend with that Python:  
   `py -3.11 -m uvicorn src.api:app --host 0.0.0.0 --port 8001`
4. Fine-tuned checkpoints such as `best_model_snes.pt` may be placed in `MLtraining/` as described in [MLtraining/README.md](MLtraining/README.md). They are optional; the base melody model works without a checkpoint.

In the frontend, select **ML (MusicGen)**, upload a MIDI file, and select a soundfont. The generated length follows the remapped MP3; longer audio uses extended generation and may take substantially more time and memory. The remapped MIDI and conditioning MP3 can be downloaded from the result. LAME is required for MP3 encoding and decoding.

Extended generation uses an 18-second continuation stride by default. Set `MUSICGEN_EXTEND_STRIDE=24` to test a larger stride on long files; this can reduce generation time, with a possible slight loss of continuity at extension boundaries. The stride never shortens the output, which remains matched to the full conditioning MP3 duration. Job metadata reports phase timings and a generation realtime factor (`MusicGen seconds / output-audio seconds`; values below 1 are faster than realtime).

CUDA autocast defaults to `MUSICGEN_AUTOCAST_DTYPE=fp16`. FP16 is the recommended default for this AudioCraft/MusicGen Melody path because some fused CUDA LSTM kernels do not support BF16. BF16 is experimental and must be explicitly opted into with `MUSICGEN_AUTOCAST_DTYPE=bf16`; `none` disables autocast. If an explicit BF16 run hits a recognized BF16 CUDA-kernel error, it retries once with FP16 and records the fallback in provenance and logs.

For a reproducible real-GPU benchmark, run from the repository root in an environment with CUDA-enabled PyTorch, AudioCraft, FluidSynth, LAME, and the selected checkpoint installed. The default performs an unmeasured warm-up generation for each stride, then records one measured generation. Compare the default and larger stride with:

```bash
python scripts/benchmark_ml.py path/to/input.mid --soundfont nds --checkpoint checkpoints/best_model_nds.pt --extend-stride 18 24 --output-dir results/ml-benchmark
```

Replace `path/to/input.mid` with the MIDI to benchmark. The script writes conditioning assets, generated WAV/MP3 files, and `benchmark_results.json` to the output directory. It records preprocessing, lock, load, generation, encoding, total, and realtime-factor metrics per stride; warm-up time is recorded separately and excluded from measured total time.

Checkpoints must match the configured MusicGen Melody architecture. An incompatible checkpoint fails with `CHECKPOINT_INCOMPATIBLE`; retrain it from the same Melody architecture. For testing only, set `MUSICGEN_ALLOW_BASE_FALLBACK=true` to use the base Melody model instead, with a warning and explicit provenance.

Training (local or Colab) is documented in `MLtraining/` and uses the scripts in `MLtraining/` and `MLcolabtraining/`.
PS2 training scripts and existing assets remain as historical research material;
PS2 is not a supported runtime soundfont or ML checkpoint style.

---

## Root `requirements.txt`

The repo includes a root **requirements.txt** that pulls in backend dependencies (`-r backend/requirements.txt`). Install from repo root with `pip install -r requirements.txt` for the API; for ML training, use `MLtraining/requirements_local.txt` in that folder.

**Notable dependencies**: `numpy`, `scipy` (for FAD matrix computation), `mido` (MIDI parsing). ML-specific deps (`torch`, `torchaudio`, `audiocraft`) are optional — see the ML section above.

---

## Ports

- **Frontend**: 3000 (configurable via `VITE_PORT` env var or `vite.config.ts`)  
- **Backend**: 8001 (configurable via `PORT` env var or uvicorn `--port`)

The frontend proxies `/api`, `/download`, and `/health` to the backend (see `frontend/vite.config.ts`).

---

## Environment Variables

### Creating .env files

Create `.env.example` files in `backend/` and `frontend/` directories as templates (these should be committed to git). Then copy to `.env` for local use (`.env` files are gitignored).

**`backend/.env.example` content:**
```bash
# Backend Environment Variables
# Copy this file to .env and adjust values for your environment

# CORS Configuration (production: set to your frontend URL)
# Comma-separated list of allowed origins
# Default: http://localhost:3000,http://127.0.0.1:3000 (dev only)
# Security: Never use "*" with credentials enabled
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

# Backend Port (default: 8001)
# PORT=8001

# Build Mode (set to "commercial" to disable GPL soundfonts)
# BUILD_MODE=

# ML Configuration (optional, only needed for ML mode)
# MUSICGEN_CHECKPOINT_PATH=path/to/checkpoint/{soundfont}.pt
# MUSICGEN_MELODY_MODEL_NAME=facebook/musicgen-melody
# MUSICGEN_ALLOW_BASE_FALLBACK=false
# MUSICGEN_DEVICE=cuda
# MUSICGEN_TOP_K=250
# MUSICGEN_TOP_P=0.0
# MUSICGEN_TEMPERATURE=1.0
# MUSICGEN_EXTEND_STRIDE=18
# MUSICGEN_AUTOCAST_DTYPE=fp16
```

**`frontend/.env.example` content:**
```bash
# Frontend Environment Variables
# Copy this file to .env and adjust values for your environment

# Backend API Base URL
# Default: http://localhost:8001 (for local development)
# Production: Set to your backend URL
VITE_API_BASE=http://localhost:8001

# Frontend Port (default: 3000)
# VITE_PORT=3000
```

### Backend

Create `backend/.env` (copy from `backend/.env.example` or use the template above).
The backend loads it automatically with `python-dotenv`; system environment
variables are also supported.

Environment variables:

- **`CORS_ORIGINS`**: Comma-separated allowed origins (default: localhost only).  
  **Production**: Set to your frontend URL(s), e.g. `CORS_ORIGINS=https://your-app.example.com`  
  **Security**: Never use `"*"` with credentials enabled. The backend will reject `"*"` and fall back to localhost-only.

- **`PORT`**: Backend port (default: 8001)

- **`BUILD_MODE`**: Set to `"commercial"` to disable GPL soundfonts

- **ML config** (optional): `MUSICGEN_CHECKPOINT_PATH`, `MUSICGEN_MELODY_MODEL_NAME`, `MUSICGEN_ALLOW_BASE_FALLBACK`, `MUSICGEN_DEVICE`, `MUSICGEN_TOP_K`, `MUSICGEN_TOP_P`, `MUSICGEN_TEMPERATURE`, `MUSICGEN_EXTEND_STRIDE`, `MUSICGEN_AUTOCAST_DTYPE`. The melody model is used for MIDI-conditioned generation; the default continuation stride is 18 seconds and CUDA autocast defaults to recommended FP16.

**Example `backend/.env`:**
```bash
# CORS: Production - set to your frontend URL
CORS_ORIGINS=https://your-app.example.com

# Optional ML config
MUSICGEN_DEVICE=cuda
# Optional model selection:
# MUSICGEN_MELODY_MODEL_NAME=facebook/musicgen-melody
```

### Frontend

Create `frontend/.env` (copy from `frontend/.env.example` or use the template above).

**Note**: Vite automatically loads `.env` files. Restart the dev server after creating/editing `.env`.

Environment variables:

- **`VITE_API_BASE`**: Backend API URL (default: `http://localhost:8001`)  
  **Production**: Set to your backend URL, e.g. `VITE_API_BASE=https://api.your-app.example.com`

- **`VITE_PORT`**: Frontend dev server port (default: 3000)

**Example `frontend/.env` for production:**
```bash
VITE_API_BASE=https://api.your-app.example.com
```

**Note**: Vite requires the `VITE_` prefix for env vars exposed to client code.

### Browser MIDI support

The MIDI keyboard panel uses the Web MIDI API when the browser supports it.
The browser must have permission to access MIDI devices, and browser MIDI
requires HTTPS when the app is not running on `localhost`. The current panel
provides browser audio preview and MIDI input detection; it does not yet
provide exact SoundFont playback or MIDI recording. Those are future
improvements tracked in [docs/improvement-roadmap.md](docs/improvement-roadmap.md).

### Installing dependencies

For the baseline app, install the core backend and frontend dependencies:

```bash
cd backend
python -m venv venv
# Activate the venv, then:
pip install -r requirements.txt
cd ../frontend
npm install
```

For optional ML support, install the ML requirements and AudioCraft source
package after the baseline requirements:

```bash
cd backend
pip install -r requirements-ml.txt
pip install git+https://github.com/facebookresearch/audiocraft.git
```

The startup scripts perform the baseline installation by default. To request
ML installation, use `INSTALL_ML=1 bash scripts/start.sh` on macOS/Linux or
`.\scripts\start.ps1 -InstallML` on Windows.

---

## Production Deployment

### Backend

1. Set `CORS_ORIGINS` to your frontend domain(s):
   ```bash
   export CORS_ORIGINS=https://your-app.example.com
   ```

2. Run with production settings:
   ```bash
   python -m uvicorn src.api:app --host 0.0.0.0 --port 8001 --workers 4
   ```

3. Use a reverse proxy (nginx, Caddy) for HTTPS and static file serving.

4. Ensure FluidSynth and LAME are installed on the server.

### Frontend

1. Set `VITE_API_BASE` to your backend URL:
   ```bash
   export VITE_API_BASE=https://api.your-app.example.com
   ```

2. Build:
   ```bash
   npm run build
   ```

3. Serve `dist/` with a static server (nginx, Caddy, Vercel, Netlify, etc.).

**Security**: In production, ensure:
- CORS only allows your frontend domain (never `"*"`)
- Backend is behind HTTPS
- File upload limits are enforced (default: 50 MB)
- Temp files are cleaned up (automatic cleanup runs every 5 minutes)

---

## Troubleshooting

### FluidSynth or LAME not found

**Symptoms**: Audio rendering fails, backend logs show "FluidSynth not found" or "LAME not found"

**Solutions**:
- **Windows**: Add FluidSynth and LAME folders to system `PATH`. Restart terminal/IDE after adding.
- **macOS/Linux**: Install via package manager (`brew install fluid-synth lame` or `apt install fluidsynth lame`)
- Verify: Run `fluidsynth --version` and `lame --version` from terminal

### ML mode unavailable

**Symptoms**: ML button disabled, backend logs show "ML router not available"

**Solutions**:
- Install optional packages: `pip install -r requirements-ml.txt`, then install AudioCraft from source (see [Optional: ML generation](#optional-ml-generation))
- Check backend logs for import errors
- Verify AudioCraft installation: `python -c "from audiocraft.models import MusicGen; print('OK')"`
- ML mode works without checkpoints (uses base MusicGen model), but checkpoints improve style matching

### CORS errors in browser

**Symptoms**: Browser console shows "CORS policy" errors, requests fail

**Solutions**:
- **Local dev**: Ensure backend `CORS_ORIGINS` includes `http://localhost:3000`
- **Production**: Set `CORS_ORIGINS` to your exact frontend URL (protocol + domain + port if non-standard)
- Never use `"*"` with credentials enabled (security risk)

### Backend not reachable

**Symptoms**: Frontend shows "Backend not reachable on http://localhost:8001"

**Solutions**:
- Verify backend is running: `curl http://localhost:8001/health`
- Check `VITE_API_BASE` matches backend URL and port
- If using custom port, update both backend (uvicorn `--port`) and frontend (`VITE_API_BASE`)
- Check firewall/antivirus isn't blocking port 8001

### Port already in use

**Symptoms**: "Address already in use" error when starting backend/frontend

**Solutions**:
- Find process using port: `lsof -i :8001` (macOS/Linux) or `netstat -ano | findstr :8001` (Windows)
- Kill process or use different port (update env vars accordingly)

### Temp directory grows large

**Symptoms**: `backend/temp_uploads` directory uses lots of disk space

**Solutions**:
- Cleanup runs automatically every 5 minutes (deletes workspaces older than 1 hour)
- If over 500 MB, cleanup deletes oldest workspaces until under 400 MB
- Manual cleanup: `rm -rf backend/temp_uploads/*` (Linux/macOS) or delete folder contents (Windows)
- Ensure background cleanup task is running (check backend logs on startup)

### MIDI parsing timeout

**Symptoms**: Error "MIDI file parsing timed out" after 30 seconds

**Solutions**:
- File may be corrupt or extremely complex
- Try a simpler/shorter MIDI file
- Check file isn't malformed (open in a MIDI editor)

### Slow ML generation

Full-length generation can take considerable time and memory, especially on CPU.
Check GPU availability or try Baseline mode for long files.

---

## Audit status

As of the latest repository audit:

- Frontend unit tests and the production TypeScript/Vite build pass.
- Backend audit run: 283 tests pass, 5 survey-FAD tests fail in a baseline environment without Torch/embedding support, and 4 slow tests are deselected.
- Core backend tests should be run from `backend` with the project virtual environment active.
- Audio-survey and objective-evaluation tests require `evaluation/requirements-evaluation.txt` plus external audio tools such as FFmpeg and LAME when the relevant tests execute them.
- SNES, GBA, NDS, and Wii are the supported runtime soundfonts. PS2 scripts and assets are historical research material, not a runtime style.
- ML checkpoints are optional. The base MusicGen Melody model can run when no compatible checkpoint is found.
- The ML API includes asynchronous job submission and status polling; submitted-job state is currently in-process and is not durable across backend restarts.

See [docs/improvement-roadmap.md](docs/improvement-roadmap.md) for planned work.

---

## License and attribution

Soundfonts in `backend/data/soundfonts/` may have their own terms; ensure you have the right to use and redistribute them.  
ML mode uses [Meta’s AudioCraft / MusicGen](https://github.com/facebookresearch/audiocraft).
