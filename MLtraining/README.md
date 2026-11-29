# ML Training Checkpoints

Fine-tuned MusicGen checkpoints are optional and are kept locally, not committed to the repository.

## File naming convention

Each checkpoint must be named according to its target soundfont:

- `best_model_snes.pt` - SNES (Super Nintendo) soundfont model
- `best_model_gba.pt` - GBA (Game Boy Advance) soundfont model
- `best_model_nds.pt` - NDS (Nintendo DS) soundfont model
- `best_model_wii.pt` - Wii soundfont model

The PS2 training scripts remain available as archived research material, but
PS2 checkpoints are not supported by the runtime.

## How it works

For each soundfont, the backend searches these locations in order and uses the
first existing regular file:

1. `MUSICGEN_CHECKPOINT_PATH`, if set. The `{soundfont}` placeholder is replaced
   with the selected soundfont, for example `D:\models\best_model_{soundfont}.pt`.
2. `MLtraining/checkpoints/best_model_{soundfont}.pt`
3. `MLtraining/best_model_{soundfont}.pt`
4. `checkpoints/best_model_{soundfont}.pt`
5. `MLtraining/best_model.pt` (legacy SNES fallback only)

An override without the placeholder explicitly selects the same file for each
soundfont. A missing override or a directory is skipped in favor of the next
location. If no checkpoint exists, the base MusicGen model remains available.
Models are loaded lazily and fine-tuned engines are isolated by soundfont.

`/api/ml/health?soundfont=nds` reports checkpoint availability and path, whether
the currently selected checkpoint is loaded in a cached engine, and whether
discovery would fall back to the base model or an explicit fallback has occurred.
Generation metadata also reports these fields; its `fallback_to_base` reflects
whether weights were actually loaded for that generation.

Checkpoint keys and tensor shapes must match the selected Melody architecture.
An incompatible checkpoint fails with `CHECKPOINT_INCOMPATIBLE` and must be
retrained from the same Melody model. Set `MUSICGEN_ALLOW_BASE_FALLBACK=true`
only when deliberately testing with base Melody weights; the warning and
fallback are recorded in the result.

## Training new models

When training a new model for a soundfont:

1. Fine-tune MusicGen on audio samples from that console
2. Save the language model weights as `best_model_{soundfont}.pt`
3. Place the checkpoint in one of the locations above
4. Request that soundfont in ML mode; no checkpoint is required to use the base model

## Technical details

- Melody model: `facebook/musicgen-melody` for MIDI-conditioned generation;
  `MUSICGEN_MELODY_MODEL_NAME` can override it with a compatible melody model
- Checkpoint contains: Language model state dict only
- Backend validates all checkpoint keys and tensor shapes before applying weights
  via `lm.load_state_dict()`.
- Base-model inference engines are shared across soundfonts; checkpoint-backed
  engines are isolated by soundfont.

## Installing ML dependencies

Baseline backend installation intentionally excludes PyTorch:

```bash
cd backend
pip install -r requirements.txt
```

Install optional ML dependencies separately:

```bash
pip install -r requirements-ml.txt
pip install git+https://github.com/facebookresearch/audiocraft.git
```

The development launchers keep this opt-in: use `INSTALL_ML=1` with
`scripts/start.sh` or `scripts/start.ps1 -InstallML`.
