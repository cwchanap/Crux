# Drum Transcription API

A FastAPI-based service for transcribing drum audio to MIDI using TensorFlow 2.x, optimized for Cloudflare Workers deployment.

## Features

- 🎵 Upload MP3/WAV/M4A/FLAC audio files
- 🥁 Automatic drum transcription to MIDI
- 📊 Real-time job status tracking
- 💾 MIDI file download
- 🚀 Cloudflare Workers ready
- 🎨 Modern web UI

## Quick Start

### Local Development

1. Install dependencies using `uv`:
```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync --locked
```

2. Run the development server:
```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

3. Open http://localhost:8000 in your browser

## Generate a DTX package from audio

The `crux` client runs on Linux and Windows. A `linux/amd64` Docker container runs
Spleeter four-stem separation and MuScriptor medium in float32 on CUDA or CPU.
For CUDA on Linux, use an NVIDIA driver that supports CUDA 12.1 and the NVIDIA
Container Toolkit. For CUDA on Windows, use Docker Desktop with its WSL 2 backend
and NVIDIA GPU support. On Linux, Docker bind mounts must preserve the host user's UID and GID.

Build and tag an image from the Crux checkout using BuildKit.

```sh
revision=$(git rev-parse HEAD)
docker buildx build --load --platform linux/amd64 -f Dockerfile.transcribe \
  --build-arg CRUX_SOURCE_REVISION="$revision" \
  -t "crux-transcribe:$revision" -t crux-transcribe:local .
uv tool install ./client
```

Request access to [MuScriptor medium](https://huggingface.co/MuScriptor/muscriptor-medium)
and set `HF_TOKEN` in the client process environment before the first run. The token
needs read access to the gated repository. Docker forwards the environment variable by
name. Both verified model caches can be reused with `HF_TOKEN` unset.

```sh
crux transcribe "song.m4a" --runtime docker --output "./out/song"
```

To build the CPU image and launch both models on CPU, run these commands from the checkout.

```sh
docker buildx build --load --platform linux/amd64 -f Dockerfile.transcribe \
  --build-arg CRUX_SOURCE_REVISION="$(git rev-parse HEAD)" \
  --build-arg CRUX_TRANSCRIBE_DEVICE=cpu -t crux-transcribe:cpu .
crux transcribe "song.m4a" --device cpu --output "./out/song"
```

The CPU image uses pinned CPU PyTorch and TensorFlow wheels with the same model
checkpoints. Local CPU execution may take longer than CUDA, especially for long tracks.

MP3 and M4A are supported. Supply `--bpm` to set a fixed tempo or allow the worker to
estimate it from the mix. A failed estimate uses 120 BPM and records a warning. Use
`--image` to select a specific local tag. A development checkout exposes the same
command through `uv run crux transcribe`.

Pass a new or empty output directory. The five playable files appear beside `package.zip`,
which contains them at its root. `run.json` records the inputs, model and converter
identities, tempo, warnings and stage outcomes. `pipeline.log` records worker output.

DTXWeb's editor honors the chart's UTF-8 BOM when importing a folder. For browser
acceptance, extract `package.zip` from a Japanese-titled input such as `紅蓮華.mp3`
and use **Import Folder** in `/editor`. Verify that `chart.dtx` opens with the exact
title `紅蓮華`, renders the chart, and advances the preview with BGM.

At the pinned DTXWeb revision `2e5c1328`, a folder with one chart imports into the
workspace without opening the chart. **Switch DTX** appears for workspaces with
multiple charts. The separate ZIP parser reads `set.def` as UTF-8 and can garble the
chart title by decoding `chart.dtx` as Shift-JIS.

The persistent cache is under `${XDG_CACHE_HOME:-$HOME/.cache}/crux` on Linux or
`%LOCALAPPDATA%\crux` on Windows. For a Spleeter inventory mismatch, move the
`models/spleeter` directory out of that cache before rerunning with the token set.
The worker verifies the downloaded files and uses temporary storage for Hugging Face staging.

The Docker build and a compatible Colab worker can both run
`sh runtime/transcribe/bootstrap.sh` for CUDA or `sh runtime/transcribe/bootstrap.sh cpu`
for CPU. Both install the two Python environments from the committed pins.
For a different writable prefix, set `CRUX_RUNTIME_ROOT` and point
`CRUX_SPLEETER_PYTHON` at that prefix's `spleeter/bin/python`. The worker also needs
FFmpeg, FFprobe, libsndfile and Node.js 22.

### Authorize Google Colab

1. Enable the Colab API in a Google Cloud project and configure its OAuth consent
   screen. For an external app in Testing, add the Google account that will run
   Crux to the project's test users. Create a Desktop OAuth client and download
   its JSON file. [Colab API](https://developers.google.com/colab/api/reference/rest)
   · [Google desktop OAuth](https://developers.google.com/identity/protocols/oauth2/native-app)
2. Install the optional Colab dependencies and start authorization. Use your own
   Desktop OAuth client file path.

   ```sh
   uv tool install './client[colab]'
   crux colab auth --oauth-client ./desktop-oauth.json
   ```

   From a full Crux checkout, use
   `uv run --extra colab crux colab auth --oauth-client ./desktop-oauth.json`.
   You can also set `COLAB_OAUTH_CLIENT_ID` and `COLAB_OAUTH_CLIENT_SECRET` in the
   CLI's environment using values from the same Desktop client and run `crux colab auth`.
   When supplied, `--oauth-client` takes precedence.
3. Sign in through the browser opened by Crux and grant Colab access. Google sends
   the browser back to the CLI through a loopback address. Authorization uses no
   Colab runtime or GPU capacity.

Use `crux colab auth --no-browser` to print the sign-in URL and open it in your
browser manually. If the CLI runs on another machine, use
`crux colab auth --no-browser --port 8765` and forward local port `8765` from
your browser's machine to `127.0.0.1:8765` on the CLI host.

After authorization, Crux prints the path to the credential cache on the host
running the CLI. The default is `${XDG_CONFIG_HOME:-$HOME/.config}/crux/colab-credentials.json`
on Linux and macOS or `%LOCALAPPDATA%\crux\colab-credentials.json` on Windows. Use
`--credentials` to select a different cache. Each `auth` run requests a fresh
authorization and replaces the cache only on success. Keep both OAuth files private.

### Check access to a Colab runtime

Use the same Desktop OAuth client and credentials cache as `auth`.

```sh
crux colab check --oauth-client ./desktop-oauth.json
```

With both OAuth environment variables set, run `crux colab check`. If the cache
is missing, `check` can also open the browser for authorization.

`check` verifies eligibility for a Colab T4 with standard memory, creates one
disposable runtime, checks Jupyter execution and password input, and confirms
release. Docker remains the available runtime for audio transcription.

The check uses your account's Colab GPU capacity and can take several minutes while
Google prepares the runtime. Crux reports the allocation identity before submitting
the request and attempts to release its runtime after success, failure, or Ctrl-C.
If Google does not confirm release, Crux reports the known identities and the
authenticated cleanup step. The check generates its own dummy password for the
Jupyter exchange.

## API Endpoints

### Upload Audio for Transcription
```
POST /api/transcribe
Content-Type: multipart/form-data
Body: file (audio file)

Response:
{
  "job_id": "uuid",
  "message": "Job created successfully",
  "status_url": "/api/jobs/{job_id}"
}
```

### Check Job Status
```
GET /api/jobs/{job_id}

Response:
{
  "job_id": "uuid",
  "status": "pending|processing|completed|failed",
  "progress": 0-100,
  "result_url": "/api/jobs/{job_id}/download",
  "error": null
}
```

### Download MIDI Result
```
GET /api/jobs/{job_id}/download

Response: MIDI file download
```

### List All Jobs
```
GET /api/jobs?limit=10&offset=0

Response:
{
  "total": 100,
  "jobs": [...],
  "limit": 10,
  "offset": 0
}
```

## Architecture

The system uses a hybrid architecture:

1. **API Layer** (Cloudflare Workers)
   - Handles HTTP requests
   - Manages job queue
   - Serves static files

2. **Processing Layer** (Separate Service)
   - Runs TensorFlow model
   - Processes audio files
   - Generates MIDI output

3. **Storage Layer** (Cloudflare KV/D1)
   - Stores job metadata
   - Caches MIDI results

## Deployment to Cloudflare Workers

1. Install Wrangler CLI:
```bash
npm install -g wrangler
```

2. Configure your Cloudflare account:
```bash
wrangler login
```

3. Create KV namespace:
```bash
wrangler kv:namespace create "JOBS_KV"
```

4. Update `wrangler.toml` with your KV namespace ID

5. Deploy:
```bash
wrangler publish
```

## Configuration

### Environment Variables

- `STORAGE_TYPE`: "local" or "cloudflare_kv" (default: "local")
- `CLOUDFLARE_ACCOUNT_ID`: Your Cloudflare account ID
- `CLOUDFLARE_KV_NAMESPACE`: KV namespace ID
- `CLOUDFLARE_API_TOKEN`: API token for KV access

### Model Configuration

The drum transcription uses a simplified onset detection approach with:
- Sample rate: 16kHz
- Mel-spectrogram features: 229 bands
- Frequency range: 30-8000 Hz

## Development

Use the [fixed30 chart fidelity audit](docs/benchmark/chart-fidelity.md) to inspect timing and possible chart omissions against the original recordings.
Use the [clean excerpt workflow](docs/benchmark/clean-excerpts.md) for versioned references, recording splits and listening review.
Restore [pinned private datasets](docs/benchmark/hub-dataset.md) by commit and manifest hash for reproducible Colab experiments.

Benchmark reports can be published to an MLflow tracking server; see [docs/benchmark/mlflow.md](docs/benchmark/mlflow.md).

### Running Tests
```bash
uv run pytest
```

### Code Formatting
```bash
uv run ruff check .
uv run ruff format --check src tests client
uv run pylint --errors-only src client/src
uv run ruff format src tests client
```

Ruff format is the only formatter. Full-warning Pylint (`uv run pylint src/app src/cli`) remains advisory.

## Technical Stack

- **FastAPI**: Modern web framework
- **TensorFlow 2.x**: ML framework
- **Librosa**: Audio processing
- **Pretty-MIDI**: MIDI generation
- **Cloudflare Workers**: Edge deployment
- **UV**: Package management

## Limitations

- Maximum file size: 50MB
- Supported formats: MP3, WAV, M4A, FLAC
- Processing time: ~10-30 seconds per minute of audio

## License

MIT
