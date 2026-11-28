# FakeGuard 1.2 - AI fake-content detection with blockchain integrity records

Detects likely AI-generated **text, images and video**, explains the result, fingerprints content with **SHA-256**
and anchors the fingerprint in a **Solidity contract on a local Ganache chain** (Web3.py). Streamlit UI,
SQLite, **email + password login**, roles, admin dashboard, history, PDF reports. CPU-only, 8 GB RAM friendly.

## What changed in 1.2 - free-tier detection APIs + data-driven weighting
- **Sapling** (text) and **Sightengine** (images; optionally video frames) are supported as extra ensemble members.
  Create free accounts, paste keys into `.env` (`SAPLING_API_KEY`, `SIGHTENGINE_API_USER/SECRET`), restart. Without keys
  nothing is sent anywhere. With keys, your content is sent to those providers - check their free-tier limits and terms.
  Video frames cost one API operation each; `EXTERNAL_VIDEO_FRAMES=0` (default) disables it, e.g. set 4-6 to enable.
  **The request/response formats follow the providers' public docs but I could not call the live services**; tests use
  simulated responses. If a call fails, System check shows the exact error and the provider is skipped (never invented).
- **Weights learned from your data**: `scripts/evaluate.py` now scores each detector separately, sets weights
  (chance-level detectors get 0) and the threshold, and `--save` stores them. This is the dependable way to "make it
  accurate" for your content: bad detectors are dropped, good ones dominate.

## What changed in 1.1
- Login by **email + password** (v1.0 databases are backed up as `*.old-<time>` and a fresh one is created).
- **Model ensembles** (averaged; a model that fails is skipped with a visible warning) instead of one model.
- **Evidence-based results**: verdict banner, per-model table, model-agreement, passage-level text highlighting,
  image metadata inspection (generator signatures) + ELA heatmap, video frame timeline + most suspicious frames.
- **No fake verdicts**: if no AI model can run, the result is `INCONCLUSIVE` (the old low-quality fallback score was
  the likely reason for "not proper" results). A **System check** page and `download_models.bat` show exactly which
  model fails and why.
- **Calibration** on your own labelled data (`scripts/evaluate.py --save`) to tune the decision threshold.

## What is real (and what is not)
| Part | Implementation |
|---|---|
| Text AI | `openai-community/roberta-base-openai-detector` + `Hello-SimpleAI/chatgpt-detector-roberta` (Hugging Face Hub), run on ~150-word passages |
| Image AI | `umm-maybe/AI-image-detector` + `Organika/sdxl-detector` (Hugging Face Hub) |
| Video AI | up to `MAX_VIDEO_FRAMES` evenly sampled frames -> image ensemble -> 0.6*mean + 0.4*p90 |
| Metadata evidence | PNG text chunks / EXIF / raw bytes searched for generator strings (Stable Diffusion WebUI parameters, ComfyUI, Midjourney, Firefly, IPTC `trainedAlgorithmicMedia`, ...). A hit forces score >= 97. Absence proves nothing. |
| Optional APIs | Sapling AI detector (text), Sightengine `genai` (image/video frames) - need your own free-tier keys |
| Fallback | Only if *no* model runs: weak stylometric / OpenCV heuristics, shown as `INCONCLUSIVE` |
| Blockchain | Real signed transactions to `ContentRegistry.sol` (solc 0.8.19, EVM paris). Nothing simulated. |

### Accuracy - read this
I could not run the neural models or measure accuracy while building this, so **no accuracy figure is claimed**.
Published detectors are imperfect: they weaken on edited/paraphrased text, short text, newer LLMs and unseen image
generators, and can flag genuine content. The score is the models' averaged output, **not a calibrated probability**.
To get the most reliable behaviour on *your* data:
1. Run `download_models.bat` / System check until all 4 models show OK.
2. Collect >= 50 real and >= 50 AI samples per type, then run
   `python scripts\evaluate.py --kind image --real DIR --fake DIR` (also `text`, `video`) to see accuracy/precision/recall.
3. Add `--save` to store per-detector weights and the best threshold in `data/calibration.json`; the app then uses them (weights in the ensemble, threshold for LOW/MEDIUM/HIGH).
   (Bands are threshold-15 / threshold+15; default threshold 50.) Evaluate on files not used for tuning.
4. Swap or add models via `TEXT_MODELS` / `IMAGE_MODELS` in `.env` (comma-separated Hugging Face model IDs whose
   labels contain e.g. Fake/Real, AI/Human, artificial/human, ChatGPT/Human; unknown labels are rejected, not guessed).

## Install (Windows 10/11, Python 3.10-3.12, Node.js LTS)
1. `install.bat` - venv, CPU PyTorch, dependencies, asks for the admin **email**, prints the admin password once,
   downloads the models (1-2 GB) and self-tests them. Read its [OK]/[FAIL] lines.
2. `setup_ganache.bat` (once) - `npm install -g ganache`.
3. `start_ganache.bat` - leave open. Copy **one private key** from its output into `CHAIN_PRIVATE_KEY` in `.env`.
4. `deploy_contract.bat` - downloads solc 0.8.19, compiles, deploys (re-run after restarting Ganache).
5. `run.bat` - http://localhost:8501. Sign in with the admin email and password.

Steps 2-4 are optional; without them anchoring shows a clear error and everything else works.
Ganache is no longer actively maintained but still installs via npm; any dev node on `WEB3_PROVIDER_URL`
(Hardhat node, Anvil) works with the same code.

## Accounts
Register with email + password (min 8 chars); admins manage users. **No verification or password-reset emails are
sent** (that needs an SMTP server); admins reset passwords in the dashboard. Set `ALLOW_REGISTRATION=false` to
disable self-registration. Passwords: PBKDF2-HMAC-SHA256, 200k iterations, per-user salt; lockout after 5 failures.

## Configuration (.env, git-ignored)
See `.env.example`. `HF_TOKEN` is optional: with `DETECTOR_BACKEND=auto` the Hugging Face hosted API is tried first
(free-tier limits; endpoint in `HF_API_BASE`; a failing model/endpoint is paused for 5 minutes) then local models.

## Using it
Analyze -> verdict, score, per-model results, evidence -> optional **Anchor on blockchain** -> **PDF report**.
Verify -> recompute SHA-256 of a file/text and check local DB + chain. System check -> model/chain status.
Admin -> stats, users, all history, CSV export. Note: analysed text is stored in the local SQLite DB (for highlighting).

## Tests (`run_tests.bat`, 87 tests)
Simulated HTTP: Sapling/Sightengine parsing, errors, cooldowns, weights, evaluate.py logic.
Real: hashing, auth, DB (+migration), risk/calibration, detectors' fallbacks, metadata evidence, pipeline, PDF.
Logic with stand-ins (not real inference): ensemble/verdict logic with stubbed models, every Streamlit page against a
stubbed Streamlit, blockchain client against an in-memory fake web3. Real-environment tests (skipped if unavailable):
`test_blockchain.py` (Ganache + web3 + py-solc-x + key), `test_models_real.py` (`RUN_MODEL_TESTS=1`).

## Layout
`app.py` UI | `fakeguard/` (config, db, auth, hashing, models, detectors/, risk, selfcheck, pipeline, blockchain, report) |
`contracts/` | `scripts/` (deploy, init_env, download_models, evaluate) | `tests/`
