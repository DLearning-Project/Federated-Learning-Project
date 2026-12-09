# Federated Learning Explorer

**ECE 425/525 Visual AI final project, Team P12, University of Arizona.**
Team: Bryn Neal, Nhi Nguyen, Sai Piratla.

- **Live site:** [TODO: frontend URL after the Vercel deploy]
- **Demo video:** [TODO: video link]
- **Report:** [TODO: PDF link, if shared]

Federated learning (FL) lets many devices or organizations train one shared model without pooling their raw data, but the idea is hard to grasp from equations alone. Federated Learning Explorer is an interactive web app that teaches it through three hands-on modules:

- **Language models:** how LoRA adapters and FLoRIST-inspired singular value thresholding trade communication cost against aggregation accuracy.
- **Underwater acoustics:** how listening stations train a PANN MobileNetV2 vessel detector with FedAvg without sharing recordings. Learners compute live spectrograms of real ship recordings and compare centralized and federated training runs, across Beginner, Intermediate and Advanced levels.
- **Hardware-aware learning:** how device time, energy and bandwidth shape federated training.

It has a React + TypeScript frontend and a FastAPI backend that runs small, bounded calculations.

![The acoustics module's spectrogram explorer: a real test-split recording processed live on the server, with the score each trained model gave it](docs/images/acoustics-explorer.png)

*The acoustics module's spectrogram explorer: a real QiandaoEar22 test recording, its log-Mel spectrogram computed live for the chosen preset, and the score each trained model gave that window.* [TODO: add a screenshot of each other module, or replace with one overview image.]

**What is real and what is illustrative:**

- **Real computation:** the acoustics spectrogram explorer reads real QiandaoEar22 recordings (45 committed test-split clips), resamples them, and computes the Mel spectrogram on the server for the exact settings you choose (labeled "measured" in the UI). The FedAvg weighting and LoRA/hardware calculators are exact formulas, not trained models.
- **Measured training results:** the acoustics module shows a PANN MobileNetV2 vessel detector trained offline on a GPU, centralized and with FedAvg across 3 simulated stations (IID and by recording day). The page loads saved results; nothing is trained in a request.
- **Illustrative:** the language-model fine-tuning and device profiles are estimates. Anything labeled "illustrative" in the UI is not a measurement.
- **Other limits:** no database and no authentication. Settings and results live only in browser memory (the server stores nothing): they survive moving between pages but reset when you refresh.

## Setup

Prerequisites: **Node.js 18+** (tested with 20) and **Python 3.10+**.

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # optional; defaults work for local dev
uvicorn app.main:app --reload --port 8000
```

### Frontend (in a second terminal)

```bash
cd frontend
npm install
cp .env.example .env                 # optional; defaults to http://localhost:8000
npm run dev
```

### Try it (about 1 minute)

1. Start the backend and frontend as above and open http://localhost:5173.
2. Open **Underwater acoustics** in the sidebar, choose **2. Intermediate** in the level bar, and find card **I1 Spectrogram explorer**.
3. Change the **Preset** (for example PANN default, then Engine tones). The backend recomputes the spectrogram, and the model input size and server time update.
4. The **Recording** menu offers 45 curated 3-second windows from the test split, each with the trained models' scores. Their audio is committed (`backend/app/data/acoustics_clips/`, 27 MB, excerpts of [QiandaoEar22](https://ieee-dataport.org/documents/qiandaoear22), CC BY 4.0; see the README there), so no download is needed. The full dataset (about 21 GB) is not stored in this repository; it is only needed for training (see `training/acoustics/README.md`). Without the committed clips, the menu falls back to any WAV files under `training/acoustics/data/qiandaoear22` (or `ACOUSTICS_DATA_DIR` in `backend/.env`), and then to a clearly labeled synthetic signal.
5. Run the backend tests with `pytest` in `backend/` (after `pip install -r requirements-dev.txt`).

### Local URLs

| What | URL |
| --- | --- |
| Frontend | http://localhost:5173 |
| API | http://localhost:8000/api/v1 |
| API docs (Swagger) | http://localhost:8000/docs |

## Deploy on Vercel

The site is two Vercel projects (free Hobby plan) imported from this one GitHub repository. No database is needed: the backend reads only files committed under `backend/app/data/` (measured results and the 45 curated audio clips).

1. **Backend project.** In Vercel, choose *Add New → Project*, import this repository and set **Root Directory** to `backend`. Vercel runs the FastAPI `app` in `app/main.py` as a Python function (Python 3.12, from `backend/.python-version`; dependencies from `requirements.txt`). Deploy, then copy its URL (for example `https://fle-api.vercel.app`) and check `https://<backend>/api/v1/health` returns `{"status":"ok",...}`.
2. **Frontend project.** Import the same repository again, leaving **Root Directory** at the repository root. The root `vercel.json` installs and builds `frontend/` and serves `frontend/dist` (the build needs the repository root because the acoustics Developer View shows real backend and training source files). Under *Settings → Environment Variables* add `VITE_API_BASE_URL` = the backend URL from step 1 (no trailing slash), then deploy.
3. **Connect them.** In the backend project add the environment variable `ALLOWED_ORIGINS` = the frontend URL (for example `https://federated-learning-explorer.vercel.app`; comma-separate several), then redeploy the backend. Open the frontend: the sidebar should say "Backend connected".

`VITE_API_BASE_URL` is read when the frontend is built, so redeploy the frontend after changing it. Preview deployments get their own URLs; add them to `ALLOWED_ORIGINS` if you want them to reach the API. After a period without traffic the first API request takes a few seconds while the function starts.

## Project layout

```text
frontend/src/
  app/              layout, routing, module registry (modules.ts), shared state, homepage
  components/       shared UI: Card, NumberField, Quiz, StatusMessage, Results, FederatedDiagram
  hooks/            useApiAction (request lifecycle, cancels stale requests)
  services/api.ts   API client and error handling
  modules/
    language-models/  page, matrix visual, types, API calls
    acoustics/        three learning levels, spectrogram explorer, FedAvg calculator, measured results, Developer View
    hardware/         page, resource bars, types, API calls
  styles/           tokens.css (colors from colors.md, spacing, type), global.css
backend/app/
  main.py           FastAPI app, CORS, /health, /modules, router registration
  core/config.py    environment settings
  schemas/common.py shared CalcEnvelope response (mode, inputs, results, units, assumptions)
  modules/<name>/   router.py (HTTP), schemas.py (validation), service.py (calculations)
  data/             illustrative device_profiles.json
backend/tests/      pytest checks for calculations and invalid inputs
```

### Module ownership

| Module | Frontend folder | Backend package | Endpoint(s) | Owner |
| --- | --- | --- | --- | --- |
| Language models | `frontend/src/modules/language-models` | `backend/app/modules/language_models` | `POST /api/v1/language-models/calculate` | Nhi |
| Underwater acoustics | `frontend/src/modules/acoustics` | `backend/app/modules/acoustics` | `POST /api/v1/acoustics/aggregate`, `GET /api/v1/acoustics/clips`, `POST /api/v1/acoustics/spectrogram`, `GET /api/v1/acoustics/experiments` | Bryn |
| Hardware-aware learning | `frontend/src/modules/hardware` | `backend/app/modules/hardware` | `GET /api/v1/hardware/device-profiles`, `POST /api/v1/hardware/estimate` | Sai |

Shared files (`app/`, `components/`, `services/`, `styles/`, `backend/app/main.py`, `schemas/common.py`) change only after agreeing as a team.

## Add to your module

1. **Schema**: add or extend Pydantic models in `backend/app/modules/<name>/schemas.py`. Bound every field and use `StrictModel`.
2. **Service**: put the calculation in `service.py`, return a `CalcEnvelope` with `units` and `assumptions`. Heavy work (real training) belongs in a separate worker later, not in the request.
3. **Router**: expose it in `router.py`; it should only call the service.
4. **Frontend**: mirror the types in `modules/<name>/types.ts` (same field names), add the call in `modules/<name>/api.ts`, and use `useApiAction` for loading/error states and ignoring stale responses. Don't re-implement backend formulas in the UI.
5. **Verify**: add a hand-calculated test in `backend/tests/`, then run `pytest` (in `backend/`, after `pip install -r requirements-dev.txt`) and `npm run build` (in `frontend/`).

Labelled "Extension point" cards on each page mark where real models (FLoRIST/SVT, device calibration) will plug in.

## Offline model training (acoustics)

Training runs outside the web app, never inside an API request. Its setup, results and decisions are in [`training/acoustics/README.md`](training/acoustics/README.md) and [`training/acoustics/TRAINING.md`](training/acoustics/TRAINING.md). It needs Python 3.12 and an NVIDIA GPU, and is not required to run the web app.

## Environment settings

| File | Variable | Default | Purpose |
| --- | --- | --- | --- |
| `frontend/.env` | `VITE_API_BASE_URL` | `http://localhost:8000` | Where the frontend sends API calls (public; never put secrets here) |
| `backend/.env` | `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS origins |

**Backend connection troubleshooting:** if the sidebar shows "Backend offline" or a module says "Backend not reachable", check that `uvicorn` is running on port 8000 and that http://localhost:8000/api/v1/health returns `{"status":"ok","version":"0.1.0"}`. If the frontend runs on a different host or port, add it to `ALLOWED_ORIGINS` and restart the backend. If the API runs elsewhere, set `VITE_API_BASE_URL` and restart `npm run dev`. Lessons and quizzes keep working while the backend is down; once it is back, press **Retry** in the module (or **Check again** in the sidebar).

## Acknowledgments

**Models**

- **PANN MobileNetV2** (Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition", IEEE/ACM TASLP, 2020). Model code from [qiuqiangkong/audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) (MIT licence); AudioSet-pretrained weights from [Zenodo record 3987831](https://zenodo.org/records/3987831) (CC BY 4.0). Provenance and checksums: [`training/acoustics/pretrained.json`](training/acoustics/pretrained.json).
- **MobileNetV2** architecture (Sandler et al., CVPR 2018); **AudioSet** (Gemmeke et al., ICASSP 2017).
- **FedAvg** (McMahan et al., AISTATS 2017); **FLoRIST** (Ramesh and Dass, MLSys 2026). [TODO Nhi: any other papers or models the language-models module uses.]

**Datasets**

- **QiandaoEar22** (X. Du and F. Hong, "QiandaoEar22: A high-quality noise dataset for identifying specific ship from multiple underwater acoustic targets using ship-radiated noise", EURASIP Journal on Advances in Signal Processing, 2024; [IEEE DataPort](https://ieee-dataport.org/documents/qiandaoear22), CC BY 4.0). Training used the full dataset offline; 45 three-second excerpts are committed in [`backend/app/data/acoustics_clips/`](backend/app/data/acoustics_clips/README.md), with attribution and the change made.
- [TODO Sai: source of the device profiles and any hardware measurements.]

**Open-source libraries**

- Web app: React, React Router, KaTeX, Vite and TypeScript (frontend); FastAPI, Uvicorn, Pydantic, pydantic-settings, NumPy and threadpoolctl (backend); pytest and HTTPX (tests).
- Offline acoustics training: PyTorch, torchlibrosa, librosa, soundfile, soxr, SciPy, pandas, scikit-learn, Matplotlib, ONNX and ONNX Runtime (exact versions in [`training/acoustics/requirements.txt`](training/acoustics/requirements.txt)).
- Hosting: Vercel.

## Team contributions

- **Bryn Neal:** underwater acoustics module: spectrogram explorer and backend signal processing, the three learning levels, measured-results views and Developer View; offline training pipeline (dataset audit and leakage-safe splits, centralized and FedAvg training on 3 simulated stations, exported results); curated test clips and Vercel deployment setup. [TODO Bryn: report sections and video part.]
- **Nhi Nguyen:** [TODO Nhi: language-models module and other contributions.]
- **Sai Piratla:** [TODO Sai: hardware module, deployment and other contributions.]
