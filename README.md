# Federated Learning Explorer

**ECE 425/525 Visual AI final project, Team P12, University of Arizona.**
Team: Bryn Neal, Nhi Nguyen, Sai Piratla.

- **Live site:** https://federated-learning-explorer.vercel.app
- **Demo video:** https://youtu.be/FG_7mKlpKYc
- **Report:** [Final project report (PDF)](docs/P12_FinalProject_Report.pdf)

Federated learning (FL) lets many devices or organizations train one shared model without pooling their raw data, but the idea is hard to grasp from equations alone. Federated Learning Explorer is an interactive web app that teaches it through three hands-on modules:

- **Language models:** Explore how clients fine-tune a shared language model with LoRA while keeping the base model frozen. In **Learn LoRA**, learners follow an animated federated round, calculate communication costs, and check their understanding. In **Compare methods**, they use interactive matrices to see how FedIT, FLoRA, FFA-LoRA, and FLoRIST combine client updates and what each method sends back. In **Design a FLoRIST rank-selection rule**, they compare how different rules respond to an energy target and a per-client download budget. Beginner, Intermediate, and Advanced levels offer different depths of explanation, with a glossary, Developer View, and LoRA Tutor for additional support.
- **Underwater acoustics:** how listening stations train a PANN MobileNetV2 vessel detector with FedAvg without sharing recordings. Learners compute live spectrograms of real ship recordings and compare centralized and federated training runs, across Beginner, Intermediate and Advanced levels.
- **Hardware-aware learning:** A browser-based digital twin of an edge fleet. Learners see which devices miss the deadline, run out of memory or drop offline, and what topology, precision, update compression and data skew do to time, energy, traffic and projected accuracy, across Beginner, Intermediate and Advanced levels.

The landing page is the common starting point for all three modules. It opens with a federated learning foundations video and an interactive animation that steps through one round: the server sends the model, clients train locally, clients upload their updates, and the server aggregates them.

It has a React + TypeScript frontend and a FastAPI backend that runs small, bounded calculations.

![Overview of the three modules: the Language models communication-cost calculator, the Underwater acoustics spectrogram explorer, the Hardware-aware matrix of which devices contributed each round, and the Developer View drawer](docs/images/overview-all-modules.png)

*One view from each module, captured from the deployed site. (A) Language models: the communication-cost calculator compares LoRA adapters with full fine-tuning of one weight matrix. (B) Underwater acoustics: a real test recording's log-Mel spectrogram computed live on the server, with each trained model's verdict on that clip. (C) Hardware-aware learning: which simulated devices contributed in each round, and the shape of the stacked update the server averages. (D) The Developer View, which links visuals to the code behind them (acoustics shown).*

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

## Language Models module

The module is a three-step path through federated fine-tuning with LoRA:

1. **Learn LoRA:** Learners watch an overview video, step through animations of full fine-tuning versus LoRA and of one federated round, try a communication calculator, and answer a knowledge check.
2. **Compare methods:** Learners use interactive matrices to see how FedIT, FLoRA, FFA-LoRA and FLoRIST combine client adapters on the server and what each client downloads.
3. **Design a FLoRIST rank-selection rule:** Learners compare rank selection rules and see whether the returned adapter meets the energy target and fits the per-client download budget.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/screenshot_1.png"><img src="docs/images/screenshot_1.png" width="420" alt="Learn LoRA at the Intermediate level: the Explore communication costs calculator, with settings for a 1,024 × 1,024 layer at rank 256 beside a diagram of the frozen weight W plus the trained factors B × A"></a><br>
      <sub>Learn LoRA: communication calculator</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/screenshot_2.png"><img src="docs/images/screenshot_2.png" width="420" alt="Compare methods with FLoRA selected: the server stacks the client factors as [B1 | B2] and [0.5A1 ; 0.5A2], so their product is the exact weighted update"></a><br>
      <sub>Compare methods: FLoRA</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/screenshot_3.png"><img src="docs/images/screenshot_3.png" width="420" alt="Compare methods with FedIT selected: the server averages B and A separately, then multiplies the averages, which can pair B from one client with A from another"></a><br>
      <sub>Compare methods: FedIT</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/screenshot_4.png"><img src="docs/images/screenshot_4.png" width="420" alt="Compare methods with FFA-LoRA selected: both clients share a frozen A, so clients upload only B and the server averages B"></a><br>
      <sub>Compare methods: FFA-LoRA</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/screenshot_5.png"><img src="docs/images/screenshot_5.png" width="420" alt="Compare methods with FLoRIST selected: weighted stacking, a simplified SVD with singular values 2 and 1, keeping the component that meets a 75% energy target, and returning a rank-1 adapter"></a><br>
      <sub>Compare methods: FLoRIST</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/screenshot_6.png"><img src="docs/images/screenshot_6.png" width="420" alt="Design a FLoRIST rank-selection rule with a 75% energy target and a 12-byte download budget, comparing the Uneven and Balanced examples, with the Glossary panel open"></a><br>
      <sub>Design a rule, with the glossary</sub>
    </td>
  </tr>
</table>

*Select a screenshot to open it at full size.*

Every step has Beginner, Intermediate and Advanced levels. A glossary explains terms in place, Developer View shows how selected calculations work through formulas and Python-style examples, and the **LoRA Tutor** answers questions about the module using the learner's current page, level and settings. The tutor calls the OpenAI API from the backend and needs an `OPENAI_API_KEY`: put it in `backend/.env` for local development, and add it to the backend Vercel project's environment variables for production. The key stays on the server and is never sent to the browser.

The matrix examples are small synthetic adapters, and the communication figures are estimates computed from matrix shapes and precision; both are illustrative, not measurements of trained language models.

## Underwater Acoustics module

The module follows listening stations that learn to detect boats from underwater sound without sharing their recordings. Its three levels follow Bloom's taxonomy:

1. **Beginner (Remember & Understand):** Learners start with what a classifier and a CNN are, see how a hydrophone recording becomes a log-Mel spectrogram, try a filter on a toy spectrogram, watch one FedAvg round, and answer a knowledge check.
2. **Intermediate (Apply & Analyze):** Learners change the audio front end in the spectrogram explorer, compare IID and by-day station splits, apply FedAvg weighting with the real station sizes, and compare the five measured training runs.
3. **Advanced (Evaluate & Create):** Learners design their own spectrogram against the PANN default, predict a configuration's result before revealing the measured run, and design a real-world deployment.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/acoustics_1.png"><img src="docs/images/acoustics_1.png" width="420" alt="Beginner card B3, What does the model hear: the live log-Mel spectrogram of a real speedboat recording, colored by how far each frequency band rises above typical lake background, with a note on what to compare"></a><br>
      <sub>Beginner: what the model hears</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/acoustics_2.png"><img src="docs/images/acoustics_2.png" width="420" alt="Intermediate card I3, How much does each station contribute: the FedAvg calculator with the real by-day station sizes (2,166, 5,133 and 3,509 windows), giving weights of 20%, 47.5% and 32.5%, and a plot where the global model sits closest to Station 2"></a><br>
      <sub>Intermediate: FedAvg weights with the real station sizes</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/acoustics_3.png"><img src="docs/images/acoustics_3.png" width="420" alt="Intermediate card I4, Compare training experiments: validation ROC-AUC by passes over the training data for the centralized and FedAvg runs, and the test results table"></a><br>
      <sub>Intermediate: measured training runs</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/acoustics_4.png"><img src="docs/images/acoustics_4.png" width="420" alt="The Developer View drawer for the spectrogram explorer, on the Code tab, showing the backend's real power-spectrogram and Mel-filterbank source with links to GitHub"></a><br>
      <sub>Developer View: the real source code</sub>
    </td>
  </tr>
</table>

*Select a screenshot to open it at full size.*

Spectrograms are computed live on the server from 45 real QiandaoEar22 test-split clips. Their color shows how far each frequency band rises above typical lake background, as a viewing aid; the model receives the plain log-Mel spectrogram. Every accuracy, loss and data-sent figure comes from a PANN MobileNetV2 fine-tuned offline, centrally and with FedAvg across three simulated stations. The FedAvg calculator's parameter vectors are toy numbers, but its station sizes are the real ones. Every card has a Developer View with Code, Math, Data and Pipeline tabs that show the repository's real source.

## Hardware-aware learning module

The module is a digital twin of an edge-device fleet that runs in your browser. Each level has a different job:

1. **Beginner:** a 4-step guided path with analogies, diagrams, a self-check and a glossary.
2. **Intermediate:** one exploration screen. Pick a scenario, change one setting, and watch the fleet, who contributed, and cost against accuracy respond.
3. **Advanced:** a trade-off workbench. Change parameters, compare with a baseline, and judge each change by its cost and its accuracy.

A separate **device budget calculator** uses the FastAPI backend. Device values are illustrative and accuracy comes from an assumed curve, not real training.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/hardware-1-beginner.png"><img src="docs/images/hardware-1-beginner.png" width="420" alt="Beginner level: a guided step with an analogy and a diagram"></a><br>
      <sub>Beginner: Explore constraints</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/hardware-2-workbench.png"><img src="docs/images/hardware-2-workbench.png" width="420" alt="Intermediate level, Field site on a weak link: scenario picker, Try a change controls and metric cards showing 38% of clients contributing"></a><br>
      <sub>Intermediate: Scenario and controls </sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/hardware-3-network.png"><img src="docs/images/hardware-3-network.png" width="420" alt="Network view of the fleet with late badges on the Jetson Orin Nano devices"></a><br>
      <sub>Intermediate: who misses the deadline?</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/hardware-4-round-outcomes.png"><img src="docs/images/hardware-4-round-outcomes.png" width="420" alt="Round outcomes grid with one cell selected, beside the stacked update U"></a><br>
      <sub>Intermediate: Round outcomes</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="docs/images/hardware-5-advanced-compare.png"><img src="docs/images/hardware-5-advanced-compare.png" width="420" alt="Advanced level comparison with data skew: accuracy falls from 95.9% to 87.2% while round time and energy stay the same"></a><br>
      <sub>Advanced: Compare with a baseline</sub>
    </td>
    <td align="center" width="50%">
      <a href="docs/images/hardware-6-calculator.png"><img src="docs/images/hardware-6-calculator.png" width="420" alt="Device budget calculator showing time and energy for one device"></a><br>
      <sub>Device budget calculator</sub>
    </td>
  </tr>
</table>

*Select a screenshot to open it at full size.*

## Deploy on Vercel

The site is two Vercel projects (free Hobby plan) imported from this one GitHub repository. No database is needed: the backend reads only files committed under `backend/app/data/` (measured results and the 45 curated audio clips).

1. **Backend project.** In Vercel, choose *Add New → Project*, import this repository and set **Root Directory** to `backend`. Vercel runs the FastAPI `app` in `app/main.py` as a Python function (Python 3.12, from `backend/.python-version`; dependencies from `requirements.txt`). Deploy, then copy its URL (for example `https://fle-api.vercel.app`) and check `https://<backend>/api/v1/health` returns `{"status":"ok",...}`.
2. **Frontend project.** Import the same repository again, leaving **Root Directory** at the repository root. The root `vercel.json` installs and builds `frontend/` and serves `frontend/dist` (the build needs the repository root because the acoustics Developer View shows real backend and training source files). Under *Settings → Environment Variables* add `VITE_API_BASE_URL` = the backend URL from step 1 (no trailing slash), then deploy.
3. **Connect them.** In the backend project add the environment variable `ALLOWED_ORIGINS` = the frontend URL (for example `https://federated-learning-explorer.vercel.app`; comma-separate several), then redeploy the backend. Open the frontend: the sidebar should say "Backend connected".

`VITE_API_BASE_URL` is read when the frontend is built, so redeploy the frontend after changing it. Preview deployments get their own URLs; add them to `ALLOWED_ORIGINS` if you want them to reach the API. After a period without traffic the first API request takes a few seconds while the function starts.

## Project layout

```text
frontend/src/
  app/              layout, routing, module registry (modules.ts), shared state, shared landing page (HomePage) and its round animation (RoundExplorer)
  components/       shared UI: Card, NumberField, Quiz, StatusMessage, Results, FederatedDiagram
  hooks/            useApiAction (request lifecycle, cancels stale requests)
  services/api.ts   API client and error handling
  modules/
    language-models/  pages/ for the three activities (Learn LoRA, Compare methods, Design a rule); lab/ for shared lab components
                      (level toolbar, glossary drawer, Developer View, LoRA tutor); types, API calls
    acoustics/        three learning levels, spectrogram explorer, FedAvg calculator, measured results, Developer View
    hardware/         page, resource bars, types, API calls
  styles/           tokens.css (colors from colors.md, spacing, type), global.css
backend/app/
  main.py           FastAPI app, CORS, /health, /modules, router registration
  core/config.py    environment settings
  schemas/common.py shared CalcEnvelope response (mode, inputs, results, units, assumptions)
  modules/<name>/   router.py (HTTP), schemas.py (validation), service.py (calculations)
  modules/language_models/tutor.py
                    LoRA Tutor logic and server calls to the OpenAI API
  data/             illustrative device_profiles.json; curated acoustics clips (acoustics_clips/, 45 WAVs with a manifest),
                    clip metadata (acoustics_clips.json) and saved experiment results (acoustics_experiments.json)
backend/tests/      pytest checks for calculations and invalid inputs
frontend/public/media/  videos and poster served by the site (shared/ for the landing page, language-models/)
docs/images/        README screenshots
scripts/media/      landing-page video generation script (writes to scripts/media/out/, ignored by Git)
```

### Module ownership

| Module | Frontend folder | Backend package | Endpoint(s) | Owner |
| --- | --- | --- | --- | --- |
| Language models | `frontend/src/modules/language-models` | `backend/app/modules/language_models` | `POST /api/v1/language-models/calculate`, `GET /api/v1/language-models/glossary`, `GET /api/v1/language-models/paper`, `POST /api/v1/language-models/tutor` | Nhi |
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
- **FedAvg** (McMahan et al., AISTATS 2017); **FLoRIST** ([Ramesh and Dass, MLSys 2026](https://arxiv.org/abs/2506.09199)).
- Language models module: **LoRA** ([Hu et al., ICLR 2022](https://arxiv.org/abs/2106.09685)); **FedIT** ([Zhang et al., ICASSP 2024](https://arxiv.org/abs/2305.05644)); **FLoRA** ([Wang et al., NeurIPS 2024](https://arxiv.org/abs/2409.05976)); **FFA-LoRA** ([Sun et al., ICLR 2024](https://arxiv.org/abs/2403.12313)).

**Datasets**

- **QiandaoEar22** (X. Du and F. Hong, "QiandaoEar22: A high-quality noise dataset for identifying specific ship from multiple underwater acoustic targets using ship-radiated noise", EURASIP Journal on Advances in Signal Processing, 2024; [IEEE DataPort](https://ieee-dataport.org/documents/qiandaoear22), CC BY 4.0). Training used the full dataset offline; 45 three-second excerpts are committed in [`backend/app/data/acoustics_clips/`](backend/app/data/acoustics_clips/README.md), with attribution and the change made.

**Open-source libraries**

- Web app: React, React Router, KaTeX, Vite and TypeScript (frontend); FastAPI, Uvicorn, Pydantic, pydantic-settings, NumPy and threadpoolctl (backend); pytest and HTTPX (tests).
- Offline acoustics training: PyTorch, torchlibrosa, librosa, soundfile, soxr, SciPy, pandas, scikit-learn, Matplotlib, ONNX and ONNX Runtime (exact versions in [`training/acoustics/requirements.txt`](training/acoustics/requirements.txt)).
- Hosting: Vercel.

## Team contributions

- **Bryn Neal:** underwater acoustics module: spectrogram explorer and backend signal processing, the three learning levels, measured-results views and Developer View; offline training pipeline (dataset audit and leakage-safe splits, centralized and FedAvg training on 3 simulated stations, exported results); curated test clips; wrote the underwater acoustics parts of the report; made the final video.
- **Nhi Nguyen:** set up the shared React + TypeScript frontend and FastAPI backend that the modules integrate into, and configured and deployed both production projects on Vercel; built the shared landing page; produced the federated learning foundations and LoRA and FLoRIST overview videos; created the interactive animations for the landing page and the Language Models module; developed the Language Models module, including its glossary and the LoRA Tutor chatbot.
- **Sai Piratla:** Developed the hardware-aware module, including the digital twin simulation, its three learning levels, the topology and round visualizations, the glossary, knowledge checks and Developer View, and the device budget calculator.
