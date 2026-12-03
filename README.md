# TIET_Opus5.5high — PRISM XR Hackathon 2026, Track 04: Action-Aware Video Summarization

Team **Opus5.5high** · Thapar Institute of Engineering and Technology (TIET)

**The submission package is [`TIET_Opus5.5high/`](TIET_Opus5.5high/)** (TEAM_ID layout: `run.sh`, `code/`, `weights/`,
`requirements.txt`, `outputs/`, `README.md`, `Dockerfile`). Its [README](TIET_Opus5.5high/README.md) has the architecture,
setup, data used, results and the integrity disclosure.

```bash
git clone https://github.com/vyom-khanna/prismXR.git
cd prismXR/TIET_Opus5.5high
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
./run.sh <video.mp4> <out.json>      # or: bash run.sh <video.mp4> <out.json>
```

## Live kitchen action preview

From the repository root, use the `prism-live` Toolbox on the test laptop:

```bash
toolbox run --container prism-live env PRISM_PYTHON=/opt/prism-live-cpu/bin/python \
  ./TIET_Opus5.5high/live.sh --camera 0
```

For another environment, install PyTorch for your device and `opencv-python` in a virtual environment, then
run `./TIET_Opus5.5high/live.sh --camera 0` from that environment. Press **Q** or **Esc** to close the
preview. For a timed replay or benchmark, pass `--video /path/to/clip.mp4 --no-preview --json`. Video
replay runs at the source speed. Add `--seconds 20` to limit a run or `--device cpu` to test CPU inference.

The preview loads the bundled EPIC SlowFast-R50 checkpoint once and shows its separate verb and noun scores
for 32-frame windows. It samples at 30 Hz and schedules an update every 16 frames (about 0.53 s).
If inference is busy when an update is due, the preview skips that window and keeps capturing. Inference
time includes preprocessing and inference. Latency measures time from the last sample in the window to
prediction publication and excludes camera sensor and display delays. The first prediction also needs about
one second of footage. The live server runs the bundled action-density checkpoint on a short history of
SlowFast features. Density, motion and brightness control whether labels are shown. The first plausible
label appears immediately, and switching it requires agreement over two updates. The noun can stay blank
until it settles. The laptop shows **No clear action** for
idle footage. The existing Android app shows a dash when the server withholds a label. The full-video
command above generates the submission-format action segments and highlights. Live preview and camera
tests run locally and save no footage.

### Android camera over Wi-Fi

Start either launcher from the repository root on the laptop:

```bash
./prism-live cpu
./prism-live gpu
```

Each command uses the corresponding Python environment in `prism-live` Toolbox, starts the laptop preview,
and prints a new pairing address. With one Android device already authorized for ADB, it also installs the
built debug APK and opens the app with the address filled in. Keep both devices on the same trusted Wi-Fi,
grant camera access, and tap **Connect**. With no ADB connection, paste the complete address shown in the
laptop preview or terminal, including the pairing code after the slash.
Set `PRISM_ANDROID_SERIAL` to choose among multiple ADB devices, `PRISM_HOST` to select a different LAN
address, or pass `--port 8765` to use a fixed port. **Disconnect** stops the stream, and **Q** or **Esc**
closes the laptop preview. If the Wi-Fi blocks peer-to-peer connections, a phone hotspot is an alternative.

Build the native CameraX app from `android/` with `./gradlew :app:assembleDebug`. This uses Android SDK 35
and a JDK supported by Gradle 8.11.1, such as JDK 21. The built APK is at
`android/app/build/outputs/apk/debug/app-debug.apk`.

For an existing Python environment with PyTorch, desktop `opencv-python` and `websockets` 14–16,
set `PRISM_PYTHON` to its interpreter before running a launcher. To start just the server manually:

```bash
./TIET_Opus5.5high/live.sh --listen 192.168.1.42
```

Replace the example IP with the laptop's Wi-Fi IP. The server accepts one phone per session. The app streams
the phone camera while it is open and displays the separate verb and noun scores computed by the laptop.

The input defaults to a 256 px short side on CUDA and 160 px on CPU. At 160 px on a Ryzen 7 7840HS,
the laptop webcam averaged 29.99 capture FPS and produced 34 updates in 20 seconds with 2 skips.
Its median / p95 publication latency was 488 / 548 ms. The 30 FPS dish-rinsing replay measured 413 ms median
inference at 160 px on CPU and 1,080 ms at 256 px. At 256 px the RTX 4060 Laptop measured 271 ms median
inference and 301 ms median publication latency in the warmed benchmark. The GPU launcher now uses
128 px CPU inference while it compiles CUDA kernels for the incoming video size.

The test laptop's GPU Toolbox uses the SlowFast features and heads exported to ONNX and tinygrad on CUDA. A Python
environment with CUDA-enabled PyTorch can also run `PRISM_PYTHON=/path/to/python ./prism-live gpu`.
These are laptop-side timings. The phone camera, encoding, Wi-Fi, and result rendering add their own latency.
Sample footage from [60BASE](https://huggingface.co/datasets/60base/korea-household-egocentric-samples)
was used for internal evaluation.

## Video (5 min): architecture, how it works, results

[![Watch the video](demo/thumbnail.png)](demo/TIET_Opus5.5high_video.mp4)

**[▶ Watch the video (demo/TIET_Opus5.5high_video.mp4, 5 min, 1080p)](demo/TIET_Opus5.5high_video.mp4)**:
the final v10 architecture, how each stage works, real outputs, a brief history from v1 to v10, results, and
where the system can be used.

**Demo video (Google Drive):** https://drive.google.com/drive/folders/1gG_aLcU4Mp3Nq-dPiHhkLjqznKbv4hbD?usp=drive_link

Local score on all 187 manifest videos (our re-implementation of the metrics): **weighted total 40.3**
(pair mAP 23.0 · coverage 42.1 · highlight F1 31.6 · label accuracy 98.0).

## Interactive demo portal

```bash
python demo/portal/portal.py                 # opens http://127.0.0.1:8765/ with the built-in samples
python demo/portal/portal.py my_video.mp4    # or any video
```

Run it with the pipeline's Python environment. It runs the real v10 pipeline on the video with a live log, then
replays every decision on a timeline: CLIP votes per frame, detections, LaViLa re-checks, pairing, the density
curve, greedy window picks against the 15 % budget, local search and widening. It ends with a playable
highlight reel. Controls: Space pauses, ← → change step, R jumps to the reel, Esc goes home. The stored traces in
`demo/portal/traces/` allow an instant replay without a GPU.

## Architecture (v10)

One command per video: a CLIP router labels the video, then cooking videos go to the action branch and sports videos
to the highlight branch. Blue = pretrained models (trained by their authors on EPIC-100 train or web data),
orange = models we trained on EPIC-100 train, yellow = routing decision.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#161b22", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "clusterBkg": "#0d1117", "clusterBorder": "#30363d", "titleColor": "#e6edf3", "edgeLabelBackground": "#30363d", "fontSize": "15px", "fontFamily": "Arial, Helvetica, sans-serif"}, "flowchart": {"wrappingWidth": 360, "curve": "basis", "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TB
    IN[/"Input video (.mp4)"/]:::io

    subgraph ROUTER["1 · Router: what kind of video is this?"]
        direction TB
        PROBE["ffprobe<br/>duration"]:::step
        FR32["32 evenly spaced frames<br/>(fast seeks)"]:::step
        CLIP["CLIP ViT-L/14 (DataComp-XL)<br/>zero-shot, prompt ensembles<br/>15 classes"]:::model
        LABEL{"label + score<br/>route by content<br/>(never by file name)"}:::decision
        FR32 --> CLIP --> LABEL
    end

    IN --> PROBE
    IN --> FR32

    subgraph EPIC["2a · Action branch: cooking videos (EPIC-KITCHENS)"]
        direction TB

        subgraph PERCEIVE["Find actions"]
            direction TB
            DEC["Decode 30 fps<br/>short side 256"]:::step
            SF["SlowFast-R50<br/>EPIC-100 train<br/>32-frame clips, stride 16<br/>2304-d features + clip verb/noun probs"]:::model
            AFV["ActionFormer: verb detector<br/>97 verbs"]:::model
            AFN["ActionFormer: noun detector<br/>300 nouns"]:::model
            DEC --> SF
            SF --> AFV
            SF --> AFN
        end

        subgraph RECHECK["Re-check every verb segment"]
            direction TB
            SEG["Segment classifier (ours)<br/>mean / max / ±2 s context pooling<br/>verb · noun · 1931-way pair heads"]:::ours
            NMS["Top-300 distinct verb segments<br/>(NMS)"]:::step
            LAV["LaViLa TimeSformer-L<br/>16 frames per segment<br/>verb + noun heads only"]:::model
            NMS --> LAV
        end

        subgraph PAIR["Pair verbs with nouns"]
            direction TB
            EVID["Noun evidence per verb segment<br/>0.3 · overlapping noun detections<br/>+ 0.4 · segment-classifier noun<br/>+ 0.3 · pair head (noun given verb)<br/>LaViLa noun replaces the classifier term where it overlaps"]:::step
            TOP8["Top-8 pairs per segment<br/>score = verb × noun^0.75"]:::step
            ALT["+ LaViLa alternative pairs<br/>top-3 × top-3 verbs × nouns, weight 0.25<br/>(top-5 × top-5 for output actions)"]:::step
            MERGE["Merge duplicates<br/>same pair, tIoU ≥ 0.8, noisy-or<br/>(12 000 candidates before the cap)"]:::step
            EVID --> TOP8 --> MERGE
            ALT --> MERGE
        end

        subgraph OUTACT["Output actions"]
            direction TB
            CTX["Temporal noun-context rescoring<br/>score × (0.1 + ctx)^0.15<br/>co-occurrence matrix from EPIC train, decay exp(−Δt / 10 s)"]:::ours
            CAP["Cap-aware ranking<br/>score / rank^0.35 within each pair<br/>keep top 2000"]:::step
            CTX --> CAP
        end

        subgraph SELECT["Choose highlights (≤ 15 % budget)"]
            direction TB
            SELACT["Selection actions<br/>(built from the top-200 LaViLa segments)"]:::step
            DENS["Action-density model (ours)<br/>expected actions per 0.53 s step"]:::ours
            GREEDY["Greedy budgeted max-coverage<br/>windows of 4–5 s that add the most<br/>new distinct verb–noun pairs + density bonus"]:::step
            LS["Local search<br/>move · resize · swap windows (4–6 s)<br/>while the objective rises"]:::step
            WIDEN["Widen windows with leftover budget<br/>fill to 14.9 %"]:::step
            SELACT --> GREEDY
            DENS --> GREEDY
            GREEDY --> LS --> WIDEN
        end

        AFV --> SEG
        AFV --> NMS
        SF --> SEG
        SF --> DENS
        AFN --> EVID
        SEG --> EVID
        LAV --> EVID
        LAV --> ALT
        MERGE --> CTX
        MERGE --> SELACT
    end

    subgraph SPORT["2b · Highlight branch: sports videos (FPVSum)"]
        direction TB
        F2["Frames at 2 fps"]:::step
        FEAT["Per-frame signals<br/>motion (multi-scale frame difference)<br/>CLIP scene change · CLIP exciting-vs-boring prompt<br/>contrast · brightness · temporal-centre prior · local uniqueness"]:::step
        RIDGE["Importance = ridge mix<br/>(11 weights)"]:::step
        PEAKS["Greedy non-overlapping 4 s peak windows<br/>then widen to 14.9 %"]:::step
        F2 --> FEAT --> RIDGE --> PEAKS
    end

    LABEL -- "cooking" --> DEC
    LABEL -- "sports" --> F2

    subgraph FINAL["3 · Finalize"]
        direction TB
        FIN["Sorted, non-overlapping windows<br/>each ≥ 4.02 s, total ≤ 15 % of the duration<br/>+ label from the router"]:::step
        VAL["Schema validator"]:::step
        FIN --> VAL
    end

    CAP --> FIN
    WIDEN --> FIN
    PEAKS --> FIN

    OUT[/"out.json<br/>team_id · video_id · duration_sec<br/>label · actions (verb, noun, segment, score) · highlights"/]:::io
    VAL --> OUT

    classDef io fill:#0b3d2e,stroke:#3fb950,color:#e6edf3,stroke-width:2px
    classDef step fill:#161b22,stroke:#8b949e,color:#e6edf3
    classDef model fill:#1f2a44,stroke:#4c9aff,color:#e6edf3,stroke-width:2px
    classDef ours fill:#3a2410,stroke:#ff8b3d,color:#e6edf3,stroke-width:2px
    classDef decision fill:#3b3110,stroke:#e3b341,color:#e6edf3,stroke-width:2px
```

## How we got to v10

![Weighted total from v1 (35.2) to v10 (40.3)](demo/version_history.png)

Ten measured versions, from a plain detector pipeline (v1, 35.2) to the final system (v10, 40.3). A change was kept only
if it improved both halves of a cross-validation split by participant; the full log, including rejected ideas, is in
[`PROGRESS.md`](PROGRESS.md).

| Folder | Contents |
|---|---|
| `TIET_Opus5.5high/` | the submission: inference code, all model weights (large ones as <100 MB parts, rejoined by run.sh), 187 output JSONs |
| `tools/` | development only: training scripts for our models, evaluation, tuning and integrity checks (never imported at inference) |
| `research/` | literature review behind the design choices |
| `demo/` | the 5-minute video (architecture, how it works, results) and its thumbnail |
| `AI_DISCLOSURE.md` | how AI assistance (Claude Code) was used, and the AI models inside the system |
| `PROGRESS.md` | experiment log (every change, kept or rejected, with its cross-validation result) |
| `TIET_Opus5.5high_Submission.pptx` | presentation deck |
| `Student package_track04/` | the organiser's student kit (manifest, classes, TEAM_README) |
