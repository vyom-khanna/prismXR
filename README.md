<div align="center">

# PRISM · Action-Aware Video Summarization

**Turn a long first-person video into a 15 % summary that keeps what the person actually did.**

Samsung PRISM XR Hackathon 2026 · Track 04 · Team **Opus5.5high** · Thapar Institute of Engineering and Technology

![Score](https://img.shields.io/badge/local%20score-40.3%20%2F%20100-3fb950?style=for-the-badge)
![Even spacing](https://img.shields.io/badge/even%20spacing-21.0-8b949e?style=for-the-badge)
![Videos](https://img.shields.io/badge/videos-187-4c9aff?style=for-the-badge)
![Runs locally](https://img.shields.io/badge/runs-100%25%20locally-ff8b3d?style=for-the-badge)

[**📑 Presentation (PDF)**](TIET_Opus5.5high_PPT.pdf) ·
[**▶ 5-min video**](demo/TIET_Opus5.5high_video.mp4) ·
[**🖥 Interactive portal**](#-interactive-demo-portal) ·
[**📱 Android app**](#-android-app) ·
[**📦 Submission package**](TIET_Opus5.5high/)

<img src="demo/readme/k_pick.jpg" alt="The portal choosing highlight windows inside the 15 % budget on a kitchen video" width="100%">

<sub>The interactive portal on a real EPIC-KITCHENS video: the model spends the 15 % budget on the windows that add the most new verb–noun actions.</sub>

</div>

---

## ✨ In one minute

One command per video. A **CLIP router** looks at 32 frames and decides what kind of video it is. Cooking videos go to
the **action branch**, which finds every *verb + noun* action (`pour milk`, `open fridge` …) and then picks the 4–6 s
windows that cover the most **different** actions within 15 % of the video. Sports videos go to the **highlight branch**,
which scores every moment for excitement and keeps the peaks.

| | Even spacing | **Ours (v10)** | Reference |
|---|:---:|:---:|---|
| **Action coverage** (40 %) | 19.2 | **42.1** | 61.0 with perfect actions |
| **Action pair mAP** (25 %) | 0.0 | **23.0** | |
| **Highlight F1** (25 %) | 14.1 | **31.6** | 37.6 between two humans |
| **Label accuracy** (10 %) | | **98.0** | 48 / 49 (the miss is a video that went private) |
| **Weighted total** | 21.0 | **40.3** | estimate on unseen videos: 39.5–40 |

<sub>All 187 manifest videos, scored with our re-implementation of the official metrics. Settings were chosen on these
videos, so 40.3 is slightly optimistic; see <a href="#-honest-limits">limits</a>.</sub>

**Why it works:** the 15 % budget is the hard part, not recognition. Kitchen actions are short (median ≈ 2 s) and a
typical video has ≈ 24 different verb–noun pairs, so we treat highlight selection as an **optimisation problem**: cover
as many different actions as possible per second of budget, instead of ranking frames by "interest".

---

## 🖥 Interactive demo portal

A browser dashboard that **runs the real v10 pipeline on a video** and then replays every decision the model made,
frame by frame, ending with a playable highlight reel.

```bash
python demo/portal/portal.py                 # opens http://127.0.0.1:8765/ with the built-in samples
python demo/portal/portal.py my_video.mp4    # or any video
```

Run it with the pipeline's Python environment. Controls: **Space** pauses, **← →** change step, **R** jumps to the
reel, **Esc** goes home. Stored traces in `demo/portal/traces/` give an instant replay without a GPU.

<table>
<tr>
<td width="50%"><img src="demo/readme/home.jpg" alt="Portal home"><br><b>Home</b>: pick a sample, analyse it live or replay it instantly.</td>
<td width="50%"><img src="demo/readme/k_router.jpg" alt="Router step"><br><b>1 · Router</b>: CLIP votes on 32 frames; 83.6 % cooking.</td>
</tr>
<tr>
<td><img src="demo/readme/k_detect.jpg" alt="Detection step"><br><b>2 · Detect</b>: two ActionFormers find verb and noun segments.</td>
<td><img src="demo/readme/k_recheck.jpg" alt="Re-check step"><br><b>3 · Re-check</b>: our segment classifier and LaViLa give a second opinion.</td>
</tr>
<tr>
<td><img src="demo/readme/k_pair.jpg" alt="Pairing step"><br><b>4 · Pair</b>: verbs joined to nouns, merged, re-scored with context.</td>
<td><img src="demo/readme/k_density.jpg" alt="Density step"><br><b>5 · Density</b>: our density model predicts where actions are crowded.</td>
</tr>
<tr>
<td><img src="demo/readme/k_refine.jpg" alt="Refine step"><br><b>6 · Refine</b>: local search and widening use the last seconds of budget.</td>
<td><img src="demo/readme/k_reel.jpg" alt="Highlight reel"><br><b>7 · Reel</b>: only the chosen windows play, with the model's live action labels.</td>
</tr>
<tr>
<td><img src="demo/readme/s_signals.jpg" alt="Sports signals"><br><b>Sports · Signals</b>: seven cheap signals mixed by a ridge model.</td>
<td><img src="demo/readme/s_pick.jpg" alt="Sports budget"><br><b>Sports · Pick 15 %</b>: peak windows on the wave rides, then widened.</td>
</tr>
</table>

## 📱 Android app

An Android client for the same pipeline, built for the showcase by Sanyam. The phone sends a video to the laptop
server, the laptop runs inference, and the label, actions and highlights come back to the phone.
**Tested end to end on a CMF Phone.**

```
Android app  ──video──▶  Laptop server  ──▶  v10 inference pipeline  ──▶  label · actions · highlights  ──▶  phone
```

---

## 🧠 What is new

- **Highlight selection that optimises what the task rewards**: expected *distinct* verb–noun actions covered, by greedy
  budgeted max-coverage, then local search (move · resize · swap) and widening to 14.9 %.
- **Two models we trained on EPIC-KITCHENS train only**: a **segment classifier** (verb, noun and 1,931-pair heads on
  pooled SlowFast features) and an **action-density model** (a small dilated temporal CNN).
- **Every verb segment re-checked** by our classifier, the top 300 also by LaViLa, then fused with **noun context**
  (co-occurrence from EPIC train, 10 s decay).
- **Ideas from the literature, adapted to the metric**: cap-aware ranking for the 2,000-action limit (Dave et al. 2021),
  local search for budgeted coverage (Khuller, Moss & Naor 1999), temporal noun context (Kazakos et al. 2021).
- **Measured, not guessed**: every change was kept only if both halves of a person-split cross-validation improved.

## 🏗 Architecture (v10)

Blue = pretrained models (trained by their authors on EPIC-100 train or web data), orange = models we trained on
EPIC-100 train, yellow = routing decision.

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

## 📈 How we got to v10

![Weighted total from v1 (35.2) to v10 (40.3)](demo/version_history.png)

| Version | What changed |
|---|---|
| v1 | SlowFast + ActionFormer detector pipeline with coverage-aware selection (35.2) |
| v2 | our segment classifier and action-density model |
| v3 | LaViLa re-check of the top segments |
| v4–v5 | duplicate merging, LaViLa on the top 300 segments |
| v7 | temporal noun context |
| v8 | cap-aware ranking and local search, from the literature review |
| v9–v10 | selection re-tune, LaViLa alternative pairs (40.3) |

Rejected after measurement: a second detector (TriDet), ActionFormer seed ensembles and fine-tuning, weight-space
ensembles. The full log, kept and rejected, is in [`PROGRESS.md`](PROGRESS.md).

## 🔒 Honest limits

- The perception models are pretrained: CLIP, SlowFast, ActionFormer, LaViLa.
- Settings were chosen on these videos, so 40.3 is optimistic; our estimate on unseen videos is 39.5–40.
- No evaluation video was ever trained on. LaViLa's action head was dropped because its pair list was built with
  validation labels.
- Two domains: cooking and sports. About real time on a laptop GPU (RTX 4050, 6 GB; peak GPU memory about 3 GB),
  not yet on-device.

## 🚀 Run it

```bash
git clone https://github.com/vyom-khanna/prismXR.git
cd prismXR/TIET_Opus5.5high
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
./run.sh <video.mp4> <out.json>      # or: bash run.sh <video.mp4> <out.json>
```

The submission package [`TIET_Opus5.5high/`](TIET_Opus5.5high/) follows the TEAM_ID layout (`run.sh`, `code/`,
`weights/`, `requirements.txt`, `outputs/`, `README.md`, `Dockerfile`). Its [README](TIET_Opus5.5high/README.md) has
setup, data used, detailed results and the integrity disclosure.

<details>
<summary><b>Example output</b> (P01_12, 174 s kitchen video)</summary>

```json
{
  "label": {"name": "cooking", "score": 0.8358},
  "actions": [{"verb": "pour", "noun": "milk", "segment": [138.07, 143.84], "score": 0.70}, "…"],
  "highlights": [{"segment": [58.47, 64.03]}, {"segment": [65.47, 69.53]}, "…"]
}
```
6 windows, 25.9 s of 173.8 s (14.9 %). The surfing sample gets `surfing 0.95` and 2 windows on the wave rides.
</details>

## 🎬 Video

[![Watch the video](demo/thumbnail.png)](demo/TIET_Opus5.5high_video.mp4)

**[▶ Watch the video (5 min, 1080p)](demo/TIET_Opus5.5high_video.mp4)** · [Google Drive](https://drive.google.com/drive/folders/1gG_aLcU4Mp3Nq-dPiHhkLjqznKbv4hbD?usp=drive_link):
the final architecture, how each stage works, real outputs, the path from v1 to v10, results, and where the system
can be used.

## 📁 Repository

| Folder | Contents |
|---|---|
| `TIET_Opus5.5high/` | the submission: inference code, all model weights (large ones as <100 MB parts, rejoined by run.sh), 187 output JSONs |
| `demo/portal/` | the interactive demo portal (server, pipeline tracer, single-file UI, stored traces) |
| `demo/` | the 5-minute video, its thumbnail and the README screenshots |
| `TIET_Opus5.5high_PPT.pdf` | Round 2 presentation |
| `tools/` | development only: training scripts for our models, evaluation, tuning and integrity checks (never imported at inference) |
| `research/` | literature review behind the design choices |
| `AI_DISCLOSURE.md` | how AI assistance (Claude Code) was used, and the AI models inside the system |
| `PROGRESS.md` | experiment log (every change, kept or rejected, with its cross-validation result) |
| `Student package_track04/` | the organiser's student kit (manifest, classes, TEAM_README) |

## 👥 Team

**Vyom Khanna · Sanyam Ahuja · Abhinav Saini · Aarav Gupta** · Thapar Institute of Engineering and Technology (TIET)
