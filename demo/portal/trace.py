"""Run the real v10 pipeline on one video and record every intermediate decision for the demo portal.

    python trace.py <video> <trace.json>

Same steps and settings as prism.pipeline.run (the final highlights/label/actions are the pipeline's own),
plus the evidence behind them: CLIP votes per frame, detections, LaViLa re-checks, density, greedy picks,
local search, widening, and the sports signals. Progress events are printed as lines starting with "@@".
"""
from __future__ import annotations

import base64
import dataclasses
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", "..", "TIET_Opus5.5high"))
sys.path.insert(0, os.path.join(PKG, "code"))

from prism import config as C  # noqa: E402
from prism import highlights as H  # noqa: E402
from prism.video_io import _tool, frames_at, probe  # noqa: E402

T0 = time.perf_counter()


def ev(kind, **kw):
    kw.update(kind=kind, t=round(time.perf_counter() - T0, 2))
    print("@@" + json.dumps(kw), flush=True)


def r(x, d=3):
    return [round(float(v), d) for v in np.asarray(x).ravel()]


def thumbs(path, times, w=320):
    """JPEG thumbnails (base64) at the given times, 16:9-ish, fast input seeking, in parallel."""
    def one(t):
        p = subprocess.run([_tool("ffmpeg"), "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", path,
                            "-frames:v", "1", "-vf", f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "mjpeg",
                            "-q:v", "5", "-"], capture_output=True)
        return base64.b64encode(p.stdout).decode() if p.returncode == 0 and p.stdout else ""
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, times))


def sq_jpeg(frames):
    """uint8 [N,224,224,3] -> base64 JPEGs at 112 px (the exact frames CLIP saw)."""
    from PIL import Image
    import io
    out = []
    for f in frames:
        b = io.BytesIO()
        Image.fromarray(f).resize((112, 112)).save(b, "JPEG", quality=70)
        out.append(base64.b64encode(b.getvalue()).decode())
    return out


def fingerprint(x):
    """[T, D] features -> [T, 3] RGB 0..255 from the top-3 principal components (a picture of the features)."""
    x = np.asarray(x, np.float32)
    if len(x) < 4:
        return [[90, 90, 90]] * len(x)
    x = x - x.mean(0)
    u = np.linalg.svd(x, full_matrices=False)[0][:, :3]
    lo, hi = np.percentile(u, 2, 0), np.percentile(u, 98, 0)
    c = np.clip((u - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    return (40 + 215 * c).astype(int).tolist()


def coverage_trace(sel, dur, density, greedy, after_ls, after_fill, final_segs):
    """Expected distinct pairs gained by each window, with the pairs it adds (same p as select_coverage)."""
    from prism.select_coverage import CovCfg
    cfg = CovCfg()
    acts = sorted(sel, key=lambda x: -x["score"])[: cfg.max_instances]
    if not acts:
        return {}
    mids = np.array([(a["segment"][0] + a["segment"][1]) / 2 for a in acts])
    sc = np.array([a["score"] for a in acts], float)
    p = np.clip((sc / max(sc.max(), 1e-9)) ** cfg.calib_pow, 0, cfg.p_cap)
    keys = [(a["verb"], a["noun"]) for a in acts]

    def F(ws):
        res = {}
        for (s, e) in ws:
            for i in np.where((mids >= s) & (mids <= e))[0]:
                res[keys[i]] = res.get(keys[i], 1.0) * (1 - p[i])
        return sum(1 - v for v in res.values()), res

    steps, prev, prev_res = [], 0.0, {}
    for k in range(len(greedy)):
        val, res = F(greedy[: k + 1])
        new = {}
        s, e = greedy[k]
        for i in np.where((mids >= s) & (mids <= e))[0]:
            if keys[i] not in prev_res:
                new[keys[i]] = max(new.get(keys[i], 0.0), p[i])
        top = sorted(new.items(), key=lambda kv: -kv[1])[:5]
        steps.append({"seg": r(greedy[k], 2), "gain": round(val - prev, 2), "total": round(val, 2),
                      "new": [f"{v} {n}" for (v, n), _ in top], "n_new": len(new)})
        prev, prev_res = val, res
    # pair points for the timeline (midpoint, p) — strongest instance per pair
    pts = {}
    for i in range(len(acts)):
        if p[i] >= 0.02 and (keys[i] not in pts or p[i] > pts[keys[i]][1]):
            pts[keys[i]] = (mids[i], p[i])
    return {"steps": steps, "objective": {"greedy": round(F(greedy)[0], 2), "local_search": round(F(after_ls)[0], 2),
                                          "final": round(F(final_segs)[0], 2)},
            "after_ls": [r(w, 2) for w in after_ls], "after_fill": [r(w, 2) for w in after_fill],
            "pairs": [{"t": round(float(t), 2), "p": round(float(q), 3), "label": f"{v} {n}"}
                      for (v, n), (t, q) in sorted(pts.items(), key=lambda kv: -kv[1][1])[:400]],
            "n_sel": len(acts), "n_pairs": len(set(keys))}


def run(video, out_path):
    import torch  # noqa: F401  (fail early if the env is wrong)
    from prism import pipeline as P
    from prism import select_coverage as SC
    from prism import sports
    from prism.clip_model import Clip

    tr = {"video_id": os.path.splitext(os.path.basename(video))[0], "timings": {}}
    tm = tr["timings"]
    ev("stage", id="probe", msg="Probing video")
    info = probe(video)
    dur = info["duration"]
    tr.update(duration=round(dur, 3), width=info.get("width"), height=info.get("height"), fps=info.get("fps"))
    ev("info", duration=dur, width=info.get("width"), height=info.get("height"), fps=info.get("fps"))

    ev("stage", id="strip", msg="Grabbing a filmstrip for the timeline")
    st = np.linspace(0, dur, 41)[:-1] + dur / 80
    tr["strip"] = {"times": r(st, 2), "jpg": thumbs(video, st, 240)}

    ev("stage", id="router", msg=f"Router: {C.LABEL_NUM_FRAMES} evenly spaced frames -> CLIP ViT-L/14")
    t0 = time.perf_counter()
    times = (np.arange(C.LABEL_NUM_FRAMES) + 0.5) * dur / C.LABEL_NUM_FRAMES
    lab_frames = frames_at(video, times)
    clip = Clip()
    emb = clip.encode_frames(lab_frames)
    name, score, mean = clip.predict_label(emb)
    names, ce = clip.class_embeddings()
    logits = float(clip.model.logit_scale.detach().exp()) * emb @ ce.T
    pf = np.exp(logits - logits.max(1, keepdims=True))
    pf /= pf.sum(1, keepdims=True)
    tr["router"] = {"times": r(times, 2), "jpg": sq_jpeg(lab_frames), "classes": names,
                    "frame_top": [[names[int(i)], round(float(pf[k, i]), 3)] for k, i in enumerate(pf.argmax(1))],
                    "probs": {k: round(v, 4) for k, v in mean.items()}}
    tr["label"] = {"name": name, "score": round(min(max(score, 0.0), 1.0), 4)}
    tr["branch"] = "action" if name == "cooking" else "highlight"
    ev("label", name=name, score=round(score, 4), branch=tr["branch"])

    frames = ts = femb = None
    if name != "cooking":
        ev("stage", id="decode", msg="Sports branch: decoding every frame at 2 fps")
        t1 = time.perf_counter()
        frames, ts = P.read_frames(video, fps=sports.FPS, size=224)
        tm["decode2fps"] = time.perf_counter() - t1
        ev("stage", id="clipall", msg=f"CLIP embeddings for {len(frames)} frames + exciting/boring prompts")
        femb = clip.encode_frames(frames)
        text_pos, text_neg = clip.encode_text(sports.GENERIC_POS), clip.encode_text(sports.GENERIC_NEG)
    del clip
    P._free()
    tm["clip"] = time.perf_counter() - t0

    actions = []
    if name == "cooking":
        ev("stage", id="slowfast", msg="SlowFast-R50: 2304-d features every 0.53 s")
        t0 = time.perf_counter()
        F = P.epic_features(video)
        tm["slowfast"] = time.perf_counter() - t0
        ev("info", feat_steps=int(len(F["feats"])))

        # detectors (recorded), then the pipeline's own action builder with the same detections
        from prism.epic_detector import ActionFormerEPIC
        with open(C.CLASSES_JSON) as f:
            cls = json.load(f)
        det = {}
        real_init = ActionFormerEPIC.detect

        def rec_detect(self, feats, d):
            out = real_init(self, feats, d)
            det[self.kind] = out
            ev("stage", id=f"af_{self.kind}", msg=f"ActionFormer {self.kind} detector: {len(out[0])} segments")
            return out
        ActionFormerEPIC.detect = rec_detect
        lav_seen = {}
        real_lav = P.epic_lavila

        def rec_lav(v, segs):
            ev("stage", id="lavila", msg=f"LaViLa TimeSformer-L re-checks the top {len(segs)} verb segments (16 frames each)")
            pv, pn = real_lav(v, segs)
            lav_seen.update(segs=segs, pv=pv, pn=pn)
            return pv, pn
        P.epic_lavila = rec_lav
        ev("stage", id="detect", msg="ActionFormer: verb (97) + noun (300) detectors")
        t0 = time.perf_counter()
        actions, dens, sel = P.epic_actions(F, dur, tm, video=video)
        ActionFormerEPIC.detect, P.epic_lavila = real_init, real_lav
        ev("stage", id="pair", msg=f"Pairing + merge + noun context + cap-aware ranking: {len(actions)} actions")

        def dets(kind, names_, k=160):
            s, sc_, lab = det[kind]
            o = np.argsort(-sc_)[:k]
            return [[round(float(s[i, 0]), 2), round(float(s[i, 1]), 2), round(float(sc_[i]), 3), names_[int(lab[i])]] for i in o]
        tr["cooking"] = {"feat_steps": int(len(F["feats"])), "step_sec": round(16 / 30, 4),
                         "feat_rgb": fingerprint(F["feats"]), "feat_t": r(F["t_center"], 2),
                         "density": r(dens[0], 3), "density_t": r(dens[1], 2),
                         "verb_dets": dets("verb", cls["verbs"]), "noun_dets": dets("noun", cls["nouns"]),
                         "n_verb_dets": int(len(det["verb"][0])), "n_noun_dets": int(len(det["noun"][0]))}
        if lav_seen:
            segs, pv, pn = lav_seen["segs"], lav_seen["pv"], lav_seen["pn"]
            conf = (pv.max(1) * pn.max(1))
            pick, seen = [], set()  # six confident re-checks with different (verb, noun) answers
            for i in np.argsort(-conf):
                key = (int(pv[i].argmax()), int(pn[i].argmax()))
                if key not in seen:
                    seen.add(key)
                    pick.append(int(i))
                if len(pick) == 6:
                    break
            pick.sort(key=lambda i: segs[i, 0])
            cards = []
            mids = [(segs[i, 0] + segs[i, 1]) / 2 for i in pick]
            imgs = thumbs(video, mids, 320)
            for k, i in enumerate(pick):
                cards.append({"seg": r(segs[i], 2), "jpg": imgs[k],
                              "verbs": [[cls["verbs"][j], round(float(pv[i, j]), 3)] for j in np.argsort(-pv[i])[:3]],
                              "nouns": [[cls["nouns"][j], round(float(pn[i, j]), 3)] for j in np.argsort(-pn[i])[:3]]})
            tr["cooking"].update(n_lavila=int(len(segs)), lavila_cards=cards, lavila_segs=[r(s_, 2) for s_ in segs[:300]])

        ev("stage", id="select", msg="Highlights: greedy budgeted max-coverage + density bonus")
        t0 = time.perf_counter()
        rec = {}
        real_ls, real_fill, real_widen = SC._local_search, SC._fill, SC._widen

        def ls(W, *a, **k):
            rec["greedy"] = list(W)
            out = real_ls(W, *a, **k)
            rec["ls"] = list(out)
            ev("stage", id="localsearch", msg=f"Local search: move / resize / swap {len(out)} windows")
            return out

        def fill(ch, *a, **k):
            out = real_fill(ch, *a, **k)
            rec["fill"] = list(out)
            return out

        def widen(segs_, *a, **k):
            rec["pre_widen"] = list(segs_)
            out = real_widen(segs_, *a, **k)
            ev("stage", id="widen", msg="Widen windows with the leftover budget -> 14.9 %")
            return out
        SC._local_search, SC._fill, SC._widen = ls, fill, widen
        segs = SC.select(sel, dur, SC.CovCfg(), density=dens) or H.uniform_segments(dur)
        SC._local_search, SC._fill, SC._widen = real_ls, real_fill, real_widen
        greedy = rec.get("greedy", segs)
        after_ls = rec.get("ls", greedy)
        after_fill = after_ls + rec.get("fill", [])
        tr["cooking"]["coverage"] = coverage_trace(sel, dur, dens, greedy, after_ls, after_fill, segs)
        tr["cooking"]["widened"] = [r(w, 2) for w in segs]
    else:
        ev("stage", id="signals", msg="Scoring every moment: motion, scene change, CLIP 'exciting', contrast ...")
        t0 = time.perf_counter()
        imp = sports.importance(frames, femb, ts, dur, text_pos, text_neg)
        # the same signals, recorded for display (identical formulas to sports.importance)
        grey = frames[:, ::4, ::4].mean(-1).astype(np.float32)
        n = len(ts)
        raw = {"change": np.concatenate([[0.0], 1 - np.sum(femb[1:] * femb[:-1], 1)]),
               "motion": np.concatenate([[0.0], np.abs(np.diff(grey, axis=0)).mean((1, 2))]),
               "prompt": (femb @ text_pos.T).max(1) - (femb @ text_neg.T).max(1),
               "bright": grey.mean((1, 2)), "contrast": grey.std((1, 2)), "center": -np.abs(ts / dur - 0.5)}
        sim = femb @ femb.T
        raw["local_unique"] = -np.array([sim[i, max(0, i - 20):i + 21].mean() for i in range(n)])
        sig = {k: sports._smooth(sports._z(v), 3) for k, v in raw.items()}
        for k in (5, 11, 21):
            sig[f"motion_s{k}"] = sports._smooth(sig["motion"], k)
        sig["change_s11"] = sports._smooth(sig["change"], 11)
        assert np.allclose(sum(w * sig[k] for k, w in sports.WEIGHTS.items()), imp, atol=1e-5)
        ev("stage", id="peaks", msg="Importance = ridge mix of 11 weighted signals -> 4 s peak windows")
        peaks = H.peaks_to_segments(imp, ts, dur, seg_len=sports.SEG_LEN)
        segs = list(peaks)
        if C.SPORTS_WIDEN and segs:
            left = H.budget_seconds(dur) - sum(e - s for s, e in segs)
            if left > 0.05:
                ev("stage", id="widen", msg="Widen windows with the leftover budget -> 14.9 %")
                segs = SC._widen(sorted(segs), dur, left)
        cs = np.cumsum(np.concatenate([[0.0], imp]))
        steps = []
        for s, e in peaks:
            lo, hi = np.searchsorted(ts, s), np.searchsorted(ts, e, "right")
            steps.append({"seg": r((s, e), 2), "score": round(float((cs[hi] - cs[lo]) / max(hi - lo, 1)), 3)})
        k = max(1, len(ts) // 600)
        tr["sports"] = {"ts": r(ts[::k], 2), "importance": r(imp[::k]), "feat_rgb": fingerprint(femb[::k]),
                        "signals": {key: r(sig[key][::k]) for key in raw},
                        "weights": sports.WEIGHTS, "n_frames": int(n),
                        "peaks": steps, "widened": [r(w, 2) for w in segs],
                        "prompts_pos": sports.GENERIC_POS, "prompts_neg": sports.GENERIC_NEG}
        imgs = thumbs(video, [ (s + e) / 2 for s, e in peaks[:6]], 320)
        tr["sports"]["peak_jpg"] = imgs

    hls = H.finalize(segs, dur)
    tm["select"] = time.perf_counter() - t0
    obj = {"team_id": C.TEAM_ID, "video_id": tr["video_id"], "duration_sec": round(dur, 2),
           "label": tr["label"], "actions": actions, "highlights": hls}
    from prism.validate import validate_obj
    errs, _ = validate_obj(obj)
    tr["valid"] = not errs
    tr["output"] = obj
    tr["budget"] = {"cap_sec": round(C.BUDGET * dur, 2), "used_sec": round(sum(h["segment"][1] - h["segment"][0] for h in hls), 2)}
    tr["timings"] = {k: round(v, 2) for k, v in tm.items()}
    tr["total_sec"] = round(time.perf_counter() - T0, 1)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tr, f)
    ev("done", valid=tr["valid"], highlights=len(hls), actions=len(actions), used=tr["budget"]["used_sec"],
       cap=tr["budget"]["cap_sec"], total=tr["total_sec"])


if __name__ == "__main__":
    try:
        run(os.path.abspath(sys.argv[1]), sys.argv[2])
    except Exception as e:  # report to the portal, then fail
        import traceback
        ev("error", msg=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:])
        raise
