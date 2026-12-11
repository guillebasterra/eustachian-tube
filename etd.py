#!/usr/bin/env python3
"""Home sonotubometry for Eustachian tube function.

Setup: one in-ear bud at the nostril (same side as the ear under test) plays
a probe made of steady tones; the lapel mic sits at the entrance of the ear
canal. When the tube opens during a swallow, more probe sound reaches the
middle ear / canal and the tone level at the mic rises for ~100-500 ms, then
falls back.

Commands:
  python etd.py identify                 # which output is the bud
  python etd.py placement                # adjust bud + mic until the probe is steady
  python etd.py run --ear L              # baseline + cued swallows, saves wav+json
  python etd.py run --ear L --no-probe   # control: same swallows, probe off
  python etd.py analyze data/<file>.wav  # (re)score and plot a recording
"""
import argparse, json, sys, time, threading
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile
from scipy import signal
from scipy.ndimage import minimum_filter1d

FS = 48000
DATA = Path(__file__).parent / "data"
# The AB13X USB mic input records nothing above ~7.6 kHz, so keep every probe tone below 7.3 kHz.
TONES = [5000, 6000, 7000]
CTRL_OFFSET = 300                    # control ("neighbour") bands sit +/- this far from each tone
DEFAULT_AMP = 0.5

# placement gate
GATE_MEAN_DB = 15.0                  # mean tone-above-neighbours across tones
GATE_MIN_DB = 8.0                    # every single tone at least this far above its neighbours
GATE_HOLD_S = 10.0                   # ...continuously for this long
GATE_TIMEOUT_S = 90.0

# scoring
MIN_RISE_S = 0.10                    # a rise must last this long (rejects clicks)
RETURN_FRAC = 0.5                    # an opening must fall back below this fraction of the threshold
AUDIBLE_DB = 6.0                     # a tone counts as reaching the mic above this gap


def find_dev(name, kind):
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    raise RuntimeError(f"no {kind} device matching {name!r}")


def probe_signal(dur, amp):
    t = np.arange(int(FS * dur)) / FS
    rng = np.random.default_rng(0)
    x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in TONES) / len(TONES)
    r = int(0.05 * FS)
    x[:r] *= np.linspace(0, 1, r); x[-r:] *= np.linspace(1, 0, r)
    return (amp * x).astype("float32")


def duplex(out_dev, in_dev, play, in_ch=1, on_tick=None, on_block=None):
    """Play `play` (mono) on out_dev while recording in_dev. Returns mono recording."""
    buf = []
    def cb(d, frames, t, status):
        buf.append(d[:, 0].copy())
        if on_block:
            on_block(d[:, 0])
    with sd.InputStream(device=in_dev, channels=in_ch, samplerate=FS, dtype="float32", callback=cb):
        time.sleep(0.2)
        start = time.time()
        sd.play(np.column_stack([play, play]), FS, device=out_dev)
        if on_tick:
            on_tick(start)
        sd.wait()
        time.sleep(0.2)
    return np.concatenate(buf), 0.2  # recording, approximate playback start offset (s)


class LevelMeter:
    """Turns audio blocks into ~20 Hz readings of how far each probe tone stands above its neighbours."""
    N = 4096

    def __init__(self, sink=None):
        self.buf = np.zeros(0, "float32"); self.pending = 0; self.sink = sink; self.last = None

    def __call__(self, block):
        self.buf = np.concatenate([self.buf, block])[-self.N:]
        self.pending += len(block)
        if self.pending < 2400 or len(self.buf) < self.N:
            return
        self.pending = 0
        X = np.abs(np.fft.rfft(self.buf * np.hanning(self.N))) ** 2
        f = np.fft.rfftfreq(self.N, 1 / FS)
        band = lambda lo, hi: 10 * np.log10(X[(f >= lo) & (f < hi)].mean() + 1e-20)
        tones = [band(t - 30, t + 30) for t in TONES]
        ctrls = [np.mean([band(t + s * CTRL_OFFSET - 80, t + s * CTRL_OFFSET + 80) for s in (-1, 1)]) for t in TONES]
        gaps = [a - b for a, b in zip(tones, ctrls)]
        self.last = dict(t=time.time(), tone=float(np.mean(tones)), ctrl=float(np.mean(ctrls)),
                         low=band(80, 1000), gaps=gaps)
        if self.sink:
            self.sink(self.last)


# ---------------------------------------------------------------- identify
OUTPUT_CANDIDATES = ["External Headphones", "AB13X"]


def identify(mic="AB13X", on_block=None):
    """Play a short quiet probe on each candidate output; return probe SNR at the mic for each."""
    in_dev = find_dev(mic, "input")
    res = []
    for name in OUTPUT_CANDIDATES:
        try:
            out = find_dev(name, "output")
        except RuntimeError:
            continue
        rec, _ = duplex(out, in_dev, probe_signal(1.5, 0.05), on_block=on_block)
        res.append(dict(output=name, snr_db=round(tone_snr(rec), 1)))
    return res


def cmd_identify(a):
    input("Hold ONE in-ear bud right against the lapel mic foam, then press Enter.")
    for r in identify(a.mic):
        print(f"  output '{r['output']}': probe SNR at mic = {r['snr_db']:5.1f} dB")
    print("The output with the high SNR (>20 dB) is the bud. Use it with --out.")


def tone_snr(x, tones=None):
    f, P = signal.welch(x, FS, nperseg=8192)
    s = [10 * np.log10(P[np.argmin(abs(f - t))] / np.median(P[(abs(f - t) > 100) & (abs(f - t) < 600)]))
         for t in (tones or TONES)]
    return float(np.mean(s))


# ---------------------------------------------------------------- placement gate
def placement(mic="AB13X", out="External Headphones", amp=DEFAULT_AMP, on_reading=None, stop=None):
    """Play the probe until every tone is steadily audible for GATE_HOLD_S, or GATE_TIMEOUT_S passes.

    on_reading(reading, stable_s) is called ~20x/s. Returns dict(passed, stable_s, best_s, mean_gap_db).
    """
    in_dev, out_dev = find_dev(mic, "input"), find_dev(out, "output")
    state = dict(stable=0.0, best=0.0, prev=None, gaps=[])

    def sink(r):
        g = r["gaps"]
        ok = np.mean(g) >= GATE_MEAN_DB and min(g) >= GATE_MIN_DB
        dt = 0.0 if state["prev"] is None else r["t"] - state["prev"]
        state["prev"] = r["t"]
        state["stable"] = state["stable"] + dt if ok else 0.0
        state["best"] = max(state["best"], state["stable"])
        state["gaps"].append(np.mean(g))
        if on_reading:
            on_reading(r, state["stable"])

    meter = LevelMeter(sink)
    with sd.InputStream(device=in_dev, channels=1, samplerate=FS, dtype="float32",
                        callback=lambda d, *_: meter(d[:, 0].copy())):
        sd.play(np.column_stack([probe_signal(GATE_TIMEOUT_S, amp)] * 2), FS, device=out_dev)
        t0 = time.time()
        while time.time() - t0 < GATE_TIMEOUT_S:
            if state["stable"] >= GATE_HOLD_S or (stop and stop()):
                break
            time.sleep(0.05)
        sd.stop()
    return dict(passed=state["stable"] >= GATE_HOLD_S, stable_s=round(state["stable"], 1),
                best_s=round(state["best"], 1),
                mean_gap_db=round(float(np.median(state["gaps"][-40:])), 1) if state["gaps"] else None,
                at=time.time())


def cmd_placement(a):
    print(f"Probe on. Move bud and mic until every tone is >= {GATE_MIN_DB:.0f} dB and the mean is "
          f">= {GATE_MEAN_DB:.0f} dB above the neighbours for {GATE_HOLD_S:.0f} s.")
    def show(r, st):
        print(f"\r  gaps {' '.join(f'{g:5.1f}' for g in r['gaps'])} dB | stable {st:4.1f}/{GATE_HOLD_S:.0f} s   ",
              end="", flush=True)
    res = placement(a.mic, a.out, a.amp, on_reading=show)
    print(f"\n{'PASSED' if res['passed'] else 'NOT PASSED'}: {res}")
    return res


# ---------------------------------------------------------------- run
def record_run(ear, no_probe=False, amp=DEFAULT_AMP, swallows=6, interval=10.0, baseline=8.0, note="",
               mic="AB13X", out="External Headphones", on_start=None, on_block=None, placement_result=None):
    """Record one swallow run. on_start(start_epoch, cues) fires when playback begins."""
    DATA.mkdir(exist_ok=True)
    in_dev, out_dev = find_dev(mic, "input"), find_dev(out, "output")
    cues = [baseline + i * interval for i in range(swallows)]
    dur = cues[-1] + interval
    amp = 0.0 if no_probe else amp
    play = probe_signal(dur, amp) if amp > 0 else np.zeros(int(FS * dur), "float32")
    rec, off = duplex(out_dev, in_dev, play, on_tick=(lambda st: on_start(st, cues)) if on_start else None,
                      on_block=on_block)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"{stamp}_{ear}{'_ctrl' if no_probe else ''}"
    wavfile.write(DATA / f"{tag}.wav", FS, rec.astype("float32"))
    meta = dict(ear=ear, probe=not no_probe, amp=amp, tones=TONES, cues=[c + off for c in cues],
                note=note, mic=sd.query_devices(in_dev)["name"], out=sd.query_devices(out_dev)["name"],
                placement=placement_result)
    (DATA / f"{tag}.json").write_text(json.dumps(meta, indent=2))
    return analyze(DATA / f"{tag}.wav")


def cmd_run(a):
    cues = [a.baseline + i * a.interval for i in range(a.swallows)]
    gate = None
    if not a.no_probe and not a.skip_gate:
        print("Placement check first (skip with --skip-gate).")
        gate = cmd_placement(a)
        if not gate["passed"]:
            sys.exit("Placement not steady enough; adjust and try again (or --skip-gate).")
    print(f"\nEar {a.ear} | probe {'OFF (control)' if a.no_probe else f'ON amp={a.amp}'} | "
          f"{a.swallows} swallows, {cues[-1] + a.interval:.0f}s")
    print("Sip of water ready. Sit still, mouth closed, breathe through the other nostril.")
    input("Press Enter to start...")

    def ticker(start):
        def loop():
            ci = 0
            while ci < len(cues):
                now = time.time() - start
                nxt = cues[ci] - now
                if nxt <= 0:
                    print(f"\r  >>> SWALLOW NOW ({ci+1}/{len(cues)}) <<<        ", flush=True); ci += 1
                elif nxt <= 3:
                    print(f"\r  swallow in {int(np.ceil(nxt))}...                ", end="", flush=True)
                else:
                    print(f"\r  rest... ({now:4.0f}s)                    ", end="", flush=True)
                time.sleep(0.05)
        threading.Thread(target=loop, daemon=True).start()

    s = record_run(a.ear, a.no_probe, a.amp, a.swallows, a.interval, a.baseline, a.note, a.mic, a.out,
                   on_start=lambda st, c: ticker(st), placement_result=gate)
    print(f"\nSaved data/{s['file']}")


# ---------------------------------------------------------------- analysis
def band_db(f, S, lo, hi):
    m = (f >= lo) & (f < hi)
    return 10 * np.log10(S[m].mean(0) + 1e-20)


def classify(rel, absgap, lt, thr):
    """Classify one swallow-locked (probe - neighbours) trace.

    rel    : change in tones-minus-neighbours relative to the pre-swallow baseline (dB)
    absgap : tones-minus-neighbours itself (dB); must stay above AUDIBLE_DB during the rise, so
             loud broadband noise (or a run with the probe off) can never look like an opening

    open : rises above thr for >= MIN_RISE_S within [-0.3, +1] s, then falls back
           (mean over [1.5, 3] s below RETURN_FRAC * thr)
    step : rises the same way but stays up -> the coupling shifted, not a tube opening
    none : no sustained rise
    """
    win = (lt > -0.3) & (lt < 1.0)
    n = max(1, int(round(MIN_RISE_S / (lt[1] - lt[0]))))
    # both conditions held together for >= MIN_RISE_S; peak is the held rise where they hold
    margin = np.minimum(rel - thr, absgap - AUDIBLE_DB)
    held = minimum_filter1d(margin, n, mode="nearest")[win]
    qualifies = held.max() > 0
    peak = float(minimum_filter1d(rel, n, mode="nearest")[win].max())   # for display
    after = float(rel[(lt > 1.5) & (lt < 3.0)].mean())
    if not qualifies:
        kind = "none"
    elif after < RETURN_FRAC * thr:
        kind = "open"
    else:
        kind = "step"
    return kind, peak, after


def analyze(path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = Path(path)
    fs, x = wavfile.read(path)
    if len(x) < 5 * fs:
        raise RuntimeError(f"recording is only {len(x)/fs:.1f} s long; the mic stream probably stalled")
    meta = json.loads(path.with_suffix(".json").read_text())
    tones = meta.get("tones", TONES)
    hop = int(0.01 * fs)
    f, t, S = signal.stft(x, fs, nperseg=2048, noverlap=2048 - hop, boundary=None)
    S = np.abs(S) ** 2

    tone_k = np.array([band_db(f, S, ft - 40, ft + 40) for ft in tones])
    ctrl_k = np.array([np.mean([band_db(f, S, ft + s * CTRL_OFFSET - 80, ft + s * CTRL_OFFSET + 80)
                                for s in (-1, 1)], 0) for ft in tones])
    tone, ctrl = tone_k.mean(0), ctrl_k.mean(0)
    low = band_db(f, S, 80, 1000)                          # swallow sound (bone/soft tissue)
    sm = lambda y, n=5: np.convolve(y, np.ones(n) / n, "same")
    tone, ctrl, low = sm(tone), sm(ctrl), sm(low)

    # coupling: share of the run where every tone reaches the mic (meaningless for probe-off controls)
    gap_k = np.array([sm(a - b, 25) for a, b in zip(tone_k, ctrl_k)])
    edge = (t > 1) & (t < t[-1] - 1)
    audible = (gap_k.min(0) > AUDIBLE_DB)[edge]
    coupling = float(audible.mean()) if meta["probe"] else None

    # align each epoch on the actual swallow sound: max low-band energy within [-1, +3] s of the cue
    pre, post = 2.0, 3.0
    lags = np.arange(-int(pre / 0.01), int(post / 0.01))
    ep_t, ep_c, ep_a, onsets = [], [], [], []
    for c in meta["cues"]:
        w = (t > c - 1) & (t < c + 3)
        if not w.any():
            continue
        i0 = np.where(w)[0][np.argmax(low[w])]
        idx = i0 + lags
        if idx[0] < 0 or idx[-1] >= len(t):
            continue
        base = slice(i0 - int(1.5 / 0.01), i0 - int(0.5 / 0.01))
        ep_t.append(tone[idx] - tone[base].mean()); ep_c.append(ctrl[idx] - ctrl[base].mean())
        ep_a.append((tone - ctrl)[idx])
        onsets.append(t[i0])
    ep_t, ep_c = np.array(ep_t), np.array(ep_c)
    lt = lags * 0.01
    rel = ep_t - ep_c

    # threshold: 3x the resting variation of the held (>= MIN_RISE_S) level, floor 3 dB
    n = max(1, int(round(MIN_RISE_S / 0.01)))
    base_sd = float(np.std([minimum_filter1d(r, n, mode="nearest")[lt < -0.5] for r in rel])) if len(rel) else np.nan
    thr = max(3.0, 3 * base_sd)
    cls = [classify(r, a, lt, thr) for r, a in zip(rel, ep_a)]
    kinds = [c[0] for c in cls]

    teal, ink, muted, rust = "#3D8FA0", "#312F28", "#A7A199", "#B5652B"
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.edgecolor": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#F5F5EF", "axes.facecolor": "#F5F5EF"})
    fig = plt.figure(figsize=(13, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(gs[0, :])
    fm = f < 8000
    Sd = 10 * np.log10(S[fm] + 1e-20)
    ax.pcolormesh(t, f[fm] / 1000, Sd, shading="auto", cmap="Greys",
                  vmin=np.percentile(Sd, 5), vmax=np.percentile(Sd, 99.8))
    for c in meta["cues"]:
        ax.axvline(c, color=teal, lw=.8, ls="--")
    for o, k in zip(onsets, kinds):
        ax.axvline(o, color={"open": teal, "step": rust}.get(k, muted), lw=1.2)
    cp = f"  coupling {coupling:.0%}" if coupling is not None else ""
    ax.set(ylabel="kHz", title=f"{path.stem}   ear {meta['ear']}   probe {'on' if meta['probe'] else 'OFF'}"
           f"   tones {', '.join(f'{v/1000:g}' for v in tones)} kHz{cp}   (dashed = cue, solid = detected swallow)")

    ax = fig.add_subplot(gs[1, :])
    ax.plot(t, tone - np.median(tone), label="probe tones", color=teal, lw=1)
    ax.plot(t, ctrl - np.median(ctrl), label="neighbour bands", color=muted, lw=1)
    ax.plot(t, (low - np.median(low)) / 3, label="swallow sound 80-1000 Hz (/3)", color=ink, lw=.6, alpha=.6)
    if meta["probe"]:
        lost = np.where(edge, gap_k.min(0) <= AUDIBLE_DB, False)
        ax.fill_between(t, -12, -10, where=lost, color=rust, lw=0, label="a tone below audibility")
    for o in onsets:
        ax.axvline(o, color=ink, lw=.5, alpha=.4)
    ax.set(xlabel="s", ylabel="dB re median", title="Band levels over the whole run")
    ax.legend(loc="upper right", fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[2, 0])
    for e, k in zip(rel, kinds):
        ax.plot(lt, e, color={"open": teal, "step": rust}.get(k, muted), alpha=.45, lw=.9)
    if len(rel):
        ax.plot(lt, rel.mean(0), color=ink, lw=2, label="probe − neighbours (mean)")
    ax.axhline(thr, color=ink, ls=":", lw=.8, label=f"threshold {thr:.1f} dB")
    ax.axvline(0, color=ink, lw=.5); ax.axvspan(-.3, 1.0, color=teal, alpha=.06); ax.axvspan(1.5, 3.0, color=muted, alpha=.08)
    ax.set(xlabel="s from swallow sound peak", ylabel="dB change",
           title="Swallow-locked change (shaded: rise window, return window)")
    ax.legend(fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[2, 1])
    if cls:
        xs = np.arange(1, len(cls) + 1)
        ax.bar(xs - .18, [c[1] for c in cls], .36, color=[{"open": teal, "step": rust}.get(k, muted) for k in kinds],
               label="peak (held ≥ 0.1 s)")
        ax.bar(xs + .18, [c[2] for c in cls], .36, color="none", edgecolor=ink, lw=.8, label="level 1.5–3 s after")
        for xi, k in zip(xs, kinds):
            ax.text(xi, 0, k, ha="center", va="bottom", fontsize=8, color=ink)
        ax.axhline(thr, color=ink, ls=":", lw=.8)
        ax.legend(fontsize=8, frameon=False)
    ax.set(xlabel="swallow #", ylabel="dB (probe − neighbours)",
           title="Per swallow: teal = opening (rise and return), rust = step (stays up)")
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=110)
    plt.close(fig)

    summary = dict(file=path.name, png=out.name, ear=meta["ear"], probe=meta["probe"], note=meta.get("note", ""),
                   tones=tones, probe_snr_db=round(tone_snr(x, tones), 1),
                   coupling=round(coupling, 3) if coupling is not None else None,
                   reliable=(coupling is None or coupling >= 0.9),
                   n=len(cls), kinds=kinds, peaks_db=[round(c[1], 2) for c in cls],
                   after_db=[round(c[2], 2) for c in cls], threshold_db=round(thr, 2),
                   positives=kinds.count("open"), steps=kinds.count("step"),
                   placement=meta.get("placement"),
                   mean_curve=dict(t=[round(float(v), 2) for v in lt[::5]],
                                   rel=[round(float(v), 2) for v in (rel.mean(0)[::5] if len(rel) else [])]))
    path.with_suffix(".summary.json").write_text(json.dumps(summary))
    print(json.dumps({k: v for k, v in summary.items() if k != "mean_curve"})); print(f"Plot: {out}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mic", default="AB13X")
    p.add_argument("--out", default="External Headphones")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("identify")
    pl = sp.add_parser("placement"); pl.add_argument("--amp", type=float, default=DEFAULT_AMP)
    r = sp.add_parser("run")
    r.add_argument("--ear", required=True, choices=["L", "R"])
    r.add_argument("--swallows", type=int, default=6)
    r.add_argument("--interval", type=float, default=10)
    r.add_argument("--baseline", type=float, default=8)
    r.add_argument("--amp", type=float, default=DEFAULT_AMP)
    r.add_argument("--no-probe", action="store_true")
    r.add_argument("--skip-gate", action="store_true")
    r.add_argument("--note", default="")
    an = sp.add_parser("analyze"); an.add_argument("wav")
    a = p.parse_args()
    {"identify": cmd_identify, "placement": cmd_placement, "run": cmd_run,
     "analyze": lambda a: analyze(a.wav)}[a.cmd](a)


if __name__ == "__main__":
    main()
