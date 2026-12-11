# eustachian-tube

Home sonotubometry: measure whether the Eustachian tube opens during a swallow, using a pair of wired earbuds and a lapel mic.

> **Not a medical device.** This is a personal self-experiment tool. It has not been validated against clinical tympanometry or sonotubometry, and nothing it shows is a diagnosis.

## How it works

One earbud sits in a nostril and plays three steady tones (5, 6 and 7 kHz). A lapel mic sits at the entrance of the ear canal on the same side. While the tube is closed, only a little of that sound reaches the mic, through tissue and bone. When a swallow opens the tube for about 0.1–0.5 s, the sound has an air path to the middle ear, and the tone level at the mic briefly rises, then falls back.

The bands right next to each tone ("neighbours") act as a control. Swallowing is noisy, so a real opening has to show up as the tones rising *more* than their neighbours.

Each run is 8 s of rest followed by 6 cued swallows, 10 s apart. Every recording is paired with a **control run** (the same swallows with the probe off), which shows what swallow noise and mic movement look like on their own.

## Scoring

For each swallow, aligned on the swallow sound picked up by the mic:

- **opening:** tones-minus-neighbours rises above threshold (3× resting variation, at least 3 dB) for at least 0.1 s, within −0.3 to +1 s of the swallow, while the tones stay audible above their neighbours. It then falls back by 1.5–3 s.
- **step:** the same rise, but it stays up. The bud or mic shifted; this is not a tube opening.
- **none:** no qualifying rise.

A probe run is marked **unreliable** if any tone drops below audibility (6 dB above its neighbours) for more than 10% of the run.

### Placement gate

Probe runs are locked until a placement check passes: every tone at least 8 dB, and their average at least 15 dB, above their neighbours, held for 10 s in a row. A pass unlocks probe runs for 10 minutes. Control runs aren't gated.

## Setup

macOS, Python 3.12+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The defaults expect a USB mic input named `AB13X` and earbuds on `External Headphones`. Change them with `--mic` / `--out`, or in `server.py`. The AB13X input records nothing above about 7.6 kHz, which is why the tones stop at 7 kHz.

## Use

**Panel (recommended):**

```bash
.venv/bin/python server.py
```

Then open http://localhost:8765. It has the explainer, a button for each step, a live swallow countdown with tone levels, and the results with plots.

**Command line:**

```bash
.venv/bin/python etd.py identify                 # which output is the earbud
.venv/bin/python etd.py placement                # adjust until the probe is steady
.venv/bin/python etd.py run --ear L              # placement check, then a swallow run
.venv/bin/python etd.py run --ear L --no-probe   # control run
.venv/bin/python etd.py analyze data/<file>.wav  # rescore and replot a recording
```

Recordings, metadata, summaries and plots go to `data/`, which is git-ignored.

## Files

- `etd.py`: probe generation, audio I/O, placement gate, analysis and plots
- `server.py`: local HTTP server for the panel
- `ui/index.html`: the panel
