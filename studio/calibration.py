# SPDX-License-Identifier: Apache-2.0
"""Build-time auditions. Only the chosen references and routing policy enter a call."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path
import tempfile
import threading
import wave

from bridge.embodiment import OWN_TONES

from . import builder as b
from .delivery import RECIPE, SAMPLER

# Text, cue and fresh listening tests. Never put the cue in the reference transcript.
SCRIPTS = {
    "curious": ("[curious]", "Wait, really? How did you do that?",
                ("Did she know it was you?", "Wait, what happened next?")),
    "playful": ("[smiling]", "Oh, I like the way you think!",
                ("Oh, so now it's my fault.", "You are impossible.", "Well, that lasted about a minute.")),
    "excited": ("[excited]", "That's fantastic news!",
                ("You actually got it!", "Oh my gosh, I'm so happy for you!")),
    "soft": ("[softly]", "Yeah. I wish I could give you a hug.",
             ("Hey, you did what you could.", "I bet you really miss her.")),
    "thoughtful": ("[thoughtful]", "I think I see it a little differently now.",
                   ("Maybe that's what made it work.", "I keep coming back to that last part.",
                    "I wonder if he knew all along.")),
    # Feelings that a cue alone barely changes the main voice for. Their lines are performed.
    "sarcastic": ("[sarcastic]", "Oh, wow. No, really, that is just brilliant. I am so impressed. Please, tell me more.",
                  ("Oh sure, because that always works.", "Wow, what a completely original idea.")),
    "angry": ("[angry]", "Are you kidding me? I am so sick of this. Just stop!",
              ("No. I asked you not to tell anyone.", "I'm not laughing. That was really unfair.")),
    "upset": ("[upset]", "You promised me. You promised, and then you just forgot about it.",
              ("I thought you'd at least remember.", "That actually hurt, you know.")),
}
PERFORMED = {"temperature": 1.0, "top_p": 0.92}  # a take of one of those, which otherwise comes out as calm as the voice it is made from
TAKE_SEEDS = (9903, 9956, 10009, 1337, 2275, 8128)
TEST_SEEDS = (6061, 6083, 6121)
_LOCK = threading.Lock()


def contour(wav: bytes) -> dict[str, float]:
    """Track periodic frames in voiced time, so pauses and trailing silence don't move the accent."""
    import numpy as np

    with wave.open(io.BytesIO(wav)) as f:
        if f.getsampwidth() != 2:
            return {}
        hz = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, f.getnchannels()).mean(1)
    stride = max(1, hz // 10000)
    x = x[:len(x) // stride * stride].reshape(-1, stride).mean(1)
    hz /= stride
    size = int(0.046 * hz)
    if len(x) < size or hz < 4000:
        return {}
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::int(hz * 0.01)]
    y = frames - frames.mean(1, keepdims=True)
    energy = np.cumsum(y * y, axis=1)
    rms = np.sqrt(energy[:, -1] / size)
    # Normalised autocorrelation. Prefer the first strong peak to its octave-down multiple.
    lags = np.arange(int(hz / 520), int(hz / 65) + 1)
    ac = np.fft.irfft(abs(np.fft.rfft(y, n=size * 2)) ** 2)[:, lags]
    ac /= np.sqrt(energy[:, -1-lags] * (energy[:, -1:] - energy[:, lags-1]) + 1.0)
    peaks = (ac[:, 1:-1] > ac[:, :-2]) & (ac[:, 1:-1] >= ac[:, 2:])
    quality = np.where(peaks, ac[:, 1:-1], 0.0)
    voiced = (rms > max(40, np.percentile(rms, 95) * 0.07)) & (quality.max(1) > 0.55)
    best = (quality >= quality.max(1, keepdims=True) * 0.91).argmax(1)
    st = 12 * np.log2(hz / lags[best[voiced] + 1])
    if len(st) < 16:
        return {}
    st = np.median(np.lib.stride_tricks.sliding_window_view(st, 5), axis=1)
    start, middle, end = np.split(st, [len(st) // 4, len(st) * 3 // 4])
    return {k: round(float(v), 2) for k, v in dict(
        hz=2 ** (np.median(st) / 12), span=np.percentile(st, 90) - np.percentile(st, 10),
        accent=np.percentile(middle, 80) - np.median(start),
        turn=np.median(end) - np.percentile(middle, 25),
        fade=20 * np.log10(np.median(rms[voiced][-len(end):]) / np.median(rms[voiced][:len(start)])),
        voiced=voiced.mean(),
    ).items()}


def score(mood: str, m: dict, anchor: dict) -> float | None:
    """Bounded targets in semitones relative to this speaker, never a contest for highest F0."""
    if (not 0.75 <= m["dur"] <= 12 or m["rms"] < -40 or m["said"] < 0.84
            or not m.get("hz") or not anchor.get("hz") or m["voiced"] < 0.14):
        return None
    lift = 12 * math.log2(m["hz"] / anchor["hz"])
    # In a short exclamation the stressed vowel can occupy most of the voiced frames.
    # Allow that accent to move the median, while guarding against a sustained octave shift.
    ceiling = (11 if m["dur"] < 2 else 9) if mood in ("excited", "angry", "upset") else 6
    if not -6 <= lift <= ceiling or m["span"] > 17:
        return None
    # Saturate around a natural gesture. A celebration can land low after a high stressed vowel.
    def near(value, target, width):
        return max(0.0, 1 - abs(value - target) / width)

    if mood == "curious":
        shape = 5 * near(m["turn"], 4, 6) + 2 * near(m["accent"], 2, 5)
    elif mood == "soft":
        shape = 4 * near(m["fade"], -4, 8) + 3 * near(m["turn"], -2, 5)
    elif mood == "thoughtful":
        shape = 4 * near(m["accent"], 2, 4) + 3 * near(m["turn"], -2, 5)
    elif mood == "playful":
        shape = 7 * near(max(m["accent"], m["turn"]), 3, 5)
    elif mood in ("angry", "upset"):  # they are heard: the voice gets louder
        shape = 7 * near(m["rms"] - anchor["rms"], 4, 5)
    else:
        shape = 7 * near(m["accent"], 4, 5)
    if mood == "excited":
        # A plateau from four to seven semitones avoids rewarding a shout.
        lift -= min(3, max(0, lift - 4))
    target = {"excited": 4, "curious": 1, "playful": 1.5, "soft": -1, "thoughtful": 0,
              "sarcastic": -1, "angry": 5, "upset": 4}[mood]
    span = {"excited": 10, "curious": 8, "playful": 8, "soft": 5, "thoughtful": 6,
            "sarcastic": 8, "angry": 11, "upset": 10}[mood]
    pace = m["pace"] / anchor["pace"] if anchor["pace"] and m["pace"] else 1
    penalty = 5 * max(0, abs(pace - 1) - 0.32) + 8 * (1 - m["said"])
    return round(shape + 3 * near(lift, target, 5) + 2 * near(m["span"], span, 7) - penalty, 3)


def _measure(base, wav, words):
    metrics = b._measure(base, wav, words, require_words=True)
    return {**{k: round(v, 3) for k, v in metrics.items()}, **contour(wav)}


def _render(base, slug, key, cue, text, seed, **sampler):
    return b._synth_drama3_with_codes(base, {
        **SAMPLER, **sampler, "input": f"{cue} {text}", "voice": slug, "voice_register": key,
        "seed": seed, "reset_conversation": True, "continue_conversation": False, "record_history": False,
    }, expected_key=f"{slug}:{key}")


def _reference(text, codes):
    return dict(transcript=text, codes=codes, num_frames=len(codes[0]), sample_rate=44100)


def _load(base, slug, file, root):
    data = b._http_json(base + "/v1/live/register_entity", {
        "entity": slug, "voice_ref_path": b._engine_visible_path(file, root), "switch_to": False,
    }, timeout=60)
    if not data.get("ok"):
        raise RuntimeError("Engine refused voice bank")
    b._http_json(base + "/v1/live/warm_voice_registers", {"entity": slug}, timeout=60)


def calibrate(base, slug, bank_path, seed_wav, *, moods=None, takes=6, review=None,
              on_done=None, approved=(), guard=None):
    """Run against a registered voice. No changes to the original bank or its public registers."""
    base = base.rstrip("/")
    bank_path = Path(bank_path).resolve()
    original = json.loads(bank_path.read_bytes())
    if original.get("entity") != slug or not original.get("codes"):
        raise ValueError("Calibration needs the registered avatar's voice bank")
    selected = list(SCRIPTS if moods is None else moods)
    if (not selected or len(selected) != len(set(selected)) or not set(selected).issubset(SCRIPTS)
            or not set(approved).issubset(SCRIPTS) or set(approved).intersection(selected)):
        raise ValueError("Unknown or empty register selection")
    if not 1 <= takes <= len(TAKE_SEEDS):
        raise ValueError("Choose 1 to 6 reference takes")
    if review:
        review.mkdir(parents=True, exist_ok=True)
    if guard:
        guard()
    packed = seed_wav.parent.parent / "bank" / bank_path.name
    if packed.is_file() and json.loads(packed.read_bytes())["codes"] != original["codes"]:
        raise ValueError("The installed voice and avatar folder have different base voices")
    wav = seed_wav.read_bytes()
    anchor = _measure(base, wav, original["transcript"])
    if not anchor.get("hz"):
        raise ValueError("Cannot measure the voice anchor")
    regs = original.get("registers", {})
    if not set(approved).issubset(regs):
        raise ValueError("Cannot approve missing references")
    warm = regs.get("warm") or _reference(original["transcript"], original["codes"])
    if warm["codes"] != original["codes"]:
        raise ValueError("The warm register does not match the base voice")
    report = dict(recipe=RECIPE, anchor_sha256=hashlib.sha256(wav).hexdigest(), anchor=anchor,
                  sampler=SAMPLER, take_seeds=TAKE_SEEDS[:takes], test_seeds=TEST_SEEDS, moods={})
    winners = {}
    with _LOCK, tempfile.TemporaryDirectory(dir=bank_path.parent, prefix=".audition-") as tmp:
        scratch = Path(tmp) / "voice.json"

        def prepare(extra):
            if guard:
                guard()
            scratch.write_text(json.dumps({**original, "registers": {**regs, "warm": warm, **extra}}))
            _load(base, slug, scratch, bank_path.parent)

        if json.loads(bank_path.read_bytes()) != original:
            raise RuntimeError("Voice bank changed before calibration")
        try:
            prepare({})
            for i, mood in enumerate(selected):
                cue, text, probes = SCRIPTS[mood]
                row = report["moods"][mood] = dict(cue=cue, text=text, probes=probes, takes={}, tests={})
                candidates = {}
                for seed in TAKE_SEEDS[:takes]:
                    if guard:
                        guard()
                    audio, codes = _render(base, slug, "warm", cue, text, seed, **(PERFORMED if mood in OWN_TONES else {}))
                    metrics = _measure(base, audio, text)
                    fit = score(mood, metrics, anchor)
                    label = str(seed)
                    row["takes"][label] = dict(metrics=metrics, score=fit)
                    if review:
                        (review / f"{mood}-{label}.wav").write_bytes(audio)
                    if fit is not None and codes:
                        candidates[label] = (fit, audio, codes)
                extras = {}
                shortlist = sorted(candidates, key=lambda k: -candidates[k][0])[:2]
                for rank, label in enumerate(shortlist):
                    _, audio, codes = candidates[label]
                    # Test the exact re-encoding that will ship. Keep native tokens on decoder-only packs.
                    try:
                        codes = b.encode_voice(base, audio)
                        encoding = "pcm"
                    except (ValueError, RuntimeError):
                        encoding = "native"
                    row["takes"][label]["encoding"] = encoding
                    extras[f"audition{rank}"] = _reference(text, codes)
                    candidates[label] = (candidates[label][0], audio, codes)
                keys = {"warm": "warm"}
                if mood in regs and regs[mood]["codes"] != warm["codes"]:
                    # Older packs sometimes stored the acting tag as a spoken word.
                    # Audition the cleaned transcript with the old codes before accepting it.
                    clean = re.sub(r"^(?:\[[^]\n]+\]\s*)+", "", regs[mood]["transcript"]).strip()
                    if clean and clean != regs[mood]["transcript"]:
                        extras["audition2"] = {**regs[mood], "transcript": clean}
                        keys["existing"] = "audition2"
                        row["cleaned_transcript"] = True
                    elif clean:
                        keys["existing"] = mood
                prepare(extras)
                keys.update({label: f"audition{rank}" for rank, label in enumerate(shortlist)})
                totals = {}
                for label, key in keys.items():
                    tests = row["tests"][label] = []
                    for j, probe in enumerate(probes):
                        if guard:
                            guard()
                        direction = "[playful]" if mood == "playful" and j == 1 else cue
                        audio, _ = _render(base, slug, key, direction, probe, TEST_SEEDS[j])
                        metrics = _measure(base, audio, probe)
                        tests.append(dict(cue=direction, seed=TEST_SEEDS[j], metrics=metrics, score=score(mood, metrics, anchor)))
                        if review:
                            (review / f"{mood}-test{j}-{label}.wav").write_bytes(audio)
                    scores = [test["score"] for test in tests]
                    if None not in scores:
                        totals[label] = round(0.2 * min(scores) + 0.8 * sum(scores) / len(scores), 3)
                row["scores"] = totals
                winner = max(totals, key=totals.get) if totals else "fallback"
                # Do not churn a working voice for a marginal difference in the proxy.
                if "existing" in totals and totals["existing"] >= totals[winner] - 0.35:
                    winner = "existing"
                row["winner"] = winner
                if winner in candidates:
                    _, audio, codes = candidates[winner]
                    winners[mood] = (_reference(text, codes), audio)
                elif winner == "existing":
                    winners[mood] = (extras.get("audition2", regs[mood]), None)
                else:
                    winners[mood] = (warm, wav)
                if on_done:
                    on_done(mood, i + 1, len(selected))
        finally:
            _load(base, slug, bank_path, bank_path.parent)
    enabled = set(approved) | set(original.get("delivery", {}).get("registers", []))
    enabled -= set(selected)
    enabled.update(k for k, row in report["moods"].items() if row["winner"] not in ("warm", "fallback"))
    result = {**original, "registers": {**regs, "warm": warm, **{k: v[0] for k, v in winners.items()}}}
    cues = set(original.get("delivery", {}).get("warm_cues", [])) - set(selected)
    cues.update(k for k, row in report["moods"].items() if row["winner"] == "warm")
    result["delivery"] = dict(recipe=RECIPE, registers=sorted(enabled & result["registers"].keys()),
                              warm_cues=sorted(cues - enabled))
    report["delivery"] = result["delivery"]
    report["approved"] = sorted(approved)
    if review:
        (review / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
        (review / bank_path.name).write_text(json.dumps(result) + "\n")
    return result, {k: v[1] for k, v in winners.items()}, report


def _json(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()


def save_voice(bank, audio, report, seed_wav, out_dir, bank_out, *, activate=None):
    """Write portable WAVs, a receipt and the exact bank tested, rolling back on registration failure."""
    import os

    slug = bank["entity"]
    source = seed_wav.parent / "registers"
    meta = source / "registers.json"
    old = json.loads(meta.read_bytes()) if meta.is_file() else {}
    # Legacy mint-voices may point anywhere. Keep its warm copy inside the export.
    standalone = bank_out.parent.resolve() == out_dir.resolve()
    changes = {}
    records = {}
    warnings = []
    for name, ref in bank["registers"].items():
        if name not in SCRIPTS and name != "warm":
            continue
        winner = report["moods"].get(name, {}).get("winner")
        if winner == "fallback":
            warnings.append(f"No reliable {name} take. Keeping the main voice.")
        raw = audio.get(name)
        if raw is None:
            path = seed_wav if name == "warm" else source / f"{name}.wav"
            raw = path.read_bytes()
            info = dict(old.get("registers", {}).get(name, {}))
        else:
            dur, rms = b._wav_stats(raw)
            info = dict(source=RECIPE, take=winner, duration_s=round(dur, 3), rms_db=round(rms, 1))
        wav_name = "../reference.wav" if name == "warm" and not standalone else f"{name}.wav"
        records[name] = {**info, "wav": wav_name, "text": ref["transcript"]}
        if standalone or name != "warm" or out_dir.parent.resolve() != seed_wav.parent.resolve():
            changes[out_dir / wav_name] = raw
    manifest = out_dir / "registers.json"
    changes[manifest] = _json(dict(schema_version=1, entity=slug, registers=records, calibration=report))
    changes[bank_out] = _json(bank)

    def replace(file, raw):
        file.parent.mkdir(parents=True, exist_ok=True)
        mode = (file.stat().st_mode & 0o777) if file.is_file() else 0o644
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
            tmp.write(raw)
        try:
            os.chmod(tmp.name, mode)
            os.replace(tmp.name, file)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    before = {p: p.read_bytes() if p.exists() else None for p in changes}
    written = []
    try:
        for file, raw in changes.items():
            if before[file] != raw:
                replace(file, raw)
                written.append(file)
        if activate:
            activate()
    except BaseException:
        for file in reversed(written):
            if before[file] is None:
                file.unlink(missing_ok=True)
            else:
                replace(file, before[file])
        if activate and before[bank_out]:
            activate()
        raise
    entries = {k: {**v, "codes": bank["registers"][k]["codes"]} for k, v in records.items()}
    return dict(ok=True, manifest=str(manifest), registers=entries, warnings=warnings, delivery=bank["delivery"])


def mint_bank(base, slug, bank_path, seed_wav, out_dir, *, on_done=None, guard=None, moods=None):
    """Calibrate an idle Studio voice in place. Existing unselected registers are preserved."""
    before = bank_path.read_bytes()
    bank, audio, report = calibrate(base, slug, bank_path, seed_wav, on_done=on_done, guard=guard, moods=moods)
    if guard:
        guard()
    if before != bank_path.read_bytes():
        raise RuntimeError("Voice bank changed during calibration")
    return save_voice(bank, audio, report, seed_wav, out_dir, bank_path,
                      activate=lambda: _load(base.rstrip("/"), slug, bank_path, bank_path.parent))
