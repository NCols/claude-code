# Evaluation results

## Synthetic tracks (ground truth known)

See the tables in the [README](../README.md#measured-accuracy-synthetic-tracks-with-known-ground-truth).
To reproduce them:

```
.venv/bin/python eval/run_eval.py --modules tempo,drums,harmony,bass,lead,acid,kick,groove,structure,mix
.venv/bin/python eval/make_table.py
```

Main weaknesses the synthetic runs show:
- **Lead note F ≈ 0.4–0.57.** The arp is mixed under a louder detuned pad, so the top line is often the pad.
- **Sidechain depth reads about half the true value** (4.8 dB measured vs 9 dB true). Demucs bleed fills the duck.
  On the fast and acid cases the duck was not found reliably (release 10–15 ms).
- **Perc F = 0 on the acid case.** The perc hits share the mid band with the 303 line.
- **Kick pitch is off by ~1 semitone at 174 BPM** (+96 cents). The 60 ms window holds little settled body when kicks are short.

## Reference track: Vitalic – "Follow Me (Intro)" (MP3, 3:06)

This run is on CPU in the build container (no GPU). Total time is about 11 min, and separation alone
(Demucs htdemucs_ft + LarsNet) takes 486 s. On an RTX 4070 the separation should take well under a minute.
That is an estimate; it has not been measured.

There is no ground truth for this track. The table below gives what the tool found and whether it is plausible.

| aspect | result | plausibility |
|---|---|---|
| Source | MP3, lowpass at 16.7 kHz detected; peaks reach +2.2 dBFS when decoded (inter-sample overs) | Correct. Both are flagged as caveats, and high-band features are limited to < 16.7 kHz |
| Tempo | 124.54 BPM, 4/4, constant | Plausible for the track. Beats are visually aligned in the UI |
| Genre preset | electro (0.40), house (0.24), breaks (0.14) | Right family |
| Loudness | −8.1 LUFS, LRA 7.8 LU, crest 10.8 dB, PLR 10.3 dB | Typical of a 2000s electro master |
| Key | Ab major, **confidence 10 %**; harmony read as a 1-bar Ab7 loop | Low confidence, shown as such. The track is riff/sound-driven with little harmonic movement, so the key should be checked by ear |
| Kick | E1 +44 c (42.3 Hz), pitch drop from 98 Hz over 90 ms, confidence 0.67 | Plausible for an electro kick. It is reported as not in key |
| Bass | C1–C4, 1/16 notes, 71 % off-beat, light saturation, 24 % sub | Plausible. Three short LFO-like moments (2.4 s in total) are now reported as "brief", not as a wobble bass |
| Groove | Straight 16ths (swing 0.497); hats/claps 4–7 ms behind the kick | Plausible for programmed electro |
| Drums | 1248 hits, 16 rows (kit variants), main pattern covers 10 bars | Rows are split finely. Some variants (3 clap / 3 hat types) are probably the same sound with different bleed |
| Sidechain | 3.5 dB duck on the "other" stem 100–200 Hz, release 144 ms, exponential, confidence 0.52 | Probably real but under-read (see the synthetic bias above) |
| Structure | intro 4 → drop 28 → breakdown 7 → breakdown 5 → build 4 → drop 11 → drop 28 → outro 10 bars | Coarse shape is plausible. Only 50 % of sections are 4-bar multiples and none are 8-bar multiples. Some boundaries are likely off by a bar or two; check them with the bar loop |
| Transitions | drop impact at 0:08, snare rolls at 1:02 / 1:54 / 2:48, filter sweeps at 1:15 / 1:25, riser at 1:33 | Matches the energy curve |
| Lead | E2–G6, 2.2 notes/beat, gate 53 %, 76 % in key, arps detected | The "music" stem mixes lead and pads, so treat the MIDI as a sketch |
| Acid | not acid | Correct |

Report summary as generated:

> 125 BPM, Ab major, Electro / electroclash. Main ingredients: a gentle sidechain pump, 16th-note arpeggios,
> 3 drop(s) set up by risers/rolls.

This run led to two report fixes:
- A 3.5 dB duck had been called "deep". "Deep" now needs ≥ 6 dB.
- Three short LFO moments had been promoted to "a tempo-synced wobble bass". The claim now needs ≥ 8 s or 5 % of the track.

The bass distortion wording now comes from the per-note harmonic measurement in sound design, so the two
sections no longer contradict each other.
