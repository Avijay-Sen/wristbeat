# Design decisions

## Changes to the original plan (accepted at the start of Phase 0)

1. **Hard case is a range, not a point.** A Hann window's main lobe is 4 bins wide:
   4 x 0.125 Hz = 0.5 Hz = 30 bpm for an 8 s window. Zero-padding interpolates the
   spectrum but does not separate close peaks. We test a sweep of separations between
   heart rate and step rate, including harmonics and half the step rate (arm swing).
2. **Headline results use subjects 6-15.** Subjects 1-5 are used for tuning, so including
   them would flatter R2 and R3. Subjects 6-15 stay unseen until parameters are frozen.
3. **R2 stays at 11 bpm but may be missed.** The published 11.06 bpm (SpaMaPlus) used
   leave-one-subject-out tuning on 14 subjects per fold. We tune on five.
4. **Matching counts do not prove alignment.** Trimming can force equal counts, so it must
   be reported. A lag test checks that error is lowest near zero shift.
5. **Processing is per window.** Zero-phase filtering or normalizing a whole recording
   would use future samples.
6. **Acceleration stays at 32 Hz.** 256 samples padded to 2048 at 32 Hz and 512 samples
   padded to 4096 at 64 Hz both give 0.015625 Hz bins, so the spectra line up without
   resampling.
7. **"Overall" includes transitions.** They are also reported as their own row.

## Phase 1 decisions

- **Labels are not shifted** to correct the PPG delay of about 1.3 s (see `docs/data.md`).
  The Phase 1 lag test asked for lowest error near zero shift and found it at +1.5 to
  +2.5 s. That was reviewed and accepted as a documented limitation; the criterion in
  `PLAN.md` is unchanged. Methods must not rely on sample-level PPG and motion alignment.
- **The demo should not call BVP "raw".** It appears to be processed inside the wristband.
- **Held-out walking results cover nine people.** Subject 6 has no walking data.

## Phase 2 decisions

- **MAE is averaged per subject first**, so longer recordings do not count more. Activity
  rows average only the subjects who did that activity.
- **Bland-Altman limits allow for repeated measurements.** Windows from one person are
  alike, so within-subject and between-subject variance are estimated separately and added.
  Errors here are far from normal, so observed percentiles are reported beside the limits.
- **Bland-Altman plots use the ECG value on the x-axis**, not the average of both methods,
  because ECG is the reference rather than an equal alternative.
- **The training mean excludes the predicted subject**, even within subjects 1-5.
- **Scoring refuses subjects 6-15** until the Phase 3 freeze (`check_subjects_allowed`).
- **The naive peak has no motion handling, tracking or peak interpolation**, on purpose.

On subjects 1-5 the naive peak loses to the training mean overall and in most activities with
strong motion (`results/baselines_tuning.md`). It works at rest, but motion pulls it far below
the true rate.

**R3 was made stricter** after seeing this and before any classical method existed: it now
requires beating both baselines, overall and while walking. For subjects 6-15 the training mean
is the average of subjects 1-5.

## Phase 3: classical method

Code: `src/wristbeat/classical.py`. For each 8 s window:

1. **Spectra** of PPG and acceleration (Hann window, zero-padded to 64 s). Keeping only the
   30-240 bpm bins is the band-pass; a separate filter would add edge effects to a short window.
2. **Tilt.** Multiply by frequency to the power 1.5, because slow drift dominates wrist PPG and
   pulled the naive method far too low.
3. **Suppress motion.** Divide the PPG spectrum by 1 + strength x acceleration spectrum.
   Subtraction was tried first and did not help: it can erase the pulse completely.
4. **Second harmonic.** Add part of the amplitude at twice each rate, which favors a true
   pulse over a peak at twice its rate.
5. **Track** a probability for every rate (a Bayes filter): spread it for plausible change,
   then multiply by the new window's score. It uses past windows only.
6. **Read out** the average rate within 5 bpm of the most likely one. **Confidence** is the
   probability inside that range. Motion lowers it indirectly, by flattening the score.

**Tuning.** Grid search over 1,080 settings on subjects 1-5 (`results/parameter_search.json`).
Many settings score within 0.5 bpm of the best, so the result does not hang on exact values.
Choosing parameters on four subjects and scoring the fifth gives nearly the same error.
The motion level for half-strength suppression, the score floor and the 5 bpm read-out range
were set by hand and not searched.

**Checks for leakage.** The method never receives reference heart rates. Cutting off future
windows leaves earlier outputs unchanged (tested). In one-off checks on an early version,
scoring against another subject's labels gave about 26 bpm error and random spectra about 64.

**What each part adds.** Ablations are retuned, because borrowing the full method's parameters
exaggerated the value of suppression several times over. Tracking does most of the work.
Suppression adds little overall, matters most while walking, and is slightly worse on stairs.

**Known weaknesses**

- **Motion within about 10 bpm of the pulse.** Suppression weakens the pulse itself. On real
  walking data, windows with motion within 5 bpm are worse with suppression than without. In
  the harsher synthetic test, where motion never stops and there is no earlier history, the
  estimate can lock onto twice the heart rate (`results/figures/hard_case.png`).
- **Lost tracks recover slowly**, because restarts are rare.
- **High heart rates read low** when the track lags a fast rise, as on stairs.
- **One confidence threshold rejects some people's windows far more than others'.**

Confidence intervals resample subjects, not windows, because neighboring windows overlap.

## Phase 3: held-out results

Subjects 6-15 were scored with the parameters frozen in commit `4a2170c`. The run was repeated
once to add person-by-person comparisons to the report; every earlier number was identical. A
separate implementation gave the same errors. Full tables: `results/classical_heldout.md`.

| Requirement | Result on subjects 6-15 | Status |
|---|---|---|
| R1 output every 2 s, 30-240 bpm | Unit test | Met |
| R2 MAE of 11 bpm or less | 5.3 bpm (95% interval 4.0 to 6.6) | Met |
| R3 beats both baselines overall | 5.3 against 18.1 and 18.7 | Met |
| R3 beats both baselines while walking | 10.9 against 29.4 and 14.3 | Met on average, not secure |
| R5 lower error at 80% coverage | 3.9 against 5.3 bpm | Met |

**The walking result is weaker than the tuning subjects suggested** (10.9 against 2.9 bpm). The
advantage over guessing the mean is 3.4 bpm with an interval of -7.7 to 13.0, and three of nine
people did better with the guess. Motion within 5 bpm of the pulse was also more common: about
10% of walking windows, against 4% in the tuning subjects.

**Two people were tracked at the wrong rate for minutes** (one-off analysis):

- **Subject 12, sitting:** estimated at about 87 bpm when the true rate was about 44, roughly
  double. This alone makes the method worse than the naive peak while sitting.
- **Subject 14, walking:** strongest motion about 104 per minute, true rate about 101, estimate
  about 157. This is the known hard case.

The tracker can be confident while wrong. At 80% coverage, the confidence score rejected only a
third of the bad windows for subject 12 and about a tenth for subject 14.

**These subjects can no longer guide changes.** Fixing doubled rates, slow recovery or
overconfidence would need new unseen data to prove it. Any such change must be reported as
made after seeing these results.

## Open questions

| Phase | Question | Suggestion |
|---|---|---|
| 4 | CNN trains on 14 subjects per fold, classical tunes on 5 | Compare on 6-15 and disclose, or also train a CNN on 1-5 |
| 5 | A 4096-point real KISS FFT may exceed 64 KB with its buffers (estimate) | 2048 points, or compute only the heart rate band |
| 5 | One tracking mismatch can persist across windows | Test C/Python parity with and without tracking |
| 6 | Full reproduction is slow | Add a quick version that uses saved predictions |
| 6 | Published numbers need checking in the original papers | Note that 7.65 is a CNN ensemble and 4.03 includes post-processing (4.44 without) |
