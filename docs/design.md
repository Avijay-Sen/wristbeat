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
Suppression adds little overall, matters most while walking, and is slightly worse on stairs (tuning subjects). On held-out
subjects it helped on stairs (12.0 against 16.8 bpm) and hurt while sitting (4.8 against 1.9).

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

Subjects 6-15 were scored with the parameters frozen in commit `4881164`. The run was repeated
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

## Phase 4: neural network

Code: `src/wristbeat/model.py`. A 1D CNN with 96,609 parameters reads one 8 s window (PPG and
three acceleration axes at 32 Hz) and outputs a probability for each candidate rate. That is
the same form as the classical score, so the same tracking step, with the same frozen
parameters, can follow either method.

**Choices, all made on subjects 1-5** by leaving one person out, and committed (`68fa786`)
before testing on 6-15:

- **Waveform rather than spectrum input.** A spectrum network was slower and no better.
- **Speed changes during training.** Half the windows are played 0.7 to 1.6 times as fast, with
  the label scaled to match. Without this the network failed on subject 5, whose heart rate goes
  above anything in the other four people. It cut tracked error within subjects 1-5 from 7.9 to
  4.9 bpm.
- **A fixed 10 epochs, so no validation subjects.** The plan drew validation subjects from the
  training group to decide when to stop. Nothing is decided per run here, so none are needed.

**Fair comparison.** The classical method was tuned on five people. The network is trained both
on the same five and on 14 (leave one subject out). All are compared on subjects 6-15. Those
subjects had already been scored for the classical method, but played no part in the
network's design.

**Results** (`results/cnn_comparison.md`, overall MAE on subjects 6-15):

| Method | People used | MAE (bpm) | Compared with classical |
|---|---|---|---|
| Classical | 5 | 5.3 | |
| CNN alone | 5 | 5.4 | About equal |
| CNN + tracking | 5 | 4.1 | 1.2 better (95% interval 0.1 to 2.2) |
| CNN + tracking | 14 | 3.7 | 1.6 better (95% interval 0.6 to 2.5) |

- **The network with tracking wins overall**, even with the same five people, though narrowly.
- **Walking is not settled.** The network is better for only four of nine people.
- **It avoids the two worst classical failures.** Subject 12 sitting falls from 32.1 to 2.1 bpm
  and subject 14 walking from 44.6 to 10.5 (network trained on five).
- **Tracking matters more than the choice of method.** Without it, the two are about equal.
- **Alone, the network's confidence is poor.** Error stops falling below 70% coverage.

**The accelerometer does not help this network.** Trained on PPG only, it is slightly better:
3.7 against 4.0 bpm overall and 7.3 against 10.6 while walking, averaged over three seeds
(`results/cnn_controls.json`). It may be learning habits of motion from five people that do not
carry over. This was found after the main results, so PPG-only is not presented as our method.

**Checks for leakage** (same file). Shuffled training labels give 14.4 bpm and acceleration
alone 15.8, so the network is reading the pulse. Tests confirm that no run trains on a person it
is tested on, and that changing the test person's data leaves the trained weights identical.

**Cost** (`results/speed.json`, one desktop CPU thread, not a watch). Both take about 0.2 ms per
window in Python, which says little about a watch. The network needs 3.3 million
multiplications per window and 377 KB for its weights. The classical method has six tuned
numbers. Training on an Apple GPU may not repeat to the last digit, so the estimates are saved.

## Phase 5: C port

Code: `c/heart_rate.c`, a C99 port of the frozen classical method, including its known failures.
The caller owns one `hr_state` struct, feeds it 2 s of samples at a time, and gets a rate and
confidence back.

- **Eight small FFTs instead of one large one.** The method needs a window zero-padded to eight
  times its length. The same frequencies come from ordinary window-length FFTs of the signal
  multiplied by slightly different rotations, so the largest FFT is 512 points, not 4096. Five
  of the eight are enough because the input is real.
- **Short list of drift weights.** The full table would be 225 x 225 numbers, about 200 KB.
  Each weight depends only on distance, so 21 numbers do the same job.
- **Bad input.** If samples are not finite, or the signal is flat, the result has confidence 0
  and tracking restarts, so one bad sample cannot spoil later estimates. Python has no such rule.
  It never triggered a visible difference on the dataset.
- **KISS FFT 131.1.0**, unmodified, with its allocation switched off at compile time.

**Results** (`results/c_port.json`):

| Requirement | Target | Measured |
|---|---|---|
| R6: C and Python within 1 bpm | 99% of windows | 100% of 64,697, with and without tracking |
| R7: RAM | 64 KB or less | 26.5 KB (25.1 KB state, 1.4 KB stack) |
| R7: dynamic memory | None | None: the build fails if the core refers to an allocator |

The largest difference between C and Python is 0.00005 bpm. Because that looks almost too good,
constants in the C code were changed on purpose for subjects 5 and 12: every change was
detected. One of them still agreed on 99.9% of windows, so the automatic test also limits the
largest difference to 0.01 bpm and checks the constants directly.

**Limits.** The stack figure adds up the compiler's own per-function sizes on a Mac and leaves
out the math library. Time is about 0.08 ms per window on a desktop. Neither was measured on a
watch or microcontroller, and there is no fixed-point version. AddressSanitizer cannot run on
the development Mac (it aborts even an empty program), so memory checking happens in CI on Linux.

## Phase 6: demo and reproduction

- **Excerpts are chosen by rule, not by hand** (`src/wristbeat/demo.py`): for each activity, the
  held-out person with the middle error, in the middle of their longest stretch. The worst walking
  result is added so that failure is visible too.
- **Tracking starts fresh in each excerpt.** Errors are close to the full recordings, with one
  telling exception: subject 12 sitting, the other bad failure, comes out nearly right when
  started fresh (4.6 instead of 31.3 bpm over the same 4 minutes, one-off check). That error comes
  from what the tracker remembered, not from the signal itself. The demo leaves it out because it
  would look like a success.
- **The app runs the real method live** and shares its chart with the README animation.
- **`make reproduce` retrains the networks; `make reproduce-quick` uses their saved estimates.**
  A full run in a fresh clone took about 18 minutes on the development Mac, starting from an
  already downloaded archive. Every file came out identical, including the network estimates,
  except for timings. Another computer may differ in the last digits, mainly in training.
- **Published numbers** were checked against the papers. The 7.65 bpm result averages seven
  networks, and 4.03 includes post-processing (4.44 without).

## Review before publishing

A skeptical read of the finished repo, checking claims against evidence. No method, parameter or
earlier result changed. It found and fixed:

- **The demo stopped at an email prompt** on a computer that had never run Streamlit.
- **The network's confidence is too high**, which nothing here said. A likely reason (not
  tested) is that the tracking step was tuned for the classical method's flatter scores.
  Retuning it is possible on subjects 1-5, but was not done. The classical confidence is close to
  honest on average (`results/cnn_comparison.md`), but can still be high during long failures.
- **Limits of agreement were missing from the README**, so the average error looked better than
  single readings deserve.
- **The network's uncertain walking result against guessing** had been checked but not saved.
- **The README wrongly said the papers may average errors differently.** The per-person tables in
  both papers show the same averaging as ours.
- **The people in the dataset were not described.**

The review reread the training, tuning and scoring code for leakage and found none.
