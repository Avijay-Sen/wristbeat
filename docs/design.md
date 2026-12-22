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

## Open questions

| Phase | Question | Suggestion |
|---|---|---|
| 3 | R5 has no pass threshold | Lower MAE at 80% coverage than at 100%, plus the full curve |
| 3 | Overlapping windows are not independent | Confidence intervals across subjects |
| 4 | CNN trains on 14 subjects per fold, classical tunes on 5 | Compare on 6-15 and disclose, or also train a CNN on 1-5 |
| 5 | A 4096-point real KISS FFT may exceed 64 KB with its buffers (estimate) | 2048 points, or compute only the heart rate band |
| 5 | One tracking mismatch can persist across windows | Test C/Python parity with and without tracking |
| 6 | Full reproduction is slow | Add a quick version that uses saved predictions |
| 6 | Published numbers need checking in the original papers | Note that 7.65 is a CNN ensemble and 4.03 includes post-processing (4.44 without) |
