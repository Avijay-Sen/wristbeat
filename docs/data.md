# Dataset: PPG-DaLiA

Source: [UCI Machine Learning Repository, 10.24432/C53890](https://doi.org/10.24432/C53890),
CC BY 4.0. Please cite Reiss et al. 2019, *Deep PPG*,
[10.3390/s19143079](https://doi.org/10.3390/s19143079).

`make data` downloads and converts it. `make check-data` regenerates every measured number
on this page into `results/data_checks.json`, plus the figures.

## Layout

The download is a zip holding `readme.pdf` and `data.zip`. Inside that, each subject has
`PPG_FieldStudy/SX/SX.pkl` with synchronized signals and labels. We use:

| Field | Meaning | Rate |
|---|---|---|
| `signal/wrist/BVP` | Wrist PPG, device units | 64 Hz |
| `signal/wrist/ACC` | Wrist acceleration, in g | 32 Hz |
| `label` | Mean ECG heart rate per 8 s window, every 2 s | 0.5 Hz |
| `activity` | Activity code, 0 to 8 | 4 Hz |
| `rpeaks` | R-peak positions in the ECG, manually corrected by the authors | 700 Hz index |
| `signal/chest/ACC` | Chest acceleration, used only to check timing | 700 Hz |

- The pickles come from Python 2. We load them with a reader that permits only NumPy types.
- The server gives no file size or checksum. The SHA-256 in `data.py` is from our own first
  download, so it detects later changes but does not prove that download was the original.
- Chest `EDA`, `EMG` and `Temp` hold dummy values, according to the readme.
- **Subject 6** has valid data for about the first 1.5 hours only, so it has no lunch,
  walking or working windows. Walking results for held-out subjects therefore cover nine
  people, not ten.
- **Who took part**, according to the paper: eight women and seven men aged 21 to 55, without
  cardiovascular disease, with Fitzpatrick skin types II to IV. Results may not carry over to
  other people.
- Subjects 1 and 2 went down the stairs once instead of twice.

## Counts

Windows and labels match for all 15 subjects with nothing trimmed, 64,697 in total.
There are 0 missing or infinite values. Labels run from 42 to 187 bpm.

| Subject | Minutes | Windows | Labels | Label range (bpm) | Mean label vs R-peak difference (bpm) | Bad R-peak intervals |
|---|---|---|---|---|---|---|
| 1 | 154 | 4603 | 4603 | 42-150 | 0.43 | 0 |
| 2 | 137 | 4099 | 4099 | 57-149 | 0.35 | 0 |
| 3 | 146 | 4367 | 4367 | 44-149 | 0.33 | 0 |
| 4 | 152 | 4572 | 4572 | 56-132 | 0.33 | 0 |
| 5 | 155 | 4649 | 4649 | 82-187 | 0.13 | 1 |
| 6 | 88 | 2622 | 2622 | 77-174 | 0.26 | 9 |
| 7 | 156 | 4668 | 4668 | 49-153 | 0.45 | 0 |
| 8 | 135 | 4037 | 4037 | 45-116 | 0.64 | 0 |
| 9 | 143 | 4277 | 4277 | 55-154 | 0.24 | 1 |
| 10 | 177 | 5321 | 5321 | 56-146 | 0.26 | 19 |
| 11 | 151 | 4521 | 4521 | 55-171 | 0.28 | 0 |
| 12 | 132 | 3954 | 3954 | 42-121 | 0.26 | 0 |
| 13 | 152 | 4565 | 4565 | 46-159 | 0.35 | 0 |
| 14 | 149 | 4476 | 4476 | 57-162 | 0.49 | 11 |
| 15 | 132 | 3966 | 3966 | 42-139 | 0.29 | 0 |

"Bad" R-peak intervals imply more than 240 or less than 24 bpm. They come from duplicated or
nearly duplicated peaks, and we skip them when recomputing heart rate. The labels look
unaffected.

| Code | Activity | Windows | Share |
|---|---|---|---|
| 0 | transition | 17515 | 27% |
| 1 | sitting | 4569 | 7% |
| 2 | stairs | 3239 | 5% |
| 3 | table soccer | 2310 | 4% |
| 4 | cycling | 3473 | 5% |
| 5 | driving | 6843 | 11% |
| 6 | lunch | 13554 | 21% |
| 7 | walking | 4697 | 7% |
| 8 | working | 8497 | 13% |

A window gets its majority activity. 831 windows (1.3%) span a change of activity
and are flagged.

## Timing: the PPG is about 1.3 s late

The plan expected error to be lowest near zero shift. **It is not quite:** while sitting, error
is lowest when the PPG window starts 1.5 to 2.5 s after its label's window.

| Subject | Lowest-error shift (s) | Error at zero shift (bpm) | Error at best shift (bpm) | PPG delay from beats (s) | Wrist motion delay (s) |
|---|---|---|---|---|---|
| 1 | +2.5 | 1.16 | 0.99 | 1.35 | 0.28 |
| 2 | +2.0 | 1.19 | 0.79 | 1.40 | 0.16 |
| 3 | +2.0 | 1.00 | 0.81 | 1.15 | 0.00 |
| 4 | +1.5 | 1.49 | 1.11 | 1.40 | 0.03 |
| 5 | +1.5 | 0.91 | 0.77 | 1.30 | 0.09 |

![Error against time shift](../results/figures/label_lag.png)

What the checks show, on subjects 1-5:

- **The labels are aligned with the ECG.** Heart rate recomputed from the R-peaks agrees best
  when each beat interval is placed at its midpoint, with no shift (a one-off check, within
  0.1 s for all 15 subjects).
- **The PPG is late.** Matching beat-to-beat interval changes, which uses neither labels nor
  spectra, also finds a delay. A pulse takes only a few tenths of a second to reach the wrist.
- **The wrist accelerometer is not late.** It lines up with the chest sensor. So the delay
  belongs to the PPG channel, not to how the two devices were synchronized.

A likely cause is filtering inside the wristband, but we have not confirmed that. The BVP signal
is also centered on zero, unlike raw light intensity, so we do not call it "raw".

**We do not correct for it.** Published results use the data as supplied, the shift is shorter
than one 2 s step, and the cost at rest is under half a bpm. It still matters later:

- PPG and acceleration in the same window are offset by about 1.3 s. Comparing their spectra
  tolerates this; sample-by-sample cancellation would not.
- Error will be slightly worse while heart rate changes quickly.

## One subject, sitting and walking

![Signals for subject 3](../results/figures/signals_S3.png)

Each 8 s window is the middle one of its activity, not hand-picked. In the walking window the
step rate and heart rate nearly coincide, which is the project's hard case.
