/* Heart rate estimation from wrist PPG and acceleration. Research prototype.
 *
 * C99 port of the frozen classical method in src/wristbeat/classical.py. It allocates no
 * memory: the caller owns one hr_state, which holds everything kept between calls.
 */
#ifndef HEART_RATE_H
#define HEART_RATE_H

#include <stdbool.h>

#include "kiss_fft.h"

#define HR_PPG_SIZE 512 /* 8 s at 64 Hz */
#define HR_ACC_SIZE 256 /* 8 s at 32 Hz */
#define HR_PPG_STEP 128 /* 2 s of new samples per call */
#define HR_ACC_STEP 64
#define HR_AXES 3
#define HR_STEPS_PER_WINDOW 4

/* Candidate rates are bins of a 64 s spectrum: bin * 60 / 64 bpm, from 30 to 240 bpm. */
#define HR_FIRST_BIN 32
#define HR_RATES 225
/* The second harmonic of the highest rate is needed too, so spectra run to 480 bpm. */
#define HR_SPECTRUM_BINS (2 * (HR_FIRST_BIN + HR_RATES - 1) - HR_FIRST_BIN + 1)

/* Room for a KISS FFT plan of n points. hr_init checks that this is enough. */
#define HR_FFT_PLAN_WORDS(n) (72 + 2 * (n))

typedef struct {
    float bpm;
    float confidence; /* 0 to 1: probability of being within 5 bpm of the estimate */
} hr_result;

typedef struct {
    /* Kept between calls. */
    float ppg[HR_PPG_SIZE];
    float acc[HR_AXES][HR_ACC_SIZE];
    float belief[HR_RATES];
    int steps_received;
    bool tracking;
    /* FFT plans, constant after hr_init. */
    float ppg_plan[HR_FFT_PLAN_WORDS(HR_PPG_SIZE)];
    float acc_plan[HR_FFT_PLAN_WORDS(HR_ACC_SIZE)];
    /* Scratch space, here rather than on the stack so that it is counted. */
    kiss_fft_cpx fft_in[HR_PPG_SIZE];
    kiss_fft_cpx fft_out[HR_PPG_SIZE];
    float ppg_spectrum[HR_SPECTRUM_BINS];
    float acc_spectrum[HR_SPECTRUM_BINS];
    float spread[HR_RATES];
} hr_state;

/* Call once before anything else, or to start again. With tracking off, each window is judged
 * alone; that exists to compare with Python. Returns false if a plan does not fit. */
bool hr_init(hr_state *state, bool tracking);

/* Add 2 s of samples: PPG in any unit, acceleration in g. Returns true and fills result once
 * 8 s have arrived, then on every call. If samples are not finite, or there is no signal to
 * judge, it still returns true, with confidence 0. */
bool hr_step(hr_state *state, const float ppg[HR_PPG_STEP], const float acc[HR_ACC_STEP][HR_AXES],
             hr_result *result);

#endif
