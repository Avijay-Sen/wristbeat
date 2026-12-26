#include "heart_rate.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

/* Frozen parameters. tests/test_c_port.py checks them against Python. */
#define SUPPRESSION 2.0f
#define HARMONIC 0.75f
#define DRIFT_BPM 2.5f
#define RESTART 1e-5f
#define SCORE_FLOOR 0.05f
#define MOTION_HALF_G 0.05f
/* The tilt exponent is 1.5, computed as x * sqrt(x). Sharpness is 1, so it needs no code. */

#define BPM_PER_BIN 0.9375f
#define NEAR_BINS 5 /* bins within 5 bpm: 5 / 0.9375 rounded down */
#define DRIFT_REACH 20 /* the spreading weight is below 1e-12 beyond this many bins */
#define PAD 8 /* zero-padding factor: 64 s spectra from 8 s windows */
#define TINY 1e-9f
#define TWO_PI 6.28318530717958647693f

static float rate_bpm(int rate) { return (float)(HR_FIRST_BIN + rate) * BPM_PER_BIN; }

static void start_over(hr_state *s)
{
    for (int i = 0; i < HR_RATES; i++) {
        s->belief[i] = 1.0f / HR_RATES;
    }
}

bool hr_init(hr_state *s, bool tracking)
{
    memset(s, 0, sizeof *s);
    s->tracking = tracking;
    start_over(s);
    size_t ppg_bytes = sizeof s->ppg_plan, acc_bytes = sizeof s->acc_plan;
    return kiss_fft_alloc(HR_PPG_SIZE, 0, s->ppg_plan, &ppg_bytes) != NULL &&
           kiss_fft_alloc(HR_ACC_SIZE, 0, s->acc_plan, &acc_bytes) != NULL;
}

/* Add the power spectrum of x[0..n-1], zero-padded to PAD * n points, to power.
 *
 * Padding does not need a PAD * n point FFT. Bins PAD*k + r come from an n-point FFT of
 * x[i] * exp(-2 pi j i r / (PAD * n)), so PAD small transforms give the same answer. The
 * input is real, so bin PAD*n - b mirrors bin b, and r above PAD/2 mirrors r below it. */
static void add_power(hr_state *s, const float *x, int n, float *power)
{
    const kiss_fft_cfg plan = (kiss_fft_cfg)(void *)(n == HR_PPG_SIZE ? s->ppg_plan : s->acc_plan);
    float mean = 0.0f;
    for (int i = 0; i < n; i++) {
        mean += x[i];
    }
    mean /= (float)n;

    for (int r = 0; r <= PAD / 2; r++) {
        for (int i = 0; i < n; i++) {
            const float hann = 0.5f - 0.5f * cosf(TWO_PI * (float)i / (float)(n - 1));
            const float value = (x[i] - mean) * hann;
            const float angle = TWO_PI * (float)(i * r) / (float)(PAD * n);
            s->fft_in[i].r = value * cosf(angle);
            s->fft_in[i].i = -value * sinf(angle);
        }
        kiss_fft(plan, s->fft_in, s->fft_out);
        for (int b = 0; b < HR_SPECTRUM_BINS; b++) {
            const int bin = HR_FIRST_BIN + b;
            int k;
            if (bin % PAD == r) {
                k = bin / PAD;
            } else if (bin % PAD == PAD - r) {
                k = n - 1 - bin / PAD;
            } else {
                continue;
            }
            const kiss_fft_cpx v = s->fft_out[k];
            power[b] += v.r * v.r + v.i * v.i;
        }
    }
}

/* Turn power into amplitude, boost higher rates, and scale the 30-240 bpm peak to 1. */
static void tilt_and_scale(float *spectrum)
{
    float peak = 0.0f;
    for (int b = 0; b < HR_SPECTRUM_BINS; b++) {
        const float hz = (float)(HR_FIRST_BIN + b) * BPM_PER_BIN / 60.0f;
        spectrum[b] = sqrtf(spectrum[b]) * hz * sqrtf(hz);
        if (b < HR_RATES && spectrum[b] > peak) {
            peak = spectrum[b];
        }
    }
    for (int b = 0; b < HR_SPECTRUM_BINS; b++) {
        spectrum[b] /= peak + TINY;
    }
}

/* Total standard deviation of the three acceleration axes, in g. */
static float motion_level(const hr_state *s)
{
    float variance = 0.0f;
    for (int axis = 0; axis < HR_AXES; axis++) {
        float mean = 0.0f, sum = 0.0f;
        for (int i = 0; i < HR_ACC_SIZE; i++) {
            mean += s->acc[axis][i];
        }
        mean /= HR_ACC_SIZE;
        for (int i = 0; i < HR_ACC_SIZE; i++) {
            const float d = s->acc[axis][i] - mean;
            sum += d * d;
        }
        variance += sum / HR_ACC_SIZE;
    }
    return sqrtf(variance);
}

/* Spread belief for plausible heart rate change over 2 s. The full weight table would take
 * about 200 KB, but each weight depends only on distance, so one short list is enough. */
static void spread_belief(hr_state *s)
{
    float weight[DRIFT_REACH + 1];
    for (int d = 0; d <= DRIFT_REACH; d++) {
        const float z = (float)d * BPM_PER_BIN / DRIFT_BPM;
        weight[d] = expf(-0.5f * z * z);
    }
    memset(s->spread, 0, sizeof s->spread);
    for (int from = 0; from < HR_RATES; from++) {
        const int low = from > DRIFT_REACH ? from - DRIFT_REACH : 0;
        const int high = from + DRIFT_REACH < HR_RATES ? from + DRIFT_REACH : HR_RATES - 1;
        float total = 0.0f;
        for (int to = low; to <= high; to++) {
            total += weight[to > from ? to - from : from - to];
        }
        const float share = s->belief[from] / total;
        for (int to = low; to <= high; to++) {
            s->spread[to] += share * weight[to > from ? to - from : from - to];
        }
    }
    for (int i = 0; i < HR_RATES; i++) {
        s->belief[i] = (1.0f - RESTART) * s->spread[i] + RESTART / HR_RATES;
    }
}

/* Multiply belief by how pulse-like each rate looks. Returns false if nothing can be judged. */
static bool weigh_evidence(hr_state *s)
{
    memset(s->ppg_spectrum, 0, sizeof s->ppg_spectrum);
    memset(s->acc_spectrum, 0, sizeof s->acc_spectrum);
    add_power(s, s->ppg, HR_PPG_SIZE, s->ppg_spectrum);
    for (int axis = 0; axis < HR_AXES; axis++) {
        add_power(s, s->acc[axis], HR_ACC_SIZE, s->acc_spectrum);
    }
    tilt_and_scale(s->ppg_spectrum);
    tilt_and_scale(s->acc_spectrum);

    const float motion = motion_level(s);
    const float strength = SUPPRESSION * motion / (motion + MOTION_HALF_G);
    for (int b = 0; b < HR_SPECTRUM_BINS; b++) {
        s->ppg_spectrum[b] /= 1.0f + strength * s->acc_spectrum[b];
    }

    /* The score overwrites the lower part of ppg_spectrum. That is safe going upward: the
     * harmonic of rate i is stored at 2 * i + HR_FIRST_BIN, always ahead of i. */
    float *score = s->ppg_spectrum;
    float best = 0.0f;
    for (int i = 0; i < HR_RATES; i++) {
        score[i] += HARMONIC * score[2 * i + HR_FIRST_BIN];
        if (score[i] > best) {
            best = score[i];
        }
    }
    float total = 0.0f;
    for (int i = 0; i < HR_RATES; i++) {
        s->belief[i] *= score[i] / (best + TINY) + SCORE_FLOOR;
        total += s->belief[i];
    }
    if (!isfinite(total) || total <= 0.0f || best <= 0.0f) {
        return false;
    }
    for (int i = 0; i < HR_RATES; i++) {
        s->belief[i] /= total;
    }
    return true;
}

static hr_result read_out(const hr_state *s)
{
    int peak = 0;
    for (int i = 1; i < HR_RATES; i++) {
        if (s->belief[i] > s->belief[peak]) {
            peak = i;
        }
    }
    float mass = 0.0f, sum = 0.0f;
    for (int i = peak - NEAR_BINS; i <= peak + NEAR_BINS; i++) {
        if (i >= 0 && i < HR_RATES) {
            mass += s->belief[i];
            sum += s->belief[i] * rate_bpm(i);
        }
    }
    const hr_result result = {sum / mass, mass < 1.0f ? mass : 1.0f};
    return result;
}

bool hr_step(hr_state *s, const float ppg[HR_PPG_STEP], const float acc[HR_ACC_STEP][HR_AXES],
             hr_result *result)
{
    memmove(s->ppg, s->ppg + HR_PPG_STEP, (HR_PPG_SIZE - HR_PPG_STEP) * sizeof(float));
    memcpy(s->ppg + HR_PPG_SIZE - HR_PPG_STEP, ppg, HR_PPG_STEP * sizeof(float));
    for (int axis = 0; axis < HR_AXES; axis++) {
        float *a = s->acc[axis];
        memmove(a, a + HR_ACC_STEP, (HR_ACC_SIZE - HR_ACC_STEP) * sizeof(float));
        for (int i = 0; i < HR_ACC_STEP; i++) {
            a[HR_ACC_SIZE - HR_ACC_STEP + i] = acc[i][axis];
        }
    }
    if (s->steps_received < HR_STEPS_PER_WINDOW) {
        s->steps_received++;
    }
    if (s->steps_received < HR_STEPS_PER_WINDOW) {
        return false;
    }

    if (s->tracking) {
        spread_belief(s);
    } else {
        start_over(s);
    }
    const bool usable = weigh_evidence(s);
    if (!usable) {
        start_over(s); /* never let a bad sample poison every later estimate */
    }
    *result = read_out(s);
    if (!usable) {
        result->confidence = 0.0f;
    }
    return true;
}
