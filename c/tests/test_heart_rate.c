/* Signals with known answers. Exits with status 1 if any check fails. */
#include <math.h>
#include <stdio.h>

#include "heart_rate.h"

#define TWO_PI 6.28318530717958647693
static int failures = 0;

#define CHECK(condition)                                                      \
    do {                                                                      \
        if (!(condition)) {                                                   \
            printf("FAILED %s:%d: %s\n", __func__, __LINE__, #condition);     \
            failures++;                                                       \
        }                                                                     \
    } while (0)

static hr_state state;

/* Feed 2 s of a pulse, plus steps that appear in both signals. */
static bool feed(int step, double pulse_bpm, double step_bpm, double motion, hr_result *out)
{
    float ppg[HR_PPG_STEP], acc[HR_ACC_STEP][HR_AXES];
    for (int i = 0; i < HR_PPG_STEP; i++) {
        const double t = 2.0 * step + i / 64.0;
        const double pulse = TWO_PI * t * pulse_bpm / 60.0;
        ppg[i] = (float)(cos(pulse) + 0.5 * cos(2 * pulse) +
                         motion * cos(TWO_PI * t * step_bpm / 60.0 + 0.8));
    }
    for (int i = 0; i < HR_ACC_STEP; i++) {
        const double t = 2.0 * step + i / 32.0;
        acc[i][0] = acc[i][1] = 0.0f;
        acc[i][2] = (float)(1.0 + 0.2 * motion * cos(TWO_PI * t * step_bpm / 60.0));
    }
    return hr_step(&state, ppg, (const float(*)[HR_AXES])acc, out);
}

static void test_first_result_after_8_seconds(void)
{
    hr_result r;
    CHECK(hr_init(&state, true));
    for (int step = 0; step < 6; step++) {
        CHECK(feed(step, 70, 100, 0, &r) == (step >= 3));
    }
}

static void test_known_heart_rates(void)
{
    const double rates[] = {45, 72, 120, 180};
    for (int k = 0; k < 4; k++) {
        hr_result r = {0, 0};
        CHECK(hr_init(&state, true));
        for (int step = 0; step < 20; step++) {
            feed(step, rates[k], 100, 0, &r);
        }
        CHECK(fabs(r.bpm - rates[k]) < 2);
        CHECK(r.confidence > 0.5f && r.confidence <= 1.0f);
    }
}

static void test_motion_away_from_the_pulse_is_ignored(void)
{
    hr_result r = {0, 0};
    CHECK(hr_init(&state, true));
    for (int step = 0; step < 30; step++) {
        feed(step, 75, 115, 1, &r);
    }
    CHECK(fabs(r.bpm - 75) < 5);
}

static void test_flat_signal_has_no_confidence(void)
{
    const float ppg[HR_PPG_STEP] = {0}, acc[HR_ACC_STEP][HR_AXES] = {{0}};
    hr_result r = {0, 1};
    CHECK(hr_init(&state, true));
    for (int step = 0; step < 6; step++) {
        hr_step(&state, ppg, acc, &r);
    }
    CHECK(r.confidence == 0.0f);
    CHECK(r.bpm >= 30 && r.bpm <= 240);
}

static void test_recovers_after_bad_samples(void)
{
    const float bad_values[] = {NAN, INFINITY, -INFINITY, 3e38f};
    for (int k = 0; k < 4; k++) {
        float ppg[HR_PPG_STEP], acc[HR_ACC_STEP][HR_AXES] = {{0}};
        hr_result r = {0, 1};
        for (int i = 0; i < HR_PPG_STEP; i++) {
            ppg[i] = i % 2 ? bad_values[k] : 0.0f;
        }
        acc[3][1] = bad_values[k];
        CHECK(hr_init(&state, true));
        for (int step = 0; step < 6; step++) {
            feed(step, 70, 100, 0, &r);
        }
        CHECK(hr_step(&state, ppg, (const float(*)[HR_AXES])acc, &r));
        CHECK(r.confidence == 0.0f);
        CHECK(r.bpm >= 30 && r.bpm <= 240);
        for (int step = 0; step < 10; step++) {
            feed(step, 70, 100, 0, &r);
        }
        CHECK(fabs(r.bpm - 70) < 2);
        CHECK(r.confidence > 0.5f);
    }
}

int main(void)
{
    test_first_result_after_8_seconds();
    test_known_heart_rates();
    test_motion_away_from_the_pulse_is_ignored();
    test_flat_signal_has_no_confidence();
    test_recovers_after_bad_samples();
    if (failures) {
        printf("%d C checks failed\n", failures);
        return 1;
    }
    printf("All C tests passed\n");
    return 0;
}
