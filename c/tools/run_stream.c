/* Runs the C core over a recording, so Python can compare results.
 * Usage: run_stream tracking(0|1) < input > output
 * Input: for each 2 s step, 128 PPG floats then 64 x 3 acceleration floats.
 * Output: bpm and confidence as two floats per window. Time per window goes to stderr. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "heart_rate.h"

static hr_state state;

int main(int argc, char **argv)
{
    float ppg[HR_PPG_STEP], acc[HR_ACC_STEP][HR_AXES];
    long windows = 0;
    clock_t busy = 0;
    if (argc != 2 || !hr_init(&state, atoi(argv[1]) != 0)) {
        fprintf(stderr, "usage: run_stream 0|1\n");
        return 2;
    }
    while (fread(ppg, sizeof ppg, 1, stdin) == 1 && fread(acc, sizeof acc, 1, stdin) == 1) {
        hr_result r;
        const clock_t start = clock();
        const bool ready = hr_step(&state, ppg, (const float(*)[HR_AXES])acc, &r);
        busy += clock() - start;
        if (ready) {
            const float out[2] = {r.bpm, r.confidence};
            if (fwrite(out, sizeof out, 1, stdout) != 1) {
                return 1;
            }
            windows++;
        }
    }
    fprintf(stderr, "%g\n", windows ? 1000.0 * busy / CLOCKS_PER_SEC / windows : 0.0);
    return 0;
}
