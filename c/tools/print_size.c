/* Prints the size of everything the core keeps in RAM, in bytes. */
#include <stdio.h>

#include "heart_rate.h"

int main(void)
{
    printf("%zu\n", sizeof(hr_state));
    return 0;
}
