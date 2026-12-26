# Kept compatible with GNU Make 3.81.
CC ?= cc
BUILD ?= build
WARNINGS = -std=c99 -Wall -Wextra -Werror
# KISS FFT may never allocate. NDEBUG removes its printing.
FFT_FLAGS = -DNDEBUG '-DKISS_FFT_MALLOC(n)=NULL' '-DKISS_FFT_FREE(p)=((void)(p))'
FLAGS = $(WARNINGS) $(FFT_FLAGS) -I. -isystem third_party/kissfft
# On macOS versions newer than the installed compiler, AddressSanitizer aborts even an empty
# program. There, use SANITIZERS=undefined. CI on Linux always runs both.
SANITIZERS ?= address,undefined
SANITIZE = -g -O1 -fsanitize=$(SANITIZERS) -fno-sanitize-recover=all
SOURCES = heart_rate.c third_party/kissfft/kiss_fft.c
HEADERS = heart_rate.h $(wildcard third_party/kissfft/*.h)

.PHONY: all test sanitize no-malloc clean

all: $(BUILD)/run_stream $(BUILD)/print_size $(BUILD)/test_heart_rate

$(BUILD):
	mkdir -p $@

$(BUILD)/%: tools/%.c $(SOURCES) $(HEADERS) | $(BUILD)
	$(CC) $(FLAGS) -O2 -o $@ $< $(SOURCES) -lm

$(BUILD)/test_heart_rate: tests/test_heart_rate.c $(SOURCES) $(HEADERS) | $(BUILD)
	$(CC) $(FLAGS) -O2 -o $@ $< $(SOURCES) -lm

$(BUILD)/test_sanitized-$(SANITIZERS): tests/test_heart_rate.c $(SOURCES) $(HEADERS) | $(BUILD)
	$(CC) $(FLAGS) $(SANITIZE) -o $@ $< $(SOURCES) -lm

test: $(BUILD)/test_heart_rate
	$(BUILD)/test_heart_rate

sanitize: $(BUILD)/test_sanitized-$(SANITIZERS)
	$(BUILD)/test_sanitized-$(SANITIZERS)

# The object files that would go on a device, with the stack each function uses (*.su).
$(BUILD)/core/%.o: %.c $(HEADERS)
	mkdir -p $(BUILD)/core
	$(CC) $(FLAGS) -O2 -fstack-usage -c -o $@ $<

$(BUILD)/core/%.o: third_party/kissfft/%.c $(HEADERS)
	mkdir -p $(BUILD)/core
	$(CC) $(FLAGS) -O2 -fstack-usage -c -o $@ $<

# R7: the compiled core must not refer to any allocator.
no-malloc: $(BUILD)/core/heart_rate.o $(BUILD)/core/kiss_fft.o
	@if nm -u $^ | grep -E '[^a-z](malloc|calloc|realloc|free|aligned_alloc|posix_memalign|alloca)$$'; \
	then echo "The core uses dynamic memory" >&2; exit 1; else echo "No dynamic memory"; fi

clean:
	rm -rf $(BUILD)
