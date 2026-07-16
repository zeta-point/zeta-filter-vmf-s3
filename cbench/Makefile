# cbench — C implementations of the four attitude filters
#
# Targets:
#   make reference   generate reference.csv from the Python simulation
#   make host        build verify/bench binaries (double + float)
#   make verify      run per-step verification against reference.csv
#   make bench       run host timing
#   make m4          build the STM32F429I-DISCO firmware (cycle counting)
#   make clean

CC       := gcc
ARMGCC   := arm-none-eabi-gcc
BUILD    := build

SRC      := src/quatmath.c src/quest.c src/zeta.c src/mahony.c src/madgwick.c src/madgwick_plain.c src/mekf.c
HOSTSRC  := $(SRC) host/csv_load.c
CFLAGS   := -O2 -Wall -Wextra -std=c99 -D_POSIX_C_SOURCE=200809L
LDLIBS   := -lm

M4FLAGS  := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
            -O2 -Wall -std=c99 -ffunction-sections -fdata-sections \
            -ffreestanding -nostartfiles
M4LD     := -T stm32/stm32f429.ld -Wl,--gc-sections -lm -lc -lnosys

all: host

$(BUILD):
	mkdir -p $(BUILD)

reference:
	python3 tools/export_reference.py reference.csv

host: $(BUILD)
	$(CC) $(CFLAGS) -DZF_DOUBLE $(HOSTSRC) host/main_verify.c -o $(BUILD)/verify_double $(LDLIBS)
	$(CC) $(CFLAGS)             $(HOSTSRC) host/main_verify.c -o $(BUILD)/verify_float  $(LDLIBS)
	$(CC) $(CFLAGS) -DZF_DOUBLE $(HOSTSRC) host/main_bench.c  -o $(BUILD)/bench_double  $(LDLIBS)
	$(CC) $(CFLAGS)             $(HOSTSRC) host/main_bench.c  -o $(BUILD)/bench_float   $(LDLIBS)

verify: host
	./$(BUILD)/verify_double reference.csv
	./$(BUILD)/verify_float reference.csv

# Exact dynamic operation counting: sources compiled as C++ with an
# operator-counting zf_real (see src/zf_types.h, ZF_COUNT_OPS).
ops: $(BUILD)
	g++ -O2 -Wall -std=c++11 -DZF_COUNT_OPS -x c++ \
	    -fno-exceptions -fno-rtti -fno-threadsafe-statics \
	    $(SRC) host/csv_load.c host/main_ops.cpp -o $(BUILD)/opscount -lm
	./$(BUILD)/opscount reference.csv

bench: host
	./$(BUILD)/bench_float reference.csv
	./$(BUILD)/bench_double reference.csv

stm32/data_embedded.h: reference.csv
	python3 tools/make_embedded.py reference.csv 512

# HC-05 bluetooth modules ship at 9600 baud in data mode; override with
# e.g. `make m4 BAUD=115200` if the module has been reconfigured.
BAUD ?= 9600

m4: $(BUILD) stm32/data_embedded.h
	$(ARMGCC) $(M4FLAGS) -DZF_UART_BAUD=$(BAUD) $(SRC) stm32/startup_stm32f429.c stm32/main_m4.c \
	    $(M4LD) -o $(BUILD)/cbench_m4.elf
	arm-none-eabi-objcopy -O binary $(BUILD)/cbench_m4.elf $(BUILD)/cbench_m4.bin
	arm-none-eabi-size $(BUILD)/cbench_m4.elf

blink: $(BUILD)
	$(ARMGCC) $(M4FLAGS) stm32/startup_stm32f429.c stm32/blink_test.c \
	    $(M4LD) -o $(BUILD)/blink_m4.elf
	arm-none-eabi-objcopy -O binary $(BUILD)/blink_m4.elf $(BUILD)/blink_m4.bin
	arm-none-eabi-size $(BUILD)/blink_m4.elf

flash-blink: blink
	st-flash --reset write $(BUILD)/blink_m4.bin 0x8000000

flash-m4: m4
	st-flash --reset write $(BUILD)/cbench_m4.bin 0x8000000

clean:
	rm -rf $(BUILD)

.PHONY: all reference host verify bench m4 blink flash-blink flash-m4 clean
