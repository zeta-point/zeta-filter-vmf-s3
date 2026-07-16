/* Minimal bare-metal startup for STM32F429 (no HAL/CMSIS dependency). */
#include <stdint.h>

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern int main(void);

void Reset_Handler(void)
{
    /* copy .data from flash, zero .bss */
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    for (dst = &_sbss; dst < &_ebss; ) *dst++ = 0;

    /* enable FPU: CPACR CP10/CP11 full access */
    *(volatile uint32_t *)0xE000ED88 |= (0xFu << 20);
    __asm volatile ("dsb");
    __asm volatile ("isb");

    main();
    for (;;) ;
}

static void Default_Handler(void) { for (;;) ; }

__attribute__((section(".isr_vector"), used))
static void (* const vector_table[])(void) = {
    (void (*)(void))(&_estack),   /* initial stack pointer */
    Reset_Handler,
    Default_Handler,  /* NMI */
    Default_Handler,  /* HardFault */
    Default_Handler,  /* MemManage */
    Default_Handler,  /* BusFault */
    Default_Handler,  /* UsageFault */
    0, 0, 0, 0,
    Default_Handler,  /* SVC */
    Default_Handler,  /* DebugMon */
    0,
    Default_Handler,  /* PendSV */
    Default_Handler,  /* SysTick */
    /* peripheral IRQs unused */
};
