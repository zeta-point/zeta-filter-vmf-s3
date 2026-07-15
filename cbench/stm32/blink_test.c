/* blink_test.c — flash/clock smoke test for STM32F429I-DISCO.
 *
 * Uses the SAME 180 MHz clock bring-up as main_m4.c, then blinks the green
 * user LED (PG13) with a 1 s period (500 ms on / 500 ms off) timed by
 * SysTick at HCLK. If the LED period is exactly 1 s, the 8 MHz HSE crystal
 * and the PLL configuration are correct.
 */
#include <stdint.h>

#define REG(addr) (*(volatile uint32_t *)(addr))

#define RCC_CR        REG(0x40023800)
#define RCC_PLLCFGR   REG(0x40023804)
#define RCC_CFGR      REG(0x40023808)
#define RCC_AHB1ENR   REG(0x40023830)
#define RCC_APB1ENR   REG(0x40023840)
#define PWR_CR        REG(0x40007000)
#define PWR_CSR       REG(0x40007004)
#define FLASH_ACR     REG(0x40023C00)

#define GPIOG_MODER   REG(0x40021800)
#define GPIOG_ODR     REG(0x40021814)

#define SYST_CSR      REG(0xE000E010)
#define SYST_RVR      REG(0xE000E014)
#define SYST_CVR      REG(0xE000E018)

static void clock_180mhz(void)
{
    RCC_CR |= (1u << 16);                       /* HSEON */
    while (!(RCC_CR & (1u << 17))) ;            /* HSERDY */

    RCC_APB1ENR |= (1u << 28);                  /* PWREN */
    PWR_CR |= (3u << 14);                       /* VOS scale 1 */
    PWR_CR |= (1u << 16);                       /* ODEN */
    while (!(PWR_CSR & (1u << 16))) ;           /* ODRDY */
    PWR_CR |= (1u << 17);                       /* ODSWEN */
    while (!(PWR_CSR & (1u << 17))) ;           /* ODSWRDY */

    /* PLL: HSE 8 MHz, M=4 (2 MHz), N=180 (360 MHz VCO), P=2 -> 180 MHz, Q=7 */
    RCC_PLLCFGR = (4u << 0) | (180u << 6) | (0u << 16) | (1u << 22) | (7u << 24);
    RCC_CR |= (1u << 24);                       /* PLLON */

    FLASH_ACR = 5u | (1u << 8) | (1u << 9) | (1u << 10); /* 5WS, PRFT, IC, DC */

    /* AHB /1, APB1 /4 (45 MHz), APB2 /2 (90 MHz) */
    RCC_CFGR = (0u << 4) | (5u << 10) | (4u << 13);

    while (!(RCC_CR & (1u << 25))) ;            /* PLLRDY */
    RCC_CFGR |= 2u;                             /* SW = PLL */
    while ((RCC_CFGR & (3u << 2)) != (2u << 2)) ;
}

/* SysTick max reload is 2^24-1 (~93 ms at 180 MHz), so count 1 ms ticks. */
static void delay_ms(uint32_t ms)
{
    SYST_RVR = 180000u - 1u;                    /* 1 ms at 180 MHz */
    SYST_CVR = 0;
    SYST_CSR = 5u;                              /* enable, processor clock */
    while (ms--)
        while (!(SYST_CSR & (1u << 16))) ;      /* COUNTFLAG */
    SYST_CSR = 0;
}

int main(void)
{
    clock_180mhz();

    RCC_AHB1ENR |= (1u << 6);                   /* GPIOG */
    GPIOG_MODER = (GPIOG_MODER & ~(3u << 26)) | (1u << 26); /* PG13 output */

    for (;;) {
        GPIOG_ODR ^= (1u << 13);
        delay_ms(500);
    }
}
