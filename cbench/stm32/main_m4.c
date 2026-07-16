/* main_m4.c — on-target cycle counting for STM32F429I-DISCO (Cortex-M4F).
 *
 * Configures 180 MHz from the 8 MHz HSE crystal (overdrive, 5 WS, ART
 * accelerator + I/D cache), enables the DWT cycle counter, runs each filter
 * over the embedded reference stream and reports min/avg/max cycles per
 * predict+update cycle on USART3 TX (PB10, 8N1). Baud comes from
 * -DZF_UART_BAUD (default 9600 — the HC-05 bluetooth module factory
 * default; build with `make m4 BAUD=115200` for a reconfigured module).
 * Output-only: nothing is received, PB11/RX is left untouched.
 */
#include <stdint.h>
#include "../src/quatmath.h"
#include "../src/quest.h"
#include "../src/zeta.h"
#include "../src/mahony.h"
#include "../src/madgwick.h"
#include "../src/madgwick_plain.h"
#include "../src/mekf.h"
#include "data_embedded.h"

#define REG(addr) (*(volatile uint32_t *)(addr))

/* --- RCC / PWR / FLASH ------------------------------------------------- */
#define RCC_CR        REG(0x40023800)
#define RCC_PLLCFGR   REG(0x40023804)
#define RCC_CFGR      REG(0x40023808)
#define RCC_AHB1ENR   REG(0x40023830)
#define RCC_APB1ENR   REG(0x40023840)
#define RCC_APB2ENR   REG(0x40023844)
#define PWR_CR        REG(0x40007000)
#define PWR_CSR       REG(0x40007004)
#define FLASH_ACR     REG(0x40023C00)

/* --- GPIO / USART3 (TX = PB10, AF7, APB1 @ 45 MHz) ---------------------- */
#define GPIOB_MODER   REG(0x40020400)
#define GPIOB_AFRH    REG(0x40020424)
#define USART3_SR     REG(0x40004800)
#define USART3_DR     REG(0x40004804)
#define USART3_BRR    REG(0x40004808)
#define USART3_CR1    REG(0x4000480C)

#ifndef ZF_UART_BAUD
#define ZF_UART_BAUD  9600u
#endif

/* --- DWT ----------------------------------------------------------------- */
#define DEMCR         REG(0xE000EDFC)
#define DWT_CTRL      REG(0xE0001000)
#define DWT_CYCCNT    REG(0xE0001004)
#define DWT_LAR       REG(0xE0001FB0)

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

static void uart_init(void)
{
    RCC_AHB1ENR |= (1u << 1);                   /* GPIOB */
    RCC_APB1ENR |= (1u << 18);                  /* USART3 */
    /* PB10 -> AF7 (USART3_TX) */
    GPIOB_MODER = (GPIOB_MODER & ~(3u << 20)) | (2u << 20);
    GPIOB_AFRH = (GPIOB_AFRH & ~(0xFu << 8)) | (7u << 8);
    /* BRR is fck/baud in 12.4 fixed point; 45 MHz APB1 kernel clock */
    USART3_BRR = (45000000u + ZF_UART_BAUD / 2u) / ZF_UART_BAUD;
    USART3_CR1 = (1u << 13) | (1u << 3);        /* UE, TE */
}

static void uart_putc(char c)
{
    while (!(USART3_SR & (1u << 7))) ;          /* TXE */
    USART3_DR = (uint32_t)c;
}

static void uart_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') uart_putc('\r');
        uart_putc(*s++);
    }
}

static void uart_u32(uint32_t v)
{
    char buf[11];
    int i = 10;
    buf[i] = 0;
    do { buf[--i] = (char)('0' + v % 10); v /= 10; } while (v && i);
    uart_puts(&buf[i]);
}

static void dwt_init(void)
{
    DEMCR |= (1u << 24);                        /* TRCENA */
    DWT_LAR = 0xC5ACCE55;                       /* unlock (no-op if absent) */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;                             /* CYCCNTENA */
}

typedef struct { uint32_t min, max; uint64_t sum; } stat_t;

static void stat_reset(stat_t *s) { s->min = 0xFFFFFFFFu; s->max = 0; s->sum = 0; }
static void stat_add(stat_t *s, uint32_t c)
{
    if (c < s->min) s->min = c;
    if (c > s->max) s->max = c;
    s->sum += c;
}
static void stat_print(const char *name, const stat_t *s, uint32_t n)
{
    uart_puts(name);
    uart_puts(": min=");   uart_u32(s->min);
    uart_puts(" avg=");    uart_u32((uint32_t)(s->sum / n));
    uart_puts(" max=");    uart_u32(s->max);
    uart_puts(" cycles\n");
}

/* busy-wait using the DWT cycle counter (180 MHz core clock) */
static void delay_s(uint32_t s)
{
    while (s--) {
        uint32_t start = DWT_CYCCNT;
        while ((DWT_CYCCNT - start) < 180000000u) ;
    }
}

int main(void)
{
    clock_180mhz();
    uart_init();
    dwt_init();

    for (;;) {
    uart_puts("\nzeta-filter cbench @ STM32F429 180MHz, ");
    uart_u32(N_EMB);
    uart_puts(" samples, float32\n");

    const zf_real g_w[3] = { 0.0f, 0.0f, -1.0f };
    zf_real m_w[3] = { 0.2f, 0.0f, -0.4f };
    { zf_real n = vec3_norm(m_w); m_w[0] /= n; m_w[1] /= n; m_w[2] /= n; }
    const zf_real aw[2] = { 1.0f/(0.002f*0.002f), 1.0f/(0.03f*0.03f) };
    stat_t st;
    uint32_t t0, t1;

    /* --- mahony --- */
    {
        mahony_filter_t mh; mahony_init(&mh, 8.0f, 0.0f);
        stat_reset(&st);
        for (uint32_t i = 0; i < N_EMB; i++) {
            t0 = DWT_CYCCNT;
            mahony_update(&mh, emb_gyro[i], emb_accel[i], emb_mag[i], g_w, m_w, EMB_DT);
            t1 = DWT_CYCCNT;
            stat_add(&st, t1 - t0);
        }
        stat_print("mahony  ", &st, N_EMB);
    }

    /* --- zeta (predict + QUEST + kappa_obs + update) --- */
    {
        zeta_filter_t zf; zeta_init(&zf, 1e-4f);
        stat_reset(&st);
        for (uint32_t i = 0; i < N_EMB; i++) {
            t0 = DWT_CYCCNT;
            if (i > 0) zeta_predict(&zf, emb_gyro[i], EMB_DT);
            zf_real b[2][3], r[2][3], qq[4];
            for (int k = 0; k < 3; k++) {
                b[0][k] = emb_accel[i][k]; b[1][k] = emb_mag[i][k];
                r[0][k] = g_w[k];          r[1][k] = m_w[k];
            }
            quest_solve(b, r, aw, qq);
            zf_real kobs = kappa_obs_fisher(b, aw);
            zf_real zo[4] = { kobs*qq[0], kobs*qq[1], kobs*qq[2], kobs*qq[3] };
            zeta_update(&zf, zo);
            t1 = DWT_CYCCNT;
            stat_add(&st, t1 - t0);
        }
        stat_print("zeta    ", &st, N_EMB);
    }

    /* --- madgwick (analytical MARG) --- */
    {
        madgwick_t mg; madgwick_init(&mg, 0.13f);
        stat_reset(&st);
        for (uint32_t i = 0; i < N_EMB; i++) {
            zf_real sf[3] = { -emb_accel[i][0], -emb_accel[i][1], -emb_accel[i][2] };
            t0 = DWT_CYCCNT;
            madgwick_update(&mg, emb_gyro[i], sf, emb_mag[i], EMB_DT);
            t1 = DWT_CYCCNT;
            stat_add(&st, t1 - t0);
        }
        stat_print("madgwick", &st, N_EMB);
    }

    /* --- madgwick, plain-style (same math, helper-based code) --- */
    {
        madgwick_plain_t mp; madgwick_plain_init(&mp, 0.13f);
        stat_reset(&st);
        for (uint32_t i = 0; i < N_EMB; i++) {
            zf_real sf[3] = { -emb_accel[i][0], -emb_accel[i][1], -emb_accel[i][2] };
            t0 = DWT_CYCCNT;
            madgwick_plain_update(&mp, emb_gyro[i], sf, emb_mag[i], EMB_DT);
            t1 = DWT_CYCCNT;
            stat_add(&st, t1 - t0);
        }
        stat_print("madg-pl ", &st, N_EMB);
    }

    /* --- mekf --- */
    {
        mekf_filter_t mk; mekf_init(&mk, 1e-4f, 0.002f, 0.03f, 0.0f);
        stat_reset(&st);
        for (uint32_t i = 0; i < N_EMB; i++) {
            t0 = DWT_CYCCNT;
            mekf_predict(&mk, emb_gyro[i], EMB_DT);
            mekf_update_joint(&mk, emb_accel[i], emb_mag[i], g_w, m_w);
            t1 = DWT_CYCCNT;
            stat_add(&st, t1 - t0);
        }
        stat_print("mekf    ", &st, N_EMB);
    }

    uart_puts("done (repeats every 5 s)\n");
    delay_s(5);
    }
}
