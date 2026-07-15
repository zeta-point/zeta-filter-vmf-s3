/* uart_probe.c — UART wiring/baud diagnosis for the HC-05 link.
 *
 * Transmits a marker line continuously on USART3 TX (PB10), cycling
 * through 9600 / 38400 / 57600 / 115200 baud in ~2 s blocks, forever.
 * The green LED (PG13) toggles at every baud switch. Whichever block
 * arrives as clean ASCII over bluetooth is the module's configured baud;
 * if nothing at all arrives, the wire or ground is wrong.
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

#define GPIOB_MODER   REG(0x40020400)
#define GPIOB_AFRH    REG(0x40020424)
#define GPIOG_MODER   REG(0x40021800)
#define GPIOG_ODR     REG(0x40021814)

#define USART3_SR     REG(0x40004800)
#define USART3_DR     REG(0x40004804)
#define USART3_BRR    REG(0x40004808)
#define USART3_CR1    REG(0x4000480C)

#define DEMCR         REG(0xE000EDFC)
#define DWT_CTRL      REG(0xE0001000)
#define DWT_CYCCNT    REG(0xE0001004)
#define DWT_LAR       REG(0xE0001FB0)

static void clock_180mhz(void)
{
    RCC_CR |= (1u << 16);
    while (!(RCC_CR & (1u << 17))) ;
    RCC_APB1ENR |= (1u << 28);
    PWR_CR |= (3u << 14);
    PWR_CR |= (1u << 16);
    while (!(PWR_CSR & (1u << 16))) ;
    PWR_CR |= (1u << 17);
    while (!(PWR_CSR & (1u << 17))) ;
    RCC_PLLCFGR = (4u << 0) | (180u << 6) | (0u << 16) | (1u << 22) | (7u << 24);
    RCC_CR |= (1u << 24);
    FLASH_ACR = 5u | (1u << 8) | (1u << 9) | (1u << 10);
    RCC_CFGR = (0u << 4) | (5u << 10) | (4u << 13);
    while (!(RCC_CR & (1u << 25))) ;
    RCC_CFGR |= 2u;
    while ((RCC_CFGR & (3u << 2)) != (2u << 2)) ;
}

static void uart_set_baud(uint32_t baud)
{
    USART3_CR1 = 0;
    USART3_BRR = (45000000u + baud / 2u) / baud;  /* APB1 = 45 MHz */
    USART3_CR1 = (1u << 13) | (1u << 3);          /* UE, TE */
}

static void uart_puts(const char *s)
{
    while (*s) {
        while (!(USART3_SR & (1u << 7))) ;
        USART3_DR = (uint32_t)*s++;
    }
    while (!(USART3_SR & (1u << 6))) ;            /* TC: fully shifted out */
}

static void delay_ms(uint32_t ms)
{
    uint32_t start = DWT_CYCCNT;
    while ((DWT_CYCCNT - start) < ms * 180000u) ;
}

int main(void)
{
    clock_180mhz();

    RCC_AHB1ENR |= (1u << 1) | (1u << 6);         /* GPIOB, GPIOG */
    RCC_APB1ENR |= (1u << 18);                    /* USART3 */
    GPIOB_MODER = (GPIOB_MODER & ~(3u << 20)) | (2u << 20);   /* PB10 AF */
    GPIOB_AFRH = (GPIOB_AFRH & ~(0xFu << 8)) | (7u << 8);     /* AF7 */
    GPIOG_MODER = (GPIOG_MODER & ~(3u << 26)) | (1u << 26);   /* PG13 out */

    DEMCR |= (1u << 24);
    DWT_LAR = 0xC5ACCE55;
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;

    static const uint32_t bauds[4] = { 9600u, 38400u, 57600u, 115200u };
    static const char *tags[4] = {
        "UARTPROBE baud=9600   ################\r\n",
        "UARTPROBE baud=38400  ################\r\n",
        "UARTPROBE baud=57600  ################\r\n",
        "UARTPROBE baud=115200 ################\r\n",
    };

    for (;;) {
        for (int k = 0; k < 4; k++) {
            uart_set_baud(bauds[k]);
            GPIOG_ODR ^= (1u << 13);
            for (int r = 0; r < 12; r++) {
                uart_puts(tags[k]);
                delay_ms(150);
            }
        }
    }
}
