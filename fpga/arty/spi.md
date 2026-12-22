# W13 over SPI

[spi_link.v](spi_link.v) connects an external SPI controller to the W13 packet parser. The controller needs four SPI signals, a separate **DATA_READY** input and a shared ground. Use the pin assignment for the SPI build. The USB serial connection speaks UART and cannot issue these SPI transactions.

| Signal | FPGA direction | Meaning |
|---|---|---|
| SCLK | Input | Idle low. Sample on rising edges, change data on falling edges. |
| CS_N | Input | Active low. Keep high during reset. |
| MOSI | Input | Request bytes, most significant bit first. |
| MISO | Output during reads | The top level must drive the pin only while `miso_oe` is high and otherwise leave it high impedance. |
| DATA_READY | Output | High between selections when one response byte is available. |

## Send one request

1. Start with no outstanding request. Use SPI mode 0 and 8-bit transfers. Hold CS_N low for all **132 bytes**.
2. Send hex `A5 5A`, one shift byte from 0 through 31, 128 signed activation bytes in two's complement, and the XOR of the shift and activation bytes. Ignore MISO. Keep gaps between complete bytes below the parser's default 100 ms timeout.
3. Raise CS_N. Wait for DATA_READY before each read. Use a host timeout so an invalid request cannot leave the host waiting forever.

## Read one reply

For **each of 16,387 bytes**, wait for DATA_READY, lower CS_N, transmit one dummy byte while sampling MISO, then raise CS_N. Poll the level again after the deselect interval. A controller that holds CS_N low across a multi-byte read must be configured for separate one-byte transactions.

Check hex `5A A5`, then 4,096 signed 32-bit scores in little-endian **byte** order, then the XOR of all score bytes. The bit order within each byte remains MSB first. Finish the entire reply before starting a new request. DATA_READY can fall between scores while the next row is being calculated.

The link latches the direction and transmit byte when selection starts. The parser must hold `tx_valid` and `tx_data` until `tx_ready`. The link pulses `tx_ready` once, on synchronized deselection after exactly eight rising edges. A short or overlong read raises `rx_error` and leaves the same byte pending for retry. A write ending in a partial byte also raises `rx_error`. Completed bytes already reached the parser. Reset the board and restart if packet alignment is uncertain.

## Timing and local test

The design samples external pins in the 100 MHz fabric clock domain through two-stage synchronizers. Start at 1 MHz SCLK. The simulation target is at most 5 MHz with at least 100 ns per high or low phase. Allow at least 100 ns from selecting to the first rising edge, from the last falling edge to deselecting, and between selections. Present MOSI before the first rising edge. Check board timing and signal integrity before relying on the upper rate.

Run from this directory with Icarus Verilog.

```sh
iverilog -g2012 -Wall -s tb_spi -o /tmp/tb_spi spi_link.v tb_spi.sv
vvp /tmp/tb_spi
```

[tb_spi.sv](tb_spi.sv) tests the transport with a 132-byte pattern, every response byte value, clock pauses, producer and consumer stalls, a partial write and retries after short and overlong reads. It drives the byte interface directly. Validating a full numerical projection also requires the parser, vocabulary head and matching ROM images.
