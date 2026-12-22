# W13 over I²C

The `arty_i2c` build connects the W13 vocabulary projection to an external I²C controller. The controller sends one vector and reads its 4,096 scores. The computer still runs the recurrent layers and chooses the next token.

## Connect the board

Use a shared ground and **3.3 V logic**. Both SCL and SDA need pull-ups to 3.3 V. Check the controller's existing pull-ups before adding any, and keep 5 V pull-ups off these pins. Both sides must release the lines for a high level. See the [Digilent Arty A7-100T constraints](https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc) and [NXP I²C bus specification](https://www.nxp.com/docs/en/user-guide/UM10204.pdf).

| Pmod JA | FPGA pin | Signal | Direction |
|---|---|---|---|
| JA1 | G13 | SCL | Open-drain, bidirectional |
| JA2 | B11 | SDA | Open-drain, bidirectional |
| JA7 | D13 | DATA_READY | Optional FPGA output, high when a byte is available |

Use the [I²C build constraints](i2c.xdc) with [the shared Pmod constraints](pmod.xdc). With the ROM images in `build/`, run `vivado -mode batch -source build.tcl -tclargs i2c` from this directory. The controller needs a raw I²C interface with clock stretching. The USB UART host in `host.py` cannot issue I²C transactions.

## Transfer one vector

1. Set **100 kHz**, **7-bit address `0x42`**. The on-wire address bytes are `84` for write and `85` for read, in hex. Send bytes MSB first, with no register pointer or length prefix.
2. Write **132 bytes**. Start with hex `A5 5A`, then the right shift (0–31), then 128 signed activation bytes in order, then the XOR of the shift and all activation bytes. A byte ACK confirms bus delivery. The [packet parser](story_packet.v) checks the shift and checksum separately. Where a controller limits write lengths, split on whole bytes with less than 100 ms between bytes.
3. Issue a repeated START or STOP followed by START. A read address receives a NACK when no byte is ready. Retry with a timeout or use DATA_READY. A rejected address consumes nothing.
4. Read **16,387 bytes**. For a 32-byte buffer, read 512 chunks of 32 bytes and a final chunk of 3. ACK each byte except the last in each chunk. NACK the last byte, then STOP or issue a repeated START. The next accepted read resumes at the next unread byte.
5. Check hex `5A A5`, followed by 4,096 signed 32-bit scores in **little-endian byte order**, then the XOR of the 16,384 score bytes. Finish the reply before starting another vector. Reset with BTN0 and retry the vector if alignment is uncertain.

The target consumes each byte on its eighth rising SCL edge. A final NACK therefore keeps the following byte pending. At 100 kHz the producer has about 1,500 fabric clocks from that edge until it must drive the next byte. The projection needs roughly 515 clocks between rows. If the controller ACKs while the next byte is still pending, the target can hold SCL low for up to 2,048 fabric clocks waiting for the byte, followed by 32 clocks for data setup. If no byte appears, the link releases both lines and pulses `rx_error`. Discard an over-read response.

With 32-byte reads and one write, 17,033 total address and data bytes take at least **1.53 seconds per projection** at nine clocks per byte. START, STOP, retries, controller overhead and host compute add time.

## Local checks

The standalone test uses a mock producer and an open-drain bus model. It checks the complete write, repeated START, chunk boundaries, unavailable reads, delayed scores, truncation, reset and over-read recovery.

```sh
iverilog -g2012 -Wall -s tb_i2c -o /tmp/w13-tb-i2c i2c_link.v tb_i2c.sv
vvp /tmp/w13-tb-i2c
```

With the exported test fixtures and ROM images available, [check_pmod.sh](check_pmod.sh) exercises the complete response through the top-level pins in simulation. Hardware timing, pull-up behavior and physical board operation need a board test.
