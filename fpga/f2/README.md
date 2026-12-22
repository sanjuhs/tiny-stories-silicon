# W13 over AXI4-Lite

The [custom logic top](cl_w13.sv) compiles against the F2 HDK port declarations. A **local AXI4-Lite driver** supplies the shell-side signals. It wraps the same [W13 vocabulary head](../arty/vocab_head.v) used by the Arty UART demo. It does not instantiate the AWS shell or emulate PCIe. No Amazon FPGA Image (AFI) was built or loaded.

## Measured in simulation

Seed 11 and the prompt “Once upon a time, there was a little robot named Chip.” produced **173 continuation tokens** followed by an end token. Each run used 188 requests, one for beginning-of-sequence, 14 for the prompt and 173 feeding sampled tokens back into the host. The host computes the recurrent layers and samples. The RTL returns all 4,096 signed vocabulary scores on each request.

| Testbench | Requests | Exact scores vs integer reference | Simulated clocks per request |
|---|---:|---:|---:|
| Arty UART pins, 100 clocks per bit | 188 | 770,048 / 770,048 | 16,519,005 |
| AXI4-Lite register driver | 188 | 770,048 / 770,048 | 2,171,718 |
| F2 custom logic with HDK ports | 188 | 770,048 / 770,048 | 2,171,718 |

The signed little-endian 32-bit score streams had the same SHA-256 digest, `b08d27a7f9fb5978223893577b83981609950727f94621b1225e1fdeb1bf70bb`. All three starting vectors also matched the archived reference. The AXI driver issued 16,385 reads and 130 writes per projection, including deliberate polling pauses, response stalls and a second start that must fail while busy. The UART driver includes framing and host-side test delays. Clock counts do not measure hardware throughput or predict an AWS speedup.

See [the lab instructions](../README.md) for the offline tests.

## Register map

The [F2 PCIe memory map](https://github.com/aws/aws-fpga/blob/f2/hdk/docs/AWS_Fpga_Pcie_Memory_Map.md) connects application BAR0 to OCL AXI4-Lite. These candidate byte offsets belong to this simulation and differ from the Caravel Wishbone offsets.

| Offset | Operation | Value |
|---|---|---|
| 0x00 | Read | ID 0x57313346 |
| 0x04 | Read | Bits 0–3 indicate busy, score available, final score available and 128 input bytes loaded |
| 0x08 | Write | Start with shift 0–31 after loading 128 activations |
| 0x0c | Write | Append the low byte as a signed activation |
| 0x10 | Read | Consume the next score on an accepted read response |

The slave buffers address and data independently and permits one outstanding response in each direction. Only byte-zero or full-word writes are accepted. Tests exercise reset, invalid and unaligned offsets, invalid strobes, partial and excess inputs, an invalid shift, busy starts, empty reads, all three write-channel orderings, and response backpressure. The startup test holds a status response across the first available score. This is directed functional coverage, not a general AXI compliance certification.

The wrapper connects the shell clock, synchronous main reset, IDs and OCL ports. It uses the template IDs for simulation and HDK tie-offs for unused interfaces. The vendor's DDR stub is present solely to elaborate its unused DDR template. [The lint configuration](hdk.vlt) limits two exceptions to vendor files with unused USER pins and zero-extended tie-offs. This design uses no HBM, function-level reset, DMA or virtual JTAG debug bridge. The [C host probe](host_probe.md) exercises the same register offsets.

## Moving to F2

Stage the design and ROMs in an HDK build project. Confirm the design IDs, ROM initialization and shell requirements, run the actual shell simulation, close timing, build the design checkpoint, register an AFI and load it on an authorized F2 instance. Test an isolated synthetic image with the AWS host SDK first. The local driver does not access PCIe. See the [AWS developer guide](https://github.com/aws/aws-fpga/blob/f2/User_Guide_AWS_EC2_FPGA_Development_Kit.md).
