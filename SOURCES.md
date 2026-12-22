# Sources and rights

Sanjay Prasad H S · Research snapshot

- Data and benchmark context: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li. The sample files contain model outputs.
- Architecture background: [RWKV](https://github.com/BlinkDL/RWKV-LM) and [YOCO](https://arxiv.org/abs/2405.05254).
- External tooling: [SKY130](https://github.com/google/skywater-pdk), [OpenROAD](https://github.com/The-OpenROAD-Project/OpenROAD), [Yosys](https://github.com/YosysHQ/yosys) and [Verilator](https://github.com/verilator/verilator).

External dependencies retain their own terms. No third-party PDK or commercial SRAM distribution is included. This public snapshot does not grant a separate reuse license. Please contact the author through GitHub for licensing requests.

The RTL tests use portable behavioral memories. The W13 FPGA target follows the [Digilent constraints](https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc). The optional DDR3L build downloads a verified board preset separately. The optional F2 checks require a local [AWS FPGA HDK and SDK](https://github.com/aws/aws-fpga/tree/c0671419010779e0ebcc136987ba2c8fd167b063). No vendor libraries or trained ROM images are distributed here.

## Caravel and chipIgnite

The W13 wrapper follows the [Caravel user-project interface](https://github.com/chipfoundry/caravel_user_project). The public simulations use [behavioral memories](sim/memory.v) and the W14 core exposes external memory ports. Neither needs the physical SRAM library.

The original physical design experiment used [ChipFoundry CF_SRAM_1024x32](https://github.com/chipfoundry/CF_SRAM_1024x32). Obtain any physical views directly from the vendor under terms that cover your use. Read the [repository license](https://github.com/chipfoundry/CF_SRAM_1024x32/blob/main/LICENSE) together with the [specific layout file notice](https://github.com/chipfoundry/CF_SRAM_1024x32/blob/b722e3dce8696fb75e9e532a27169e0ea836ed5b/lef/CF_SRAM_1024x32.lef#L1-L22) and any separate agreement. ChipFoundry and its licensors retain their rights. This snapshot excludes those physical views and grants no rights to vendor IP.
