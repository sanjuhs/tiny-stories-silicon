// Offline SDK test double. All register traffic goes through the AXI driver.
#define W13_SDK_TEST
#include "sim_ocl.cpp"
#include <fpga_mgmt.h>
#include <cerrno>

extern "C" int w13_probe_main(int argc, char **argv);

enum Fault { None, Unloaded, WrongId, AlreadyBusy, Partial, WriteError, EarlyLast, Corrupt };
static Fault fault;
static Bus *bus;
static constexpr pci_bar_handle_t handle = 12;
static struct {
    bool open, attached, closed;
    unsigned writes, scores;
} trace;

extern "C" int fpga_mgmt_init(void) {
    trace.open = true;
    return 0;
}
extern "C" int fpga_mgmt_get_status(int slot, int *status, int *qualifier) {
    if (!trace.open || slot != 0) fail("unexpected slot");
    *status = fault == Unloaded ? FPGA_STATUS_CLEARED : FPGA_STATUS_LOADED;
    *qualifier = 0;
    return 0;
}
extern "C" int fpga_pci_attach(int slot, int pf, int bar, uint32_t flags, pci_bar_handle_t *out) {
    if (!trace.open || fault == Unloaded || slot != 0 || pf != FPGA_APP_PF ||
        bar != APP_PF_BAR0 || flags) fail("invalid BAR attachment");
    trace.attached = true;
    *out = handle;
    return 0;
}
extern "C" int fpga_pci_detach(pci_bar_handle_t h) {
    if (!trace.attached || h != handle) fail("invalid BAR detach");
    trace.attached = false;
    return 0;
}
extern "C" int fpga_mgmt_close(void) {
    if (!trace.open || trace.attached) fail("missing BAR detach or duplicate SDK close");
    trace.open = false;
    trace.closed = true;
    return 0;
}
extern "C" int fpga_pci_poke(pci_bar_handle_t h, uint64_t offset, uint32_t value) {
    if (!trace.attached || h != handle) fail("invalid BAR write");
    if (++trace.writes == 11 && fault == WriteError) return -EIO;
    bus->write(offset, value);
    return 0;
}
extern "C" int fpga_pci_peek(pci_bar_handle_t h, uint64_t offset, uint32_t *value) {
    if (!trace.attached || h != handle) fail("invalid BAR read");
    *value = bus->read(offset);
    if (offset == Id && fault == WrongId) *value ^= 1;
    if (offset == Status && fault == EarlyLast && (*value & Valid)) *value |= Last;
    if (offset == Score) {
        if (fault == Corrupt && trace.scores == 42) *value ^= 1;
        ++trace.scores;
    }
    return 0;
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Bus dut;
    bus = &dut;
    const auto run = [&](Fault scenario, unsigned writes, unsigned scores) {
        fault = scenario;
        trace = {};
        int rc = w13_probe_main(argc, argv);
        if (rc != (fault == None ? 0 : 1) || !trace.closed ||
            trace.writes != writes || trace.scores != scores)
            fail("unexpected host result, cleanup or transfer count in scenario", scenario);
    };

    dut.reset();
    run(Unloaded, 0, 0);
    run(WrongId, 0, 0);
    dut.write(Activation, 123); // Interrupted upload, initially indistinguishable from idle.
    run(Partial, 127, 0);
    dut.write(Start, 0);
    run(AlreadyBusy, 0, 0);
    dut.reset();
    run(WriteError, 11, 0);
    dut.reset();
    run(EarlyLast, 129, 0);
    dut.reset();
    run(Corrupt, 129, 4096);
    run(None, 129, 4096); // A mismatch must drain the whole response without reset.
    dut.d.final();
    std::puts("PASS offline SDK probe, seven fault cases and recovery without reset");
}
