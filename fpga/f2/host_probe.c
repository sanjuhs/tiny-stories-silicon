// One known-answer projection on an already loaded W13 image. See host_probe.md.
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <fpga_mgmt.h>

enum { ID = 0, STATUS = 4, START = 8, INPUT_BYTE = 12, SCORE = 16 };
enum { BUSY = 1, VALID = 2, LAST = 4, LOADED = 8, RANK = 128, ROWS = 4096 };

static int read_exact(const char *path, uint8_t *buf, size_t size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 1;
    }
    int ok = fread(buf, 1, size, f) == size && fgetc(f) == EOF && !ferror(f);
    if (fclose(f) || !ok) {
        fprintf(stderr, "Expected exactly %zu readable bytes in %s\n", size, path);
        return 1;
    }
    return 0;
}

static int sdk(int rc, const char *what) {
    if (rc) fprintf(stderr, "%s failed (SDK code %d)\n", what, rc);
    return rc != 0;
}

static int expect(pci_bar_handle_t bar, uint32_t reg, uint32_t expected) {
    uint32_t value;
    if (sdk(fpga_pci_peek(bar, reg, &value), "Read ID/status")) return 1;
    if (value == expected) return 0;
    fprintf(stderr, "Offset 0x%02" PRIx32 " gave 0x%08" PRIx32
                    ", expected 0x%08" PRIx32 "\n", reg, value, expected);
    return 1;
}

static int project(pci_bar_handle_t bar, const uint8_t *input, const uint8_t *scores) {
    if (expect(bar, ID, 0x57313346) || expect(bar, STATUS, 0)) return 1;
    for (unsigned i = 0; i < RANK; ++i) {
        // A partial prior load also reads as idle. Reject an early LOADED bit
        // before any further writes. Reading status also flushes posted writes.
        if (sdk(fpga_pci_poke(bar, INPUT_BYTE, input[i + 1]), "Write activation") ||
            expect(bar, STATUS, i + 1 == RANK ? LOADED : 0)) return 1;
    }
    struct timespec deadline, now;
    if (clock_gettime(CLOCK_MONOTONIC, &deadline)) {
        perror("clock_gettime");
        return 1;
    }
    deadline.tv_sec += 10;
    if (sdk(fpga_pci_poke(bar, START, input[0]), "Start projection")) return 1;

    unsigned failures = 0;
    for (unsigned row = 0; row < ROWS; ++row) {
        uint32_t status, value;
        do {
            if (clock_gettime(CLOCK_MONOTONIC, &now)) {
                perror("clock_gettime");
                return 1;
            }
            if (now.tv_sec > deadline.tv_sec ||
                (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)) {
                fprintf(stderr, "Projection timeout at row %u\n", row);
                return 1;
            }
            if (sdk(fpga_pci_peek(bar, STATUS, &status), "Poll status")) return 1;
        } while (status == BUSY);

        uint32_t ready = BUSY | VALID | (row + 1 == ROWS ? LAST : 0);
        if (status != ready) {
            fprintf(stderr, "Unexpected status 0x%08" PRIx32 " at row %u\n", status, row);
            return 1;
        }
        // SCORE pops a row. Read it once, even when reporting a mismatch.
        if (sdk(fpga_pci_peek(bar, SCORE, &value), "Read score")) return 1;
        const uint8_t *p = scores + 4 * row;
        uint32_t expected = p[0] | (uint32_t)p[1] << 8 |
                            (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
        if (value == expected) continue;
        if (failures == 0) {
            fprintf(stderr, "First mismatch at row %u, got 0x%08" PRIx32
                            ", expected 0x%08" PRIx32 "\n", row, value, expected);
        }
        ++failures;
    }
    if (expect(bar, STATUS, 0)) return 1;
    if (failures) fprintf(stderr, "%u/%u scores differed\n", failures, (unsigned)ROWS);
    return failures != 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s SLOT bos-input.bin bos-scores.bin\n", argv[0]);
        return 2;
    }
    char *end;
    errno = 0;
    long slot = strtol(argv[1], &end, 10);
    if (errno || end == argv[1] || *end || slot < 0 || slot >= FPGA_SLOT_MAX) {
        fprintf(stderr, "Invalid FPGA slot %s\n", argv[1]);
        return 2;
    }
    uint8_t input[1 + RANK], scores[4 * ROWS];
    if (read_exact(argv[2], input, sizeof input) ||
        read_exact(argv[3], scores, sizeof scores)) return 2;
    if (input[0] > 31) {
        fprintf(stderr, "Invalid shift %u\n", (unsigned)input[0]);
        return 2;
    }

    if (sdk(fpga_mgmt_init(), "Initialize FPGA SDK")) return 1;
    int failed = 1, status, qualifier;
    pci_bar_handle_t bar = PCI_BAR_HANDLE_INIT;
    if (sdk(fpga_mgmt_get_status((int)slot, &status, &qualifier), "Check image")) goto close_sdk;
    if (status != FPGA_STATUS_LOADED) {
        fprintf(stderr, "Slot %ld has no ready image (status %d, qualifier %d)\n",
                slot, status, qualifier);
        goto close_sdk;
    }
    if (sdk(fpga_pci_attach((int)slot, FPGA_APP_PF, APP_PF_BAR0, 0, &bar),
            "Attach application BAR0")) goto close_sdk;
    failed = project(bar, input, scores);
    failed |= sdk(fpga_pci_detach(bar), "Detach application BAR0");
close_sdk:
    failed |= sdk(fpga_mgmt_close(), "Close FPGA SDK");
    if (!failed) printf("PASS W13 slot %ld, 4096/4096 scores matched and idle\n", slot);
    return failed;
}
