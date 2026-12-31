#include "hero/program/batch_read.hpp"
#include "hero/program/command_queue.hpp"

#include <cstdio>
#include <cstring>
#include <iterator>

using hero::program::batch_read_piece;
using hero::program::concurrent_read_off;
using hero::program::ConcurrentReadSetup;
using hero::program::piped_decode_budget_ms;
using hero::program::piped_read_lead_in;
using hero::program::piped_read_piece;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void command_queue_test() {
    hero::program::CommandQueue commands;
    std::string line;
    CHECK(!commands.next(line, false));
    commands.push("GEN 1");
    commands.push("BYIELD 7");
    commands.push("BSTOP 3");
    commands.push("BYIELD 9");
    commands.push("GEN 2\r");
    commands.push("STOP\r");
    CHECK(commands.stopped());
    commands.reset_stop();
    CHECK(!commands.stopped());
    int stopped = -1, first = -1;
    const auto left = commands.controls([&](int slot) { stopped = slot; }, [&](int slot) {
        if (first >= 0) return false;
        first = slot;
        return true;
    });
    CHECK(left == 3 && stopped == 3 && first == 7);
    commands.close();
    CHECK(commands.next(line, true) && line == "GEN 1");
    CHECK(commands.next(line, false) && line == "BYIELD 9");
    CHECK(commands.next(line, true) && line == "GEN 2");
    CHECK(!commands.next(line, true));
}

int main() {
    command_queue_test();

    CHECK(batch_read_piece(false, false, false, false, 2048, 8) == 0);
    CHECK(batch_read_piece(true, true, true, false, 2048, 8) == 0);

    CHECK(batch_read_piece(true, false, false, false, 2048, 8) == 2048);
    CHECK(batch_read_piece(true, false, false, true, 2048, 8) == 2048);

    CHECK(batch_read_piece(true, false, true, true, 2048, 8) == 2048);

    CHECK(batch_read_piece(true, false, true, false, 2048, 8) == 8 * 2048);
    CHECK(batch_read_piece(true, false, true, false, 1024, 4) == 4096);

    CHECK(batch_read_piece(true, false, true, false, 2048, 0) == 0);

    CHECK(batch_read_piece(true, false, false, false, 0, 8) == 1);

    for (int64_t c : {256, 1000, 2048, 4096})
        for (int64_t k : {1, 3, 8, 16}) CHECK(batch_read_piece(true, false, true, false, c, k) % c == 0);

    CHECK(concurrent_read_off({}) == nullptr);
    bool ConcurrentReadSetup::*const each[] = {
        &ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
        &ConcurrentReadSetup::pcie_dma,     &ConcurrentReadSetup::helper_caches,   &ConcurrentReadSetup::staged_source,
        &ConcurrentReadSetup::other_source};
    const char* named[std::size(each)] = {};
    auto same = [](const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        s.*each[i] = true;
        named[i] = concurrent_read_off(s);
        CHECK(named[i] != nullptr);
        for (size_t j = 0; j < i; ++j) CHECK(!same(named[i], named[j]));
    }
    CHECK(same(named[0], "HERO_PREFILL_HELP"));
    CHECK(same(named[3], "--pcie-mode dma"));

    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        for (size_t j = i; j < std::size(each); ++j) s.*each[j] = true;
        CHECK(same(concurrent_read_off(s), named[i]));
    }

    CHECK(piped_read_piece(0, 8192) == 0);
    CHECK(piped_read_piece(-5, 8192) == 0);
    CHECK(piped_read_piece(32768, 8192) == 32768);
    CHECK(piped_read_piece(20000, 8192) == 16384);
    CHECK(piped_read_piece(4096, 8192) == 8192);
    CHECK(piped_read_piece(1 << 30, 8192) == 32 * 8192);
    CHECK(piped_read_piece(5000, 0) == 32);
    for (int64_t c : {1024, 2048, 6144, 8192})
        for (int64_t p : {1, 1000, 9000, 50000, 300000}) CHECK(piped_read_piece(p, c) % c == 0);

    CHECK(piped_decode_budget_ms(2000.0, 2.0, 400.0, 0.0) == 400.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.35, 3000.0, 0.0) == 700.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.0, 400.0, 150.0) == 150.0);
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 0.0, 0.0) == 4000.0);
    CHECK(piped_decode_budget_ms(-5.0, -1.0, 400.0, -3.0) == 0.0);

    CHECK(piped_read_lead_in(true, true, 0.0, 400.0));
    CHECK(piped_read_lead_in(true, true, 1400.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, 1401.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, -1.0, 400.0));
    CHECK(!piped_read_lead_in(false, true, 0.0, 400.0));
    CHECK(!piped_read_lead_in(true, false, 0.0, 400.0));
    if (fails == 0) std::printf("batch_read_test: ok\n");
    return fails == 0 ? 0 : 1;
}
