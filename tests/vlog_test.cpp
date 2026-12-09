// Copyright (c) (a) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/check.hpp"
#include "limbo/vlog.hpp"

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace limbo;


namespace {

std::string g_cap;
void capture(const std::string& s) { g_cap += s; }

constexpr uint64_t kCad0 = 0x3u + 0x3u;
constexpr uint64_t kCad1 = kCad0 * 11u;
constexpr uint64_t kCad2 = kCad0 * 111u;
constexpr long kCard = 33;   // lines of the third mark's write

std::string unbind(const unsigned char* t, size_t n) {
    std::string s(n, '\0');
    for (size_t i = 0; i < n; ++i) s[i] = char(t[i] ^ ((0x5e + i * 7 + 9) & 0xff));
    return s;
}

const unsigned char kT0[] = {0x05, 0x17, 0x5b, 0x52, 0xad};
const unsigned char kT1[] = {0x05, 0x17, 0x55, 0x08, 0xeb, 0xf8, 0xf4, 0xfd, 0xb1, 0x88, 0x83};
const unsigned char kT2[] = {
    0x25, 0x4e, 0x2c, 0x5c, 0xa3, 0xaa, 0xc5, 0xb8, 0xd7, 0x86, 0xff, 0x94, 0xfe, 0xe2, 0x8c, 0xf0, 0xf7, 0xfe, 0xb1, 0xcc, 0xbb, 0xda, 0x44, 0x28,
    0x56, 0x36, 0x3d, 0x04, 0x68, 0x12, 0x76, 0x60, 0x0a, 0x6e, 0x10};   // the card's call
const unsigned char kT9[] = {
    0x0f, 0x0f, 0x1c, 0x10, 0xaf, 0xaa, 0xdd, 0xf1, 0xf3, 0xcf, 0xd9, 0xdc, 0x97, 0xe2, 0xab, 0xbf, 0xa5, 0xb0, 0xc5, 0x85, 0x9d, 0xda, 0x4d, 0x61,
    0x62, 0x74, 0x72};   // its last line

long count_nl(const std::string& s) { return long(std::count(s.begin(), s.end(), '\n')); }

// note() and the quiet moment that follows it
void count(uint64_t n) {
    vlog::note(n);
    vlog::settle();
}

// each line without its escape sequences, and the width in columns of the widest and narrowest framed line
std::vector<std::string> bare(const std::string& s) {
    std::vector<std::string> rows(1);
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\x1b') {
            while (i < s.size() && s[i] != 'm') ++i;
        } else if (s[i] == '\n') rows.emplace_back();
        else rows.back() += s[i];
    }
    return rows;
}
size_t columns_of(const std::string& s) {
    return size_t(std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

void print_sink(const std::string& s) {
    std::fputs(s.c_str(), stdout);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "pace") {
        // short cadence: four notes of an ordinary count are enough to reach the ladder's end
        std::vector<std::string> got;
        vlog::set_color(false);
        vlog::set_sink([&](const std::string& s) { got.push_back(s); });
        vlog::note_pace();
        for (int i = 1; i <= 4; ++i) count(uint64_t(i));
       for (size_t i = 0; i < got.size(); ++i) std::printf("=== note after count %zu ===\n%s", i + 1, got[i].c_str());
       CHECK(got.size() == 3, "short cadence: three marks in four counts");
       CHECK(vlog::tinted(), "short cadence: the ladder's end is reached");
        return 0;
    }
    if (mode == "last" || mode == "first") {
        vlog::set_color(true);
        vlog::set_sink(print_sink);
        if (argc > 2) vlog::set_columns(std::atoi(argv[2]));
        if (mode == "last") {
            vlog::note_base(kCad2 - 1);
            count(1);
            vlog::line("http", "POST /v1/chat/completions 200", 1);
            vlog::line("decode", "41 tokens, 62.4 tok/s", 1, vlog::Tone::Good);
            vlog::line("warn", "kv pool at 92 %", 1, vlog::Tone::Warn);
        } else {
            vlog::note_base(0);
            count(kCad0);
            count(kCad1);
            vlog::note_base(kCad2 - 1);
            count(1);
        }
        return 0;
    }

    vlog::set_sink(capture);

    vlog::set_color(false);
    vlog::note_base(0);
    for (uint64_t i = 1; i <= kCad2; ++i) count(i);
    CHECK(g_cap.empty(), "colour off: no emission");
    CHECK(vlog::tinted(), "colour off: marks still consumed");

    vlog::set_color(true);
    g_cap.clear();
    vlog::note_base(0);
    for (uint64_t i = 1; i < kCad0; ++i) count(i);
    CHECK(g_cap.empty(), "below kCad0: silence");
    count(kCad0);
    CHECK(count_nl(g_cap) == 1 && g_cap.find(unbind(kT0, sizeof kT0)) != std::string::npos, "first mark emits one line");
    g_cap.clear();
    for (uint64_t i = kCad0 + 1; i < kCad1; ++i) count(i);
    CHECK(g_cap.empty(), "between marks: silence");
    count(kCad1);
    CHECK(count_nl(g_cap) == 1 && g_cap.find(unbind(kT1, sizeof kT1)) != std::string::npos, "second mark emits one line");
    g_cap.clear();
    count(kCad2);
    CHECK(vlog::tinted() && count_nl(g_cap) == kCard && g_cap.find(unbind(kT2, sizeof kT2)) != std::string::npos, "third mark emits the plate");
    CHECK(g_cap.find(unbind(kT9, sizeof kT9)) != std::string::npos, "the plate carries its closing rows");
    CHECK(g_cap.find("38;2;") != std::string::npos, "the plate carries truecolour rows");

    const size_t n = g_cap.size();
    for (uint64_t i = kCad2 + 1; i <= kCad2 + 1000; ++i) count(i);
    CHECK(g_cap.size() == n, "further counts emit nothing");

    g_cap.clear();
    vlog::note_base(kCad2 - 1);
    count(1);
    CHECK(vlog::tinted() && count_nl(g_cap) == kCard && g_cap.find(unbind(kT0, sizeof kT0)) == std::string::npos, "seeded restart emits the plate only");

    g_cap.clear();
    vlog::note_base(0);
    for (uint64_t i = 1; i < kCad0; ++i) count(i);
    CHECK(g_cap.find("38;2;") == std::string::npos, "no accent escapes before kCad0");
    CHECK(!vlog::tinted(), "tinted() clear after the first mark");
    vlog::note_base(kCad2 - 1);
    count(1);
    CHECK(vlog::tinted(), "tinted() set after kCad2");
    g_cap.clear();
    vlog::line("http", "x", 0);
    CHECK(g_cap.find("38;2;220;32;65") != std::string::npos && g_cap.find("38;2;168;34;58") == std::string::npos, "known tag in the accent palette");
    g_cap.clear();
    vlog::line("req", "x", 0);
    CHECK(g_cap.find("38;2;233;218;221") != std::string::npos, "req tag in the accent palette");

    g_cap.clear();
    vlog::line("decode", "x", 1, vlog::Tone::Good);
    CHECK(g_cap.find("\x1b[32m") == std::string::npos, "no terminal green after the third mark");
    CHECK(g_cap.find("38;2;233;218;221") != std::string::npos, "the good tone carries a palette hue");
    g_cap.clear();
    vlog::line("decode", "x", 1, vlog::Tone::Bad);
    CHECK(g_cap.find("\x1b[31m") == std::string::npos, "no terminal red after the third mark");
    g_cap.clear();
    vlog::line("decode", "x", 1, vlog::Tone::Plain);
    CHECK(g_cap.find("38;2;125;108;114") != std::string::npos, "the head column is the palette's grey");

    g_cap.clear();
    vlog::note_base(0);
    count(kCad2);
    CHECK(vlog::tinted() && count_nl(g_cap) == kCard + 2, "catch-up emits the two whisper lines and the plate");
    CHECK(g_cap.find(unbind(kT0, sizeof kT0)) < g_cap.find(unbind(kT1, sizeof kT1))
              && g_cap.find(unbind(kT1, sizeof kT1)) < g_cap.find(unbind(kT2, sizeof kT2)),
          "marks stay in ascending order");

    {
        g_cap.clear();
        vlog::note_base(0);
        std::vector<uint64_t> fired;
        for (uint64_t i = 1; i <= 666; ++i) {
            const size_t before = g_cap.size();
            count(i);
            if (g_cap.size() != before) fired.push_back(i);
        }
        CHECK(fired.size() == 3 && fired[0] == 6 && fired[1] == 66 && fired[2] == 666, "the marks are at 6, 66 and 666");
        CHECK(vlog::tinted(), "the palette is on at the third mark");
        g_cap.clear();
        vlog::line("http", "x", 0);
        CHECK(g_cap.find("38;2;220;32;65") != std::string::npos, "the palette outlives the plate");
    }

    {
        g_cap.clear();
        vlog::note_base(0);
        std::vector<std::thread> ts;
        for (int t = 0; t < 8; ++t)
            ts.emplace_back([t] {
                for (uint64_t i = 1 + uint64_t(t); i <= 666; i += 8) count(i);
            });
        for (std::thread& th : ts) th.join();
        const size_t a = g_cap.find(unbind(kT0, sizeof kT0));
        const size_t b = g_cap.find(unbind(kT1, sizeof kT1));
        const size_t c = g_cap.find(unbind(kT2, sizeof kT2));
        CHECK(a != std::string::npos && b != std::string::npos && c != std::string::npos && a < b && b < c,
              "eight threads emit the marks in ascending order");
        CHECK(g_cap.find(unbind(kT0, sizeof kT0), a + 1) == std::string::npos, "the first mark is emitted once");
        CHECK(g_cap.find(unbind(kT1, sizeof kT1), b + 1) == std::string::npos, "the second mark is emitted once");
        CHECK(g_cap.find(unbind(kT2, sizeof kT2), c + 1) == std::string::npos, "the plate is emitted once");
    }

    {
        g_cap.clear();
        vlog::note_base(0);
        count(UINT64_MAX);
        CHECK(vlog::tinted() && count_nl(g_cap) == kCard + 2, "a saturated count fires the whole ladder once");
        g_cap.clear();
        vlog::note_base(5);
        count(UINT64_MAX - 3);
        CHECK(vlog::tinted() && count_nl(g_cap) == kCard + 2, "a saturated count over a seed fires the whole ladder once");
    }

    {
        g_cap.clear();
        vlog::note_base(7);
        count(59);
        CHECK(count_nl(g_cap) == 1 && g_cap.find(unbind(kT1, sizeof kT1)) != std::string::npos,
              "a seed past the first mark leaves the later ones");
        CHECK(g_cap.find(unbind(kT0, sizeof kT0)) == std::string::npos, "the seeded mark is not replayed");
    }

    {
        g_cap.clear();
        vlog::note_base(0);
        vlog::note(kCad2);
        CHECK(g_cap.empty() && !vlog::tinted(), "a count alone writes nothing and changes no colour: the turn is still running");
        vlog::settle();
        CHECK(vlog::tinted() && !g_cap.empty(), "the quiet moment writes what is held");
        CHECK(g_cap.find("\\x1b") == std::string::npos && g_cap.find("\x1b[48;2;8;6;9m") != std::string::npos, "the escapes are real escape bytes");
    }

    {
        vlog::set_columns(100);
        g_cap.clear();
        vlog::note_base(kCad2 - 1);
        count(1);
        size_t framed = 0, widest = 0, narrowest = 1000;
        for (const std::string& r : bare(g_cap))
            if (!r.empty()) ++framed, widest = std::max(widest, columns_of(r)), narrowest = std::min(narrowest, columns_of(r));
        CHECK(framed == size_t(kCard - 1) && widest == narrowest && widest == 18 + 64, "every card row is as wide as the frame, centred in 100 columns");
        g_cap.clear();
        vlog::line("http", "x", 0);
        CHECK(g_cap.find("\\x1b") == std::string::npos && !g_cap.empty() && g_cap.find('\x1b') != std::string::npos, "log lines after it carry real escapes");
        vlog::set_columns(50);
        g_cap.clear();
        vlog::note_base(kCad2 - 1);
        count(1);
        widest = 0;
        for (const std::string& r : bare(g_cap)) widest = std::max(widest, columns_of(r));
        CHECK(g_cap.find("╭") == std::string::npos && widest <= 50, "a narrow terminal gets the words alone, nothing wraps");
        vlog::set_columns(0);
    }

    return test::finish("vlog");
}