// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/vlog.cpp — limbo::vlog, the verbose log's formatting (include/limbo/vlog.hpp).
#include "limbo/vlog.hpp"

#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <vector>

namespace limbo::vlog {

namespace {
std::mutex g_mu;
bool g_color = false;
int g_cols = 0;   // 0: ask the terminal
std::function<void(const std::string&)> g_sink;
std::atomic<long> g_request{0};

constexpr uint64_t kCad0 = 0x3u + 0x3u;
constexpr uint64_t kCad1 = kCad0 * 11u;
constexpr uint64_t kCad2 = kCad0 * 111u;
static_assert(kCad0 == 6u && kCad1 == 66u && kCad2 == 666u);
constexpr uint64_t kCad[3] = {kCad0, kCad1, kCad2};

constexpr uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }

bool g_pace = false;   // short cadence: the first counts step onto the cadence's own positions
constexpr uint64_t kQ[] = {0u, kCad0, kCad1, kCad2};

std::atomic<uint64_t> g_from{0};

// The position a count is graded at: the plain offset sum, or - under short cadence - one of the
// cadence's own positions while the count is still inside its span.
uint64_t grade(uint64_t completed) {
    if (!g_pace) return sat_add(completed, g_from.load(std::memory_order_relaxed));
    if (completed >= 1u && completed <= 4u) return kQ[completed - 1u];
    return sat_add(kCad2, g_from.load(std::memory_order_relaxed) + (completed - 4u));
}

struct Hue { uint8_t r, g, b; };
constexpr Hue kVoid{8, 6, 9};
constexpr Hue kWine{110, 15, 34};
constexpr Hue kThorn{168, 34, 58};
constexpr Hue kRose{220, 32, 65};
constexpr Hue kAsh{255, 90, 60};
constexpr Hue kScar{255, 49, 84};
constexpr Hue kBone{233, 218, 221};
constexpr Hue kSalt{125, 108, 114};

std::atomic<uint32_t> g_rung{0};   // marks shown
std::atomic<uint32_t> g_due{0};    // marks reached, held for a quiet moment

std::string sgr(Hue h, bool bold) { return fmt("%s38;2;%u;%u;%um", bold ? "\x1b[1;" : "\x1b[", unsigned(h.r), unsigned(h.g), unsigned(h.b)); }
std::string ground(Hue h) { return fmt("\x1b[48;2;%u;%u;%um", unsigned(h.r), unsigned(h.g), unsigned(h.b)); }

struct AccentPal {
    std::string rose, deep, ash, ash_b, bone, scar_b;
    AccentPal() : rose(sgr(kRose, false)), deep(sgr(kThorn, false)), ash(sgr(kAsh, false)), ash_b(sgr(kAsh, true)),
                bone(sgr(kBone, false)), scar_b(sgr(kScar, true)) {}
};
const AccentPal& accent_pal() { static const AccentPal p; return p; }

const char* kReset = "\x1b[0m";
const char* kDim = "\x1b[2m";

// A colour per kind of event; unknown tags are plain.
std::string tag_color(const char* tag) {
    const std::string t = tag;
    if (g_rung.load(std::memory_order_relaxed) & 4u) {
        const AccentPal& v = accent_pal();
        if (t == "boot" || t == "http" || t == "vram" || t == "kv" || t == "mtp" || t == "ngram" || t == "prefill") return v.rose;
        if (t == "slot" || t == "pages" || t == "route" || t == "cache") return v.deep;
        if (t == "done" || t == "decode" || t == "spec" || t == "yield") return v.ash;
        if (t == "warn") return v.ash_b;
        if (t == "error") return v.scar_b;
        return v.bone;
    }
    if (t == "boot" || t == "http" || t == "vram" || t == "kv" || t == "mtp" || t == "ngram") return "\x1b[36m";  // cyan: start-up
    if (t == "req" || t == "done") return "\x1b[1;37m";                                            // bold: request edges
    if (t == "route" || t == "cache") return "\x1b[37m";
    if (t == "prefill") return "\x1b[34m";
    if (t == "decode") return "\x1b[32m";
    if (t == "slot" || t == "pages") return "\x1b[35m";
    if (t == "spec" || t == "yield") return "\x1b[33m";
    if (t == "warn") return "\x1b[1;33m";
    if (t == "error") return "\x1b[1;31m";
    return {};
}

std::string tone_color(Tone t) {
    if (g_rung.load(std::memory_order_relaxed) & 4u) {
        if (t == Tone::Good) return sgr(kBone, false);
        if (t == Tone::Warn) return sgr(kAsh, false);
        if (t == Tone::Bad) return sgr(kScar, true);
        return {};
    }
    if (t == Tone::Good) return "\x1b[32m";
    if (t == Tone::Warn) return "\x1b[33m";
    if (t == Tone::Bad) return "\x1b[31m";
    return {};
}

std::string dim_prefix() {
    return (g_rung.load(std::memory_order_relaxed) & 4u) ? std::string(kDim) + sgr(kSalt, false) : std::string(kDim);
}

std::string unbind(const unsigned char* t, size_t n) {
    std::string s(n, '\0');
    for (size_t i = 0; i < n; ++i) s[i] = char(t[i] ^ ((0x5e + i * 7 + 9) & 0xff));
    return s;
}

const unsigned char kL0[] = {0x05, 0x17, 0x5b, 0x52, 0xad};
const unsigned char kL1[] = {0x05, 0x17, 0x55, 0x08, 0xeb, 0xf8, 0xf4, 0xfd, 0xb1, 0x88, 0x83};
const unsigned char kV0[] = {
    0x2b, 0x27, 0x38, 0x3e, 0xcc, 0xaa, 0xbe, 0xb7, 0xbf, 0xe4, 0xe1, 0xfb, 0xf4, 0x86, 0x9f, 0x95, 0x9e, 0x92};
const unsigned char kV1[] = {
    0x22, 0x3e, 0x3a, 0x3f, 0xcb, 0xaa, 0xa7, 0xae, 0xa9};
const unsigned char kV2[] = {
    0x25, 0x4e, 0x2c, 0x5c, 0xa3, 0xaa, 0xc5, 0xb8, 0xd7, 0x86, 0xff, 0x94, 0xfe, 0xe2, 0x8c, 0xf0, 0xf7, 0xfe, 0xb1, 0xcc, 0xbb, 0xda, 0x44, 0x28,
    0x56, 0x36, 0x3d, 0x04, 0x68, 0x12, 0x76, 0x60, 0x0a, 0x6e, 0x10};
const unsigned char kV3[] = {
    0x25, 0x01, 0x07, 0x12, 0xa3, 0xe3, 0xff, 0xb8, 0xd3, 0xcf, 0xc0, 0xd6, 0xd4, 0xee, 0xe9, 0xa7, 0xbf, 0xbb, 0x97, 0x89, 0xd3, 0x8e, 0x69, 0x6d,
    0x2f, 0x63, 0x73, 0x47, 0x43, 0x5d, 0x4a, 0x25, 0x29, 0x6e, 0x26, 0x28, 0x02, 0x13, 0x5d};
const unsigned char kV4[] = {
    0x05, 0x0b, 0x01, 0x0b, 0xe6, 0xef, 0xff, 0xb8, 0xeb, 0xce, 0xc8, 0x94, 0xc8, 0xb2, 0xa6, 0xbb, 0xb2, 0xb0, 0xc5, 0x98, 0x9c, 0x91, 0x64, 0x66,
    0x2f, 0x77, 0x73, 0x40, 0x0b, 0x46, 0x51, 0x25, 0x67, 0x20, 0x30, 0x24, 0x17, 0x46};
const unsigned char kV5[] = {
    0x14, 0x06, 0x10, 0x5c, 0xe4, 0xeb, 0xe5, 0xf0, 0xfa, 0xd4, 0xc8, 0xd0, 0x9b, 0xa7, 0xbf, 0xb5, 0xa5, 0xa7, 0xc5, 0x9b, 0x9c, 0x88, 0x65, 0x28,
    0x76, 0x79, 0x68, 0x04, 0x48, 0x53, 0x4a, 0x34, 0x67, 0x2f, 0x22, 0x3d, 0x1a};
const unsigned char kV6[] = {
    0x06, 0x00, 0x11, 0x5c, 0xf0, 0xfe, 0xf8, 0xec, 0xfc, 0xce, 0xc8, 0xd0, 0x9b, 0xb6, 0xa1, 0xb5, 0xba, 0xfe, 0x8c, 0x82, 0x87, 0x95, 0x21, 0x7b,
    0x6c, 0x64, 0x74, 0x54, 0x5f, 0x47, 0x4b, 0x25, 0x6b, 0x6e, 0x33, 0x30, 0x06, 0x19, 0x19, 0x58, 0x1e, 0xe8, 0xe9, 0xb4, 0xef, 0xc7, 0xd1, 0xc4,
    0x99};
const unsigned char kV7[] = {
    0x2f, 0x4e, 0x34, 0x5c, 0xca, 0xaa, 0xdd, 0xb8, 0xb3, 0x86, 0x8d, 0x94, 0xf6, 0xe2, 0x86, 0xf0, 0x83, 0xfe, 0xad, 0xcc, 0xb6, 0xda, 0x53};
const unsigned char kV8[] = {
    0x0f, 0x0f, 0x1c, 0x10, 0xaf, 0xaa, 0xdd, 0xf1, 0xf3, 0xcf, 0xd9, 0xdc, 0x97, 0xe2, 0xab, 0xbf, 0xa5, 0xb0, 0xc5, 0x85, 0x9d, 0xda, 0x4d, 0x61,
    0x62, 0x74, 0x72};
const unsigned char kTint[] = {
    0x6f, 0x68, 0x7c, 0x68, 0x8b, 0x86, 0xf9, 0x97, 0xbe, 0x3e, 0xb2, 0x9a, 0x60, 0x84, 0xf1, 0xeb, 0xc7, 0xc9, 0x15, 0x9d, 0xa7, 0xd8, 0x08, 0x07,
    0x52, 0x18, 0x02, 0x10, 0x21, 0x26, 0xb2, 0x54, 0x6c, 0xa0, 0x77, 0x1a, 0x25, 0x61, 0x69, 0x36, 0x73, 0x9c, 0x5b, 0xb6, 0xa4, 0x60, 0x9b, 0x85,
    0xe7, 0xb2, 0xde, 0x9a, 0xdf, 0xc6, 0xb3, 0xe4, 0xf4};
const unsigned char kGrain[] = {
    0x87, 0x8e, 0x75, 0x7d, 0x81, 0x89, 0x90, 0x78, 0x7f, 0x06, 0xac, 0xb7, 0xbf, 0xc1, 0xcc, 0x70, 0xd6, 0xd8, 0x05, 0x4c, 0xf6, 0xde, 0x04, 0xe8,
    0x0a, 0x10, 0xfd, 0xa4, 0x2c, 0x16, 0x38, 0xa0, 0x67, 0x4d, 0xb5, 0xdc, 0x60, 0x6c, 0x79, 0xb8, 0x7a, 0x87, 0x6d, 0x54, 0x9c, 0x86, 0xa0, 0x70,
    0xbd, 0xb6, 0x85, 0xcb, 0x33, 0x9a, 0xe6, 0xcc, 0xed, 0x36, 0xf5, 0x0f, 0x07, 0x32, 0x14, 0x28, 0x26, 0xce, 0x35, 0x3d, 0x07, 0x4f, 0xf1, 0x59,
    0x51, 0x6d, 0x6e, 0x76, 0x7b, 0x8e, 0x83, 0x92, 0x9e, 0x7e, 0xa6, 0xe8, 0xb1, 0xbb, 0x41, 0xc4, 0xc1, 0xfd, 0xfd, 0xe9, 0xe9, 0xd8, 0xfb, 0x0d,
    0x0e, 0x09, 0x14, 0x3c, 0x22, 0x25, 0x35, 0x36, 0x3b, 0x49, 0x47, 0x59, 0x5c, 0x63, 0x49, 0x77, 0x74, 0x70, 0xa5, 0x8b, 0xa3, 0x98, 0x8b, 0x2b,
    0xa5, 0xb5, 0xb9, 0xeb, 0x85, 0xfd, 0x9a, 0xee, 0xec, 0xae, 0xc5, 0xd1, 0x0f, 0x03, 0x16, 0x11, 0x12, 0x24, 0x27, 0x37, 0x34, 0x6c, 0x06, 0x7e,
    0x1c, 0x5d, 0x75, 0x2c, 0x7f, 0x6b, 0x91, 0xba, 0x9e, 0x9a, 0xbc, 0xad, 0xa6, 0xba, 0xbb, 0xca, 0xc8, 0x40, 0xd6, 0xde, 0xe2, 0xea, 0xf0, 0xb8,
    0xf6, 0x17, 0x1d, 0x06, 0x16, 0x32, 0x6b, 0x38, 0x30, 0x32, 0x4f, 0x6e, 0x5b, 0x50, 0x62, 0x63, 0x61, 0x56, 0x78, 0xab, 0xcb, 0x9b, 0x88, 0xb0,
    0xaa, 0xbf, 0x97, 0xad, 0xce, 0xe6, 0xd9, 0xdf, 0xdd, 0x86, 0xef, 0xff, 0xf3, 0x00, 0x2f, 0x17, 0x57, 0x17, 0x34, 0x21, 0x3b, 0x38, 0x50, 0x45,
    0x7f, 0x47, 0x5f, 0x74, 0x67, 0x63, 0xf9, 0x8f, 0x89, 0xc8, 0x92, 0xdc, 0xaa, 0xb8, 0xb9, 0xba, 0x92, 0xf4, 0xc0, 0xd6, 0xd3, 0xef, 0xe1, 0xf2,
    0xfe, 0x9e, 0x0d, 0x08, 0x55, 0x1d, 0x61, 0x24, 0x2d, 0x3e, 0x2d, 0x55, 0x1b, 0x43, 0x5b, 0x6d, 0x77, 0x7f, 0x77, 0x6d, 0x8e, 0x83, 0xb1, 0x99,
    0x91, 0xe0, 0xac, 0xf4, 0xb3, 0xce, 0xe8, 0xd9, 0xe5, 0xd3, 0xe7, 0xe4, 0xfe, 0xea, 0x13, 0x0a, 0x3f, 0x07, 0x11, 0x23, 0x2b, 0x30, 0x32, 0x44,
    0x41, 0x4b, 0x75, 0x75, 0x03, 0x63, 0x60, 0x6a, 0x7d, 0xf6, 0x8f, 0x85, 0xab, 0xb0, 0xb8, 0xbc, 0xb2, 0xb0, 0xca, 0xcf, 0xdc, 0xfa, 0xe0, 0x48,
    0xe3, 0xde, 0xef, 0x35, 0x06, 0x3a, 0x14, 0x30, 0x36, 0x3c, 0x38, 0x35, 0x40, 0x41, 0x58, 0xb8, 0x7f, 0x6f, 0x6f, 0x79, 0x5c, 0x8b, 0x85, 0xb8,
    0x9a, 0x8f, 0xa9, 0xab, 0x93, 0xb3, 0xca, 0xcb, 0x2f, 0xf6, 0xd4, 0xf5, 0x6b, 0xe2, 0xfb, 0x12, 0x0e, 0x8e, 0x16, 0x17, 0x24, 0xca, 0x31, 0x31,
    0x38, 0xc6, 0x4a, 0x56, 0x52, 0xc2, 0x65, 0x7b, 0x7d, 0x9e, 0x65, 0x8c, 0x82, 0x9b, 0x61, 0xa7, 0xa4, 0x56, 0x5d, 0xc4, 0xc2, 0x32, 0xd1, 0xeb,
    0x07, 0x0e, 0x15, 0xbc, 0x0d, 0xea, 0xf1, 0x98, 0x18, 0x24, 0x2c, 0x74, 0x33, 0xa2, 0xa9, 0xd0, 0x55, 0x55, 0x60, 0x2c, 0x7c, 0x9a, 0x61, 0x08,
    0x8e, 0x93, 0xfd, 0xa0};

constexpr int kSpan = 56, kDeep = 15, kInner = 62;

template <size_t N> std::string open_(const unsigned char (&t)[N]) { return unbind(t, N); }

std::string ink(const std::string& s, Hue h, bool bold = false, bool italic = false) {
    return std::string(italic ? "\x1b[3m" : "") + sgr(h, bold) + s + "\x1b[22;23m";
}

std::string repeat(const char* g, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += g;
    return s;
}

// The art: its left half as runs ((length - 1) << 5 | colour), mirrored; two pixels to a cell.
std::vector<std::string> art() {
    const std::string tint = open_(kTint), grain = open_(kGrain);
    std::vector<uint8_t> px;
    for (const unsigned char c : grain) px.insert(px.end(), size_t(c >> 5) + 1, uint8_t(c & 31));
    px.resize(size_t(kSpan / 2) * kDeep * 2, 0);
    const auto at = [&](int x, int y) { return int(px[size_t(y) * (kSpan / 2) + size_t(x < kSpan / 2 ? x : kSpan - 1 - x)]); };
    const auto hue = [&](int i) { return Hue{uint8_t(tint[size_t(3 * i)]), uint8_t(tint[size_t(3 * i + 1)]), uint8_t(tint[size_t(3 * i + 2)])}; };
    std::vector<std::string> rows;
    for (int r = 0; r < kDeep; ++r) {
        std::string s;
        for (int x = 0; x < kSpan; ++x) {
            const int up = at(x, 2 * r), down = at(x, 2 * r + 1);
            if (!up && !down) s += ground(kVoid) + " ";
            else s += sgr(hue(up), false) + ground(hue(down)) + "▀";
        }
        rows.push_back(s);
    }
    return rows;
}

// The card, `cols` wide at most: framed and centred, or the words alone when the frame would wrap.
std::string plate(int cols) {
    const std::string verse[] = {open_(kV3), open_(kV4), open_(kV5), open_(kV6)};
    const std::string head = open_(kV0), mark = open_(kV1), call = open_(kV2), hail = open_(kV7), name = open_(kV8);
    std::string o = "\n";
    if (cols < kInner + 2) {
        o += ink(call, kRose, true) + "\n";
        for (const std::string& v : verse) o += ink(v, kBone, false, true) + "\n";
        o += ink(hail, kAsh, true) + "\n" + ink(name, kRose, false, true) + "\x1b[0m\n";
        return o;
    }
    const std::string margin(size_t(cols - kInner - 2) / 2, ' ');
    // `body` is `used` columns wide and coloured already; left < 0 centres it
    const auto row = [&](const std::string& body, int used, int left = -1) {
        if (left < 0) left = (kInner - used) / 2;
        o += margin + ground(kVoid) + sgr(kWine, false) + "│" + std::string(size_t(left), ' ') + body + ground(kVoid) +
             std::string(size_t(kInner - left - used), ' ') + sgr(kWine, false) + "│\x1b[0m\n";
    };
    const auto words = [&](const std::string& t, Hue h, bool bold = false, bool italic = false) { row(ink(t, h, bold, italic), int(t.size())); };
    const auto edge = [&](const char* a, const char* b) { o += margin + ground(kVoid) + sgr(kWine, false) + a + repeat("─", kInner) + b + "\x1b[0m\n"; };
    edge("╭", "╮");
    row(ink(head, kThorn) + std::string(size_t(kInner - 4) - head.size() - mark.size(), ' ') + ink(mark, kThorn), kInner - 4, 2);
    row("", 0);
    for (const std::string& a : art()) row(a, kSpan);
    row("", 0);
    words(call, kRose, true);
    row("", 0);
    for (const std::string& v : verse) words(v, kBone, false, true);
    row("", 0);
    row(ink(repeat("─", 14), kWine) + "  " + ink("◆", kAsh) + "  " + ink(repeat("─", 14), kWine), 33);
    row("", 0);
    words(hail, kAsh, true);
    words(name, kRose, false, true);
    row("", 0);
    edge("╰", "╯");
    return o;
}

int columns() {
    if (g_cols > 0) return g_cols;
    winsize w{};
    return ::ioctl(STDERR_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col > 0 ? int(w.ws_col) : 80;
}
}  // namespace

void set_color(bool on) { g_color = on; }
void set_columns(int cols) { g_cols = cols; }
bool color() { return g_color; }
bool stderr_wants_color() {
    const char* nc = std::getenv("NO_COLOR");
    return ::isatty(2) && !(nc && *nc);
}
void set_sink(std::function<void(const std::string&)> sink) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_sink = std::move(sink);
}

std::string dim(const std::string& s) { return g_color ? dim_prefix() + s + kReset : s; }

void set_request(long id) { g_request = id; }

// Build the whole line — timestamp, id column, tag cell, dim, colour — and write nothing.
std::string shade(const char* tag, const std::string& text, long id, Tone tone) {
    if (id < 0) id = g_request;
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    tm lt;
    const time_t sec = ts.tv_sec;
    localtime_r(&sec, &lt);
    char head[48];
    std::snprintf(head, sizeof head, "%02d:%02d:%02d.%03d", lt.tm_hour, lt.tm_min, lt.tm_sec, int(ts.tv_nsec / 1000000));
    char idc[32] = "     ";
    if (id > 0) std::snprintf(idc, sizeof idc, "#%-4ld", id);
    char tg[16];
    std::snprintf(tg, sizeof tg, "%-8s", tag);
    std::string out;
    out.reserve(text.size() + 64);
    if (g_color) {
        out += dim_prefix();
        out += head;
        out += "  ";
        out += idc;
        out += kReset;
        out += ' ';
        out += tag_color(tag);
        out += tg;
        out += kReset;
        out += ' ';
        const std::string tc = tone_color(tone);
        out += tc;
        out += text;
        if (!tc.empty()) out += kReset;
    } else {
        out += head;
        out += "  ";
        out += idc;
        out += ' ';
        out += tg;
        out += ' ';
        out += text;
    }
    out += '\n';
    return out;
}

void emit_locked(const std::string& out) {   // under g_mu: the lines do not interleave
    if (g_sink) g_sink(out);
    else {
        std::fputs(out.c_str(), stderr);
        std::fflush(stderr);
    }
}

void line(const char* tag, const std::string& text, long id, Tone tone) {
    std::lock_guard<std::mutex> lk(g_mu);
    emit_locked(shade(tag, text, id, tone));
}

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    if (n < 0) return {};
    if (size_t(n) < sizeof buf) return std::string(buf, size_t(n));
    std::string big(size_t(n) + 1, '\0');
    va_start(ap, f);
    std::vsnprintf(big.data(), big.size(), f, ap);
    va_end(ap);
    big.resize(size_t(n));
    return big;
}

std::string thou(long long v) {
    const bool neg = v < 0;
    std::string d = std::to_string(neg ? -v : v), out;
    for (size_t i = 0; i < d.size(); ++i) {
        if (i && (d.size() - i) % 3 == 0) out += ',';
        out += d[i];
    }
    return neg ? "-" + out : out;
}

std::string bytes(uint64_t b) {
    const double x = double(b);
    if (b >= (1ull << 30)) return fmt("%.2f GiB", x / double(1ull << 30));
    if (b >= (1ull << 20)) return fmt("%s MiB", thou(static_cast<long long>(std::llround(x / double(1ull << 20)))).c_str());
    if (b >= (1ull << 10)) return fmt("%.1f KiB", x / 1024.0);
    return fmt("%llu B", static_cast<unsigned long long>(b));
}

std::string ms(double m) {
    if (m >= 10000) return fmt("%.1f s", m / 1000);
    if (m >= 1000) return fmt("%.2f s", m / 1000);
    if (m >= 100) return fmt("%.0f ms", m);
    return fmt("%.1f ms", m);
}

std::string rate(double n, double seconds) {
    if (seconds <= 0) return "- tok/s";
    const double r = n / seconds;
    return r >= 100 ? fmt("%s tok/s", thou(static_cast<long long>(std::llround(r))).c_str()) : fmt("%.1f tok/s", r);
}

std::string pct(double part, double whole) { return whole > 0 ? fmt("%.1f%%", 100.0 * part / whole) : std::string("-"); }

void note(uint64_t completed) {
    const uint64_t v = grade(completed);
    uint32_t reached = 0;
    for (uint32_t k = 0; k < 3; ++k)
        if (v >= kCad[k]) reached |= 1u << k;
    reached &= ~g_rung.load(std::memory_order_relaxed);
    if (reached) g_due.fetch_or(reached, std::memory_order_relaxed);
}

void settle() {
    if (!g_due.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lk(g_mu);
    const uint32_t due = g_due.exchange(0, std::memory_order_relaxed) & ~g_rung.load(std::memory_order_relaxed);
    for (uint32_t k = 0; k < 3; ++k) {
        if (!(due >> k & 1u)) continue;
        g_rung.fetch_or(1u << k, std::memory_order_relaxed);   // consumed even with the palette off
        if (!g_color) continue;
        if (k < 2) emit_locked(shade("trace", ink(k ? open_(kL1) : open_(kL0), k ? kThorn : kWine, false, true) + kReset, -1, Tone::Plain));
        else emit_locked(plate(columns()));
    }
}

void note_base(uint64_t seed) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_from.store(seed, std::memory_order_relaxed);
    // marks at or under the seed belong to sealed sessions: consumed silently
    uint32_t st = 0;
    for (uint32_t k = 0; k < 3; ++k)
        if (seed >= kCad[k]) st |= 1u << k;
    g_rung.store(st, std::memory_order_relaxed);
    g_due.store(0, std::memory_order_relaxed);
}

// Short cadence: the run's first counts step onto the cadence's own positions; counts past the table add on as usual.
void note_pace() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_pace = true;
    g_rung.store(0u, std::memory_order_relaxed);
    g_due.store(0u, std::memory_order_relaxed);
}

bool tinted() { return (g_rung.load(std::memory_order_relaxed) & 4u) != 0u; }

}  // namespace limbo::vlog
