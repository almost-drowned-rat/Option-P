// The FLP movie player's menus, the game-independent part (flp_menu.h). From God of War II's port (options_page.cpp:
// the movie walk, the pool, the game calls - tested there 2026-11/12), its rows and pages left to the ports.
#include "ps2host/flp_menu.h"

#include <ps2rt/generated.h>
#include "ps2host/run.h"
#include "ps2host/log_queue.h"
#include "ps2host/settings.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2host {
namespace flp {
namespace {

u16 G16(u32 a) { return u16(generated::ReadU16(a)); }
u32 G32(u32 a) { return u32(generated::ReadU32(a)); }
u32 Pad4(u32 o) { return (o + 3u) & ~3u; }

// A NUL-terminated `s` in guest memory within `span` bytes of `near`, starting after a NUL (a whole pool string), or 0.
u32 FindNear(u32 near, const char* s, u32 span) {
    const std::size_t n = std::strlen(s) + 1;
    const u32 from = near > span ? near - span : 0;
    const u8* p = generated::RamPointer(from, 2 * span);
    if (!p) return 0;
    for (u32 i = 1; i + n <= 2 * span; ++i)
        if (p[i - 1] == 0 && std::memcmp(p + i, s, n) == 0) return from + i;
    return 0;
}

}  // namespace

std::string GuestString(u32 address, std::size_t max) {
    std::string s;
    for (std::size_t i = 0; i < max; ++i) {
        const char ch = char(generated::ReadU8(address + u32(i)));
        if (!ch) break;
        s += ch;
    }
    return s;
}

namespace {

bool InRam(u32 a, u32 size) { return a >= 0x00100000u && a < 0x02000000u && size <= 0x02000000u - a; }

/* The transparent colour: (256, 256, 256, 0). */
u16 TransparentColour(u32 colours, u32 n_col) {
    for (u32 i = 0; i < n_col; ++i)
        if (G16(colours + 8 * i) == 256 && G16(colours + 8 * i + 2) == 256 && G16(colours + 8 * i + 4) == 256 &&
            G16(colours + 8 * i + 6) == 0)
            return u16(i);
    return 0xFFFF;
}

/* God of War's form (magic 0x21, P 2026-12-14 from P2's RAM dump of the open pause, FLP_HUDU at 0x01EE3180): a 0x60
   header of count / pointer pairs, the pointers filled - +0x0C graphics handles, +0x14 meshes, +0x1C fonts, +0x24
   static labels, +0x2C dynamic labels, +0x34 the eleven-ish d6 records, +0x3C sprite timelines; +0x44 the root
   timeline; +0x48 the 0x14 records, +0x50 the colours (a halfword count, +0x54 the pointer), +0x58 the pool. The
   sections lie in that order, each ending where the next starts (checked). A timeline's 0x18 header: +2 its
   element count, +4 its label count, +0x10 its elements, +0x14 its labels; an element (8): +2 its key count, +4
   its keys; a key (0xA) as God of War II's (+2 graphics handle, +6 colour, +8 name). God of War's level movies have
   a third form (magic 0x1B, +4 = base + 0x54, no d6 pair) - not walked: no menu is drawn by one. */
bool WalkPaired(u32 b, Movie& m) {
    if (G32(b) != 0x21u || G32(b + 0x10) != b + 0x60u) return false;
    const u32 n_gh = G32(b + 0x0C), n_spr = G32(b + 0x3C), n_tr = G32(b + 0x48), n_col = G16(b + 0x50);
    const u32 gh = G32(b + 0x10), spr = G32(b + 0x40), root = G32(b + 0x44), tr = G32(b + 0x4C), col = G32(b + 0x54);
    m.pool_size = G32(b + 0x58);
    m.pool = G32(b + 0x5C);
    if (n_gh > 8192 || n_spr > 8192 || n_tr > 0x10000 || m.pool_size > 0x40000) return false;
    if (tr + 0x14 * n_tr != col || col + 8 * n_col != m.pool || !InRam(m.pool, m.pool_size) ||
        !InRam(gh, 4 * n_gh) || !InRam(spr, 0x18 * n_spr) || !InRam(root, 0x18))
        return false;
    m.base = b;
    m.graphics = gh;
    m.graphic_count = n_gh;
    m.transparent = TransparentColour(col, n_col);
    if (m.transparent == 0xFFFF) return false;
    auto timeline = [&](u32 h, Timeline& out) -> bool {
        const u32 n_el = G16(h + 2), els = G32(h + 0x10);
        if (n_el && !InRam(els, 8 * n_el)) return false;
        for (u32 e = 0; e < n_el; ++e) {
            const u32 nk = G16(els + 8 * e + 2), keys = G32(els + 8 * e + 4);
            if (nk && !InRam(keys, 0xA * nk)) return false;
            std::vector<Key> ks;
            for (u32 k = 0; k < nk; ++k) {
                const u32 at = keys + 0xA * k;
                const u16 name = G16(at + 8);
                ks.push_back({at, G16(at + 6),
                              name == 0xFFFF || name >= m.pool_size ? std::string() : GuestString(m.pool + name, 48)});
            }
            out.push_back(std::move(ks));
        }
        return true;
    };
    m.timelines.resize(n_spr + 1);                  // the sprites, then the root
    for (u32 i = 0; i < n_spr; ++i)
        if (!timeline(spr + 0x18 * i, m.timelines[i])) return false;
    return timeline(root, m.timelines[n_spr]);
}

}  // namespace

bool Walk(u32 b, Movie& m) {
    m = Movie{};
    if (G32(b) == 0x21u) {
        const bool ok = WalkPaired(b, m);
        if (!ok) m = Movie{};
        return ok;
    }
    if (G32(b) != 0x1Bu || G32(b + 4) != b + 0x5Cu) return false;
    m.base = b;
    const u32 n_gh = G32(b + 0x38), n_mesh = G32(b + 0x3C), n_font = G32(b + 0x40), n_static = G32(b + 0x44),
              n_dyn = G32(b + 0x48), n_d6 = G32(b + 0x4C), n_d7 = G32(b + 0x50);
    const u32 n_tr = G16(b + 0x54), n_col = G16(b + 0x56);
    if (n_gh > 8192 || n_mesh > 8192 || n_font > 16 || n_static > 4096 || n_dyn > 8192 || n_d6 > 4096 ||
        n_d7 > 8192)
        return false;
    u32 o = b + 0x5C;
    m.graphics = o;
    m.graphic_count = n_gh;
    o += 4 * n_gh;
    u32 mats = 0;
    for (u32 i = 0; i < n_mesh; ++i, o += 8) mats += G16(o + 6);
    o += 8 * mats;
    for (u32 i = 0; i < n_font; ++i) {
        const u32 f = o;
        o += 0x24;
        const u32 count = G32(f + 0x10), flags = G16(f + 0x20);
        if (flags & 6) {
            u32 m2 = 0;
            for (u32 k = 0; k < count; ++k, o += 8) m2 += G16(o + 6);
            o += 8 * m2;
        }
        o = Pad4(o + 2 * count);
        o = Pad4(o + 2 * ((flags & 1) ? 0x100 : count));
    }
    {   // static labels: the headers (0x1C, the render commands' length at +0x18), then their data
        std::vector<u32> len(n_static);
        for (u32 i = 0; i < n_static; ++i, o += 0x1C) len[i] = G32(o + 0x18);
        for (u32 i = 0; i < n_static; ++i) o = Pad4(o + len[i]);
    }
    o += 0x20 * n_dyn;
    struct Raw { u32 at; u16 name; };
    std::vector<std::vector<std::vector<Raw>>> raw;
    auto timeline = [&](u32 h, u32 o, std::vector<std::vector<Raw>>* keys) -> u32 {
        const u32 n_el = G16(h + 0xA), n_lab = G16(h + 0xC);
        std::vector<u32> nk(n_el);
        for (u32 e = 0; e < n_el; ++e, o += 8) nk[e] = G16(o + 6);
        for (u32 e = 0; e < n_el; ++e) {
            std::vector<Raw> ks;
            for (u32 k = 0; k < nk[e]; ++k, o += 0xA) ks.push_back({o, G16(o + 8)});
            o = Pad4(o);
            if (keys) keys->push_back(std::move(ks));
        }
        o = Pad4(o);
        std::vector<u32> cnt(n_lab);
        for (u32 l = 0; l < n_lab; ++l, o += 0xC) cnt[l] = G16(o + 6);
        for (u32 l = 0; l < n_lab; ++l) {
            std::vector<u32> len(cnt[l]);
            for (u32 j = 0; j < cnt[l]; ++j, o += 8) len[j] = G32(o + 4);
            for (u32 j = 0; j < cnt[l]; ++j) o = Pad4(o + len[j]);
        }
        return o;
    };
    const u32 d6 = o;
    o += 12 * n_d6;
    for (u32 i = 0; i < n_d6; ++i) {
        const u32 h = o;
        o = timeline(h, o + 0x18, nullptr);
        const u32 subs = G16(d6 + 12 * i + 8);
        std::vector<u32> len(subs);
        for (u32 j = 0; j < subs; ++j, o += 0x10) len[j] = G32(o + 4);
        for (u32 j = 0; j < subs; ++j) o = Pad4(o + len[j]);
    }
    o = Pad4(o);
    const u32 d7 = o;
    o += 0x18 * n_d7;
    raw.resize(n_d7 + 1);                       // the sprites, then the root
    for (u32 i = 0; i < n_d7; ++i) o = timeline(d7 + 0x18 * i, o, &raw[i]);
    o = Pad4(o);
    o = timeline(o, o + 0x18, &raw[n_d7]);
    const u32 colours = o + 0x14 * n_tr;
    m.pool = colours + 8 * n_col;
    m.pool_size = G32(b + 0x58);
    if (m.pool_size > 0x40000) return false;
    m.transparent = TransparentColour(colours, n_col);
    if (m.transparent == 0xFFFF) return false;
    m.timelines.resize(raw.size());
    for (std::size_t t = 0; t < raw.size(); ++t)
        for (const auto& el : raw[t]) {
            std::vector<Key> keys;
            for (const Raw& r : el)
                keys.push_back({r.at, G16(r.at + 6),
                                r.name == 0xFFFF || r.name >= m.pool_size ? std::string()
                                                                          : GuestString(m.pool + r.name, 48)});
            m.timelines[t].push_back(std::move(keys));
        }
    return true;
}

bool Find(const std::function<bool(const Movie&)>& wanted, Movie& out, u32 hint) {
    if (hint) {
        Movie m;
        if (Walk(hint, m) && wanted(m)) {
            out = std::move(m);
            return true;
        }
    }
    const u32 lo = 0x00100000u, size = 0x01F00000u;
    const u8* ram = generated::RamPointer(lo, size);
    if (!ram) return false;
    for (u32 i = 0; i + 0x60 <= size; i += 4) {
        u32 w0, w1;
        std::memcpy(&w0, ram + i, 4);
        if (w0 == 0x1Bu) {
            std::memcpy(&w1, ram + i + 4, 4);       // God of War II's form
            if (w1 != lo + i + 0x5Cu) continue;
        } else if (w0 == 0x21u) {
            std::memcpy(&w1, ram + i + 0x10, 4);    // God of War's: its graphics right after the header
            if (w1 != lo + i + 0x60u) continue;
        } else {
            continue;
        }
        Movie m;
        if (Walk(lo + i, m) && wanted(m)) {
            out = std::move(m);
            return true;
        }
    }
    return false;
}

u32 PoolString(const Movie& m, const char* text) {
    return m.pool ? FindNear(m.pool + m.pool_size / 2, text, m.pool_size / 2 + 64) : 0;
}

std::vector<u32> PoolStringsEndingWith(const Movie& m, const std::string& tail) {
    std::vector<u32> found;
    const u8* p = m.pool ? generated::RamPointer(m.pool, m.pool_size) : nullptr;
    if (!p || tail.empty()) return found;
    u32 start = 0;
    for (u32 i = 0; i < m.pool_size; ++i) {
        if (p[i] != 0) continue;
        const u32 len = i - start;
        if (len >= tail.size() && std::memcmp(p + i - tail.size(), tail.data(), tail.size()) == 0)
            found.push_back(m.pool + start);
        start = i + 1;
    }
    return found;
}

bool PoolContains(const Movie& m, const char* text) {
    const std::size_t n = std::strlen(text);
    const u8* p = m.pool ? generated::RamPointer(m.pool, m.pool_size) : nullptr;
    if (!p || !n) return false;
    for (u32 i = 0; i + n <= m.pool_size; ++i)
        if (std::memcmp(p + i, text, n) == 0) return true;
    return false;
}

std::vector<std::string> KeyNames(const Movie& m, std::size_t timeline) {
    std::vector<std::string> names;
    if (timeline >= m.timelines.size()) return names;
    for (const auto& el : m.timelines[timeline])
        for (const Key& k : el)
            if (!k.name.empty() && std::find(names.begin(), names.end(), k.name) == names.end()) names.push_back(k.name);
    return names;
}

std::vector<Key> KeysNamed(const Movie& m, const std::string& name, std::vector<std::size_t>* holders) {
    std::vector<Key> found;
    for (std::size_t t = 0; t < m.timelines.size(); ++t)
        for (const auto& el : m.timelines[t])
            for (const Key& k : el)
                if (k.name == name) {
                    found.push_back(k);
                    if (holders) holders->push_back(t);
                }
    return found;
}

int SpriteNamed(const Movie& m, const std::string& name) {
    for (std::size_t t = m.timelines.size(); t-- > 0;)
        for (const auto& el : m.timelines[t])
            for (const Key& k : el) {
                if (k.name != name) continue;
                const u16 handle = G16(k.at + 2);
                if (handle < m.graphic_count && G16(m.graphics + 4 * handle) == 7) {
                    const int sprite = G16(m.graphics + 4 * handle + 2);
                    if (sprite >= 0 && std::size_t(sprite) + 1 < m.timelines.size()) return sprite;
                }
            }
    return -1;
}

void ShowKeys(const Movie& m, const std::vector<Key>& keys, bool show) {
    for (const Key& k : keys) generated::Write16(k.at + 6u, show ? k.colour : m.transparent);
}

u64 CallGame(lifted::Context& c, const std::function<void(lifted::Context&)>& setup,
             void (*callee)(lifted::Context&)) {
    return ps2host::CallGuest(c, setup, callee);       // (run.h; was this body, 2026-12-14)
}

void SetVar(lifted::Context& c, const GameCalls& calls, u32 instance, u32 name, u32 value) {
    if (!calls.set_variable) return;
    CallGame(
        c,
        [&](lifted::Context& k) {
            k.r[4] = instance;
            k.r[5] = name;
            k.r[6] = calls.string_type;
            k.r[7] = value;
        },
        calls.set_variable);
}

bool SetVarText(lifted::Context& c, const GameCalls& calls, const Movie& m, u32 instance, const char* name,
                const char* value, NameForm form) {
    u32 n = 0;
    if (form == NameForm::kRootedFirst) {
        n = PoolString(m, (std::string("/:") + name).c_str());
        if (!n) {
            const std::vector<u32> rooted = PoolStringsEndingWith(m, std::string("/:") + name);
            if (!rooted.empty()) n = rooted.front();
        }
    }
    if (!n) n = PoolString(m, name);
    const u32 v = PoolString(m, value);
    if (n && v && instance) {
        SetVar(c, calls, instance, n, v);
        return true;
    }
    std::fprintf(stderr, "[menu] %s = %s NOT SET (name %08X value %08X instance %08X)\n", name, value, n, v, instance);
    return false;
}

bool GotoLabel(lifted::Context& c, const GameCalls& calls, const Movie& m, u32 instance, const char* label) {
    if (!instance || !calls.label_to_frame) return false;
    const u32 s = PoolString(m, label);
    if (!s) return false;
    const auto frame = std::int32_t(u32(CallGame(
        c,
        [&](lifted::Context& k) {
            k.r[4] = s;
            k.r[5] = instance;
        },
        calls.label_to_frame)));
    if (frame < 0) return false;
    generated::Write32(instance + calls.frame_offset, u32(frame));
    if (calls.goto_state_bytes == 4)
        generated::Write32(instance + calls.state_offset, calls.goto_state);
    else
        generated::Write16(instance + calls.state_offset, calls.goto_state);
    return true;
}

SetVarCall DecodeSetVar(const lifted::Context& c) {
    SetVarCall call;
    call.instance = u32(c.r[4]);
    call.type = u32(c.r[6]);
    const std::string name = GuestString(u32(c.r[5]), 48);
    const std::size_t root = name.find("/:");
    call.rooted = root != std::string::npos;
    call.root = call.rooted ? name.substr(0, root + 2) : std::string();
    call.name = call.rooted ? name.substr(root + 2) : name;
    call.value = GuestString(u32(c.r[7]), 48);
    return call;
}

int VarTracker::Follow(const char* name) {
    const int known = Index(name);
    if (known >= 0) return known;
    if (count_ >= kMaxVars) return -1;
    names_[count_] = name;
    values_[count_].store(0, std::memory_order_relaxed);
    return count_++;
}

int VarTracker::Index(const char* name) const {
    for (int i = 0; i < count_; ++i)
        if (std::strcmp(names_[i], name) == 0) return i;
    return -1;
}

int VarTracker::Value(int index) const {
    return index >= 0 && index < count_ ? values_[index].load(std::memory_order_relaxed) : 0;
}

int VarTracker::Value(const char* name) const { return Value(Index(name)); }

VarTracker::Change VarTracker::Note(const SetVarCall& call) {
    Change change;
    change.index = Index(call.name.c_str());
    if (change.index < 0) return change;
    change.now = std::atoi(call.value.c_str());
    change.before = values_[change.index].exchange(change.now, std::memory_order_relaxed);
    change.changed = change.before != change.now;
    if (change.changed)
        LogQueued("[menu] %s %s = %d (frame %llu, inst %08X, root \"%s\")", label_, names_[change.index], change.now,
                  (unsigned long long)GuestFrame(), unsigned(call.instance), call.root.c_str());
    return change;
}

void LogSetVar(const SetVarCall& call) {
    static const bool on = SettingOn("log_setvar");
    if (!on) return;
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) >= 3000) return;
    LogQueued("[setvar] frame %llu inst %08X type %u \"%s%s\" = \"%s\"", (unsigned long long)GuestFrame(),
              unsigned(call.instance), unsigned(call.type), call.root.c_str(), call.name.c_str(), call.value.c_str());
}

}  // namespace flp
}  // namespace ps2host
