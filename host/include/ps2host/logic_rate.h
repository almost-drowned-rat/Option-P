/*
 * The logic rate: a PAL game's 50-Hz logic run at 60 (or 120) per second on Option P's NTSC blanks.
 *
 * A PAL game counts its logic in 50ths of a second (dt = blanks / 50). Option P's guest blanks are 59.94 Hz, so
 * unchanged it runs 20 % fast. The fix is the NTSC game's values at a list of sites: code immediates the lifted code
 * reads at run time (game.json "immediates", lifted::Immediate(k, original)) and data words written once at start.
 * God of War II (28 immediates, 3 words) and God of War (30 immediates, 4 words) found theirs by a static compare
 * with the US executable; the sites are the port's, the rate maths and the settings are here.
 *
 * Settings (all ports): logic_hz = 60 (default) | 120 | 50 (the PAL values, for comparing);
 * logic_keep_pal = <hex mask>: the immediates whose bit is set keep their PAL value (to find a site by halves -
 * God of War II's red souls, 12-10); logic_keep_pal_data = 1: the data words keep theirs.
 * 120 needs 120-Hz guest blanks: Apply sets the guest rate to 119.88 unless guest_hz / PS2HOST_GUEST_HZ is given.
 *
 * A site is a quantity of the rate and the part of it the instruction carries:
 *   Rate      hz + fraction (50 -> 60; 50.11 -> 60.11)      Recip    1 / hz            RecipSq  1 / hz^2
 *   Timer0    Timer0 ticks a blank / 100 as NTSC games keep it: 96.1 at 60, scaled by 60 / hz (48.05 at 120).
 *             Not 576000 / 59.94 / 100 = 96.096: both God of War games carry the US's rounded 96.1.
 *   Part      Int (addiu: the value as an integer), Hi (lui: the float's upper half, as the register holds it),
 *             Lo (ori: its lower 16 bits).
 * Where a game's NTSC value is not the maths (God of War's 1/3600 low half 0xA2B5, the US's, against 0xA2B4) or a
 * half stays as it is at one rate, the site gives its values per rate (Values); Keep() keeps the original at every
 * rate (a 50 that is not a rate: God of War II's 0x21B084).
 */

#ifndef PS2HOST_LOGIC_RATE_H
#define PS2HOST_LOGIC_RATE_H

#include <cstdint>
#include <vector>

namespace ps2host::logic_rate {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/* "The instruction's own value" (lifted::ResetImmediate). */
constexpr u64 kKeep = ~0ull;

enum class Quantity : std::uint8_t { Rate, Recip, RecipSq, Timer0, Fixed, Keep };
enum class Part : std::uint8_t { Int, Hi, Lo };

struct Site {
    Quantity quantity;
    Part part;
    double fraction;   // Rate only: the PAL value's part past 50 (50.11 -> 0.11)
    u64 at60;          // Fixed only: the value at 60 / at 120 (kKeep: the original)
    u64 at120;
    const char* what;  // for the log and the reader: "0x186CC4 addiu 50"
};

constexpr Site RateInt(const char* what) { return {Quantity::Rate, Part::Int, 0.0, 0, 0, what}; }
constexpr Site RateHi(const char* what, double fraction = 0.0) { return {Quantity::Rate, Part::Hi, fraction, 0, 0, what}; }
constexpr Site RateLo(const char* what, double fraction) { return {Quantity::Rate, Part::Lo, fraction, 0, 0, what}; }
constexpr Site RecipHi(const char* what) { return {Quantity::Recip, Part::Hi, 0.0, 0, 0, what}; }
constexpr Site RecipLo(const char* what) { return {Quantity::Recip, Part::Lo, 0.0, 0, 0, what}; }
constexpr Site RecipSqHi(const char* what) { return {Quantity::RecipSq, Part::Hi, 0.0, 0, 0, what}; }
constexpr Site RecipSqLo(const char* what) { return {Quantity::RecipSq, Part::Lo, 0.0, 0, 0, what}; }
constexpr Site Timer0Hi(const char* what) { return {Quantity::Timer0, Part::Hi, 0.0, 0, 0, what}; }
constexpr Site Timer0Lo(const char* what) { return {Quantity::Timer0, Part::Lo, 0.0, 0, 0, what}; }
constexpr Site Values(u64 at60, u64 at120, const char* what) { return {Quantity::Fixed, Part::Int, 0.0, at60, at120, what}; }
constexpr Site Keep(const char* what) { return {Quantity::Keep, Part::Int, 0.0, kKeep, kKeep, what}; }

/* A data word written at start (once; the game rewrites some every picture, the first picture needs them right). */
enum class Word : std::uint8_t { Rate, Recip };   // the rate as an integer (fps), 1 / hz as a float
struct DataWord {
    u32 address;
    Word kind;
};

struct Spec {
    const Site* sites;          // in game.json "immediates" order: site k is immediate k
    int site_count;
    const DataWord* words;
    int word_count;
};

/* The rate from the settings: 50, 60 or 120 (anything else: 60). */
int Hz();

/* One site's value at `hz` (60 or 120); kKeep at 50 and for kept sites. */
u64 SiteValue(const Site& site, int hz);

/* What Apply does, without doing it (the tests, and a port's log). */
struct Plan {
    int hz = 60;
    std::vector<u64> immediates;                       // one a site: the value, or kKeep
    std::vector<std::pair<u32, u32>> words;            // address, value
};
Plan MakePlan(const Spec& spec, int hz, u64 keep_pal_mask, bool keep_pal_data);

/* At the game's main routine, before it runs (the executable in memory, the settings read): the immediates, the
   virtual timer's fine reads, the guest rate at 120, the data words, the performance overlay's picture rate, and a
   "logic rate" note. Returns the rate. */
int Apply(const Spec& spec);

}  // namespace ps2host::logic_rate

#endif
