/*
 * EXIT GAME under a game's title menu (menu_exit.h).
 */

#include "ps2host/menu_exit.h"

#include <algorithm>

namespace ps2host::menu {

void ExitRow::Start(int game_row) {
    picked_ = std::clamp(game_row, 0, std::max(0, rows_ - 1));
    asking_ = false;
    yes_ = false;
}

ExitRow::Step ExitRow::Press(Input input) {
    if (asking_) {
        switch (input) {
            case Input::kUp:
            case Input::kDown:
                yes_ = !yes_;
                return Step::kAnswer;
            case Input::kConfirm:
                asking_ = false;
                return yes_ ? Step::kQuit : Step::kClosed;
            case Input::kBack:
                asking_ = false;
                return Step::kClosed;
        }
        return Step::kNone;
    }
    const int total = rows_ + 1;           // the game's rows, then EXIT GAME; both ways round
    switch (input) {
        case Input::kUp:
            picked_ = (picked_ + total - 1) % total;
            return Step::kMoved;
        case Input::kDown:
            picked_ = (picked_ + 1) % total;
            return Step::kMoved;
        case Input::kConfirm:
            if (!on_exit()) return Step::kToGame;
            if (!ask_) return Step::kQuit;
            asking_ = true;
            yes_ = false;                  // No first: a slip of the thumb quits nothing
            return Step::kAsk;
        case Input::kBack:
            return Step::kNone;
    }
    return Step::kNone;
}

}  // namespace ps2host::menu
