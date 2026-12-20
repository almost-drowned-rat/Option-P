/*
 * EXIT GAME as an extra row under a game's title menu (an Option P port rule: ZOE's and God of War II's ports both
 * add it - consolidation C.4 / Z5): our cursor over the game's rows plus ours, the game's cursor following it on its
 * own rows, a confirm there passed to the game, on EXIT GAME a quit - at once (ZOE) or after a Yes / No question
 * whose No is chosen first (God of War II). The state only: the port reads its pad, draws the rows in the game's
 * look (menu_draw.h), moves the game's cursor, plays the game's sounds and quits (ps2host::QuitGame) as each step
 * says.
 */

#ifndef PS2HOST_MENU_EXIT_H
#define PS2HOST_MENU_EXIT_H

namespace ps2host::menu {

class ExitRow {
public:
    /* `game_rows` the game's own (ZOE 3, God of War II 4), `ask` the Yes / No question before quitting. Rows count
       from 0 here, EXIT GAME the last (game_rows); a port numbering its rows otherwise adds its base. */
    ExitRow(int game_rows, bool ask) : rows_(game_rows), ask_(ask) {}

    enum class Input { kUp, kDown, kConfirm, kBack };
    enum class Step {
        kNone,        // nothing to do (a Back on the rows: the game's own title has no way back)
        kMoved,       // the cursor moved: on a game row (picked() < game_rows) the game's cursor follows
        kToGame,      // confirm on a game row: pass it to the game, on row picked()
        kAsk,         // the question opened (its No chosen)
        kAnswer,      // the question's choice moved (yes() says which)
        kQuit,        // EXIT GAME confirmed: quit
        kClosed,      // the question closed without quitting (No, or Back)
    };
    Step Press(Input input);

    /* Where our cursor starts: the game's row as it is (clamped to its rows). */
    void Start(int game_row);
    int picked() const { return picked_; }
    bool on_exit() const { return picked_ == rows_; }
    bool asking() const { return asking_; }
    bool yes() const { return yes_; }

private:
    int rows_;
    bool ask_;
    int picked_ = 0;
    bool asking_ = false;
    bool yes_ = false;
};

}  // namespace ps2host::menu

#endif
