# Scripted runs

Each `.args` file is a set of port options that drives the game to a known
point. With `--virtual-time` the run is the same on any machine, under any
load: the same presses land on the same frames and the pictures come out
byte-identical - a regression test, and a way to get somewhere in the game
without playing.

```sh
<exe> <executable> --disc <iso> $(cat games/@GAME@/port/runs/<run>.args) --frames out/ --frames-every 200
python engine/tools/regress.py --game games/@GAME@ <run> --gpu            # check against the recorded CRCs
python engine/tools/regress.py --game games/@GAME@ <run> --gpu --update   # record them (an intended change only)
```

Record runs that reach the game's main places - boot, the menus, gameplay -
and say here what each reaches and at which frames:

| file | reaches | frames |
| --- | --- | --- |
| | | |

`python engine/tools/regress_all.py` runs every one of them (and every other
game's, given their repositories) - before an engine version is tagged.

## The standard runs: engine/tools/runkit.py

Every port needs the same runs; runkit makes them from game.json, each in its own folder under
`build/runs/<name>/` (the exe's copy, pc_settings.ini, memory card, cmd.txt, run.log):

```sh
python engine/tools/runkit.py --game games/@GAME@ boot                       # does it start, where does it stop
python engine/tools/runkit.py --game games/@GAME@ discover --frames 6000     # code copied at run time, into play
python engine/tools/runkit.py --game games/@GAME@ map pause --from 4900 --log log_setvar --dump-ram
python engine/tools/runkit.py --game games/@GAME@ leg ship --label "first baseline"   # perf_block's numbers
python engine/tools/runkit.py --game games/@GAME@ play                       # a person's session (build/play)
python engine/tools/runkit.py --game games/@GAME@ lift --jobs 10             # plain lift with a memory guard
```

Fill game.json's `runkit` block as the bring-up goes: `presses` (the way from boot into play, e.g.
`"cross@1-600"`), `play_from` (the frame where play starts: the leg measures from there), `measure_guard` (the
settings every measurement must run with, checked against what the game read). The first `leg` at first gameplay is
the port's performance baseline (toolkit_rules.md rule 6).
