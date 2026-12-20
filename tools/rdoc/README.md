# RenderDoc per-draw tools (GPU questions: measure the draw, do not estimate from code)

God of War II's GPU work (2026-12-15..18) settled every per-draw question this way. A profile's shares and a code
read's estimate were wrong more than once; the replay of one captured picture is exact and repeatable. The scripts
run inside `qrenderdoc.exe --python SCRIPT` and take their inputs from the environment (RD_...). They only read a
capture, apart from rd_trigger_game.py, which triggers captures in a running game. Every capture run and every replay
goes under the machine's exclusive lock, because it uses the GPU.

| Script | What it does | Inputs |
|---|---|---|
| rd_trigger_game.py | Connects to the running port (RenderDoc layer on through the game's environment only). When the game's log has the line RD_LINE (e.g. `[frames] 6540-6600`), it captures RD_FRAMES consecutive presents. | RD_EXE, RD_LOG, RD_LINE, RD_FRAMES, RD_OUT |
| rd_stats3.py | Writes every GPU action of a capture to a tsv: GPU ms, samples passed, PS invocations, targets, blend, write mask, depth, scissor, shader, push/spec, images read. For gs.frag draws it also writes the post-VS data as JSON lines. | RD_CAPTURE, RD_OUT |
| rd_alpha_at.py | Compares an image's alpha event by event: changed pixels, their box, a histogram. Use it to ask "does this draw change anything?". | RD_CAPTURE, RD_IMAGE, RD_EVENTS, RD_OUT |
| rd_icount.py | Gives the exact thread instructions per draw (NVIDIA counter), with the captured fragment shader and with each RD_VARIANTS\*.spv swapped in. | RD_CAPTURE, RD_VARIANTS, RD_OUT |
| rd_variants.py | Covers one event with each RD_DIR\spv\*.spv in turn: SamplesPassed, PS invocations and GPU time, plus the target image after the event compared bit for bit against the original. It also dumps the sampled textures and the depth/stencil/blend state. | RD_CAPTURE, RD_EVENT, RD_DIR |

Steps:

1. **Capture in the game, not in a dump.** The game's pictures carried ~40 % more draw work than the dump's (GoW II, 12-16).
   - Run qrenderdoc with rd_trigger_game.py first, then start the leg.
   - The leg gets `VK_LAYER_PATH=<renderdoc>`, `VK_INSTANCE_LAYERS=VK_LAYER_RENDERDOC_Capture`, `ENABLE_VULKAN_RENDERDOC_CAPTURE=1` and `RENDERDOC_CAPFILE`. Set them in its own environment only, and keep the GPU profiler off.
2. **Make the tables:** run rd_stats3.py over each capture. Then sum by target, blend class or draw kind.
3. **Prove a lever exact on the capture before building it:**
   - Write the shader change as a variant: an `#ifdef` in a copy of gs.frag, compiled with `glslangValidator --target-env vulkan1.3 -I <toolkit>/gpu/shaders`.
   - Run rd_variants.py.
   - It is exact only if a control variant (the unchanged source) reproduces the original counts and image, and the variant's image is the same bit for bit.
   - The time difference on the draw is then the upper bound of the lever.

Pitfalls (each cost a wrong result once):
- **Captures are bound to presents.** One game picture can span two captures; sum the body and the rest.
- **Target names:** RenderDoc may list the target without ".exe". Match both names.
- **Capture location:** the files may land in %TEMP%\RenderDoc instead of RENDERDOC_CAPFILE. Look there and move them.
- **Discarding costs nothing back:** dropping a fragment after the texture fetch saves nothing. The work was done before the discard (A13 2026-12, dust 875 2026-12-18). Only a test *before* the fetch can save time.
- **Measure the whole frame:** an exact what-if on one draw is not a frame-rate gain. Confirm it with an A-B-B-A leg at the game's measuring settings; the first leg is cold.
