# Run inside qrenderdoc (--python). P 2026-12-18 (order P-GPU-Capture-6611-18-12.md): connects to the RenderDoc-enabled
# program whose executable path ends in RD_EXE (the port's exe name, e.g. gow2.exe; RenderDoc may name the target
# without .exe - both match; others are skipped), waits until the game's log RD_LOG
# holds a line starting with RD_LINE (e.g. "[frames] 6540-6600"), then captures RD_FRAMES consecutive presents. Writes
# the capture paths (one a line) to RD_OUT and a log RD_OUT.log: target, pid, when the line was seen (and the log's last
# [frames] line then), RenderDoc's frame number of each capture.
import os, time
import renderdoc as rd
out = os.environ["RD_OUT"]; n = int(os.environ.get("RD_FRAMES", "4"))
exe = os.environ["RD_EXE"].lower(); runlog = os.environ["RD_LOG"]; want = os.environ["RD_LINE"]
log = open(out + ".log", "w")
def say(s):
    log.write("%.3f %s\n" % (time.time(), s)); log.flush()
try:
    t = None; t0 = time.time()
    while t is None and time.time() - t0 < 300:
        ident = rd.EnumerateRemoteTargets("localhost", 0)
        while ident != 0 and t is None:
            c = rd.CreateTargetControl("localhost", ident, "p", True)
            if c is not None:
                name = c.GetTarget()
                say("ident %d target %s pid %d" % (ident, name, c.GetPID()))
                if name.lower().endswith(exe) or name.lower().endswith(exe.rsplit(".", 1)[0]): t = c
                else: c.Shutdown()
            if t is None: ident = rd.EnumerateRemoteTargets("localhost", ident)
        if t is None: time.sleep(1)
    if t is None: raise RuntimeError("no target ending in " + exe)
    say("connected: %s api %s pid %d" % (t.GetTarget(), t.GetAPI(), t.GetPID()))
    last = ""; seen = False; t0 = time.time()
    while not seen and time.time() - t0 < 600:
        try:
            with open(runlog, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("[frames] "): last = line.strip()
                    if line.startswith(want): seen = True
        except OSError:
            pass
        if not seen: time.sleep(0.02)
    if not seen: raise RuntimeError("line not seen: " + want)
    say("line seen; last [frames] line: " + last[:160])
    t.TriggerCapture(n)
    say("triggered %d" % n)
    paths = []; t0 = time.time()
    while time.time() - t0 < 240 and len(paths) < n:
        m = t.ReceiveMessage(None)
        if m.type == rd.TargetControlMessageType.NewCapture:
            paths.append(m.newCapture.path)
            say("capture %s frame %d" % (m.newCapture.path, m.newCapture.frameNumber))
        if m.type == rd.TargetControlMessageType.Disconnected:
            say("disconnected"); break
    open(out, "w").write("\n".join(paths))
    t.Shutdown()
except Exception as e:
    say("error %r" % (e,))
log.close()
os._exit(0)
