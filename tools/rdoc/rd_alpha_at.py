# Run inside qrenderdoc (--python). P 2026-12-18: READ ONLY. The colour image RD_IMAGE (resource name/id suffix) of
# capture RD_CAPTURE after each event in RD_EVENTS (comma list): its alpha bytes compared event to event - pixels
# changed, their bounding box, the alpha values seen (histogram top 8). Writes RD_OUT.
import os, traceback, collections
import renderdoc as rd
out = open(os.environ["RD_OUT"], "w", encoding="utf-8")
try:
    cap = rd.OpenCaptureFile(); cap.OpenFile(os.environ["RD_CAPTURE"], "", None)
    got = cap.OpenCapture(rd.ReplayOptions(), None); c = got[1] if isinstance(got, tuple) else got
    want = os.environ["RD_IMAGE"]
    tex = [t for t in c.GetTextures() if str(t.resourceId).endswith("::" + want) or str(t.resourceId) == want]
    t = tex[0]; out.write("image %s %dx%d %s\n" % (t.resourceId, t.width, t.height, t.format.Name()))
    prev = None; prev_ev = None
    for ev in [int(x) for x in os.environ["RD_EVENTS"].split(",")]:
        c.SetFrameEvent(ev, True)
        data = bytes(c.GetTextureData(t.resourceId, rd.Subresource(0, 0, 0)))
        a = data[3::4]
        h = collections.Counter(a).most_common(8)
        out.write("after event %d: %d bytes, alpha top %s\n" % (ev, len(data), h))
        if prev is not None:
            n = 0; x0 = y0 = 1 << 30; x1 = y1 = -1; rgb = 0
            w = t.width
            for i in range(len(a)):
                if a[i] != prev[i]:
                    n += 1; y, x = divmod(i, w)
                    x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
            out.write("  alpha changed since event %d: %d pixels, box x %d-%d y %d-%d\n" % (prev_ev, n, x0, x1, y0, y1))
            rgb = sum(1 for i in range(0, len(data), 4) if data[i:i + 3] != prevd[i:i + 3])
            out.write("  rgb changed since event %d: %d pixels\n" % (prev_ev, rgb))
        prev = a; prevd = data; prev_ev = ev; out.flush()
    c.Shutdown(); cap.Shutdown()
except Exception as e:
    out.write("error %r\n%s\n" % (e, traceback.format_exc()))
out.close(); os._exit(0)
