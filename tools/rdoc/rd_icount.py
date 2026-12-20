# Run inside qrenderdoc (--python): thread instructions (NVIDIA counter smsp__thread_inst_executed.sum) of every draw
# into a colour target of RD_CAPTURE, with the fragment shader as captured and replaced by each RD_VARIANTS\*.spv.
# Writes event \t features \t ps \t inst(original) \t inst(variant)... - instruction counts are exact, no repeats. P 12-16.
import os, glob, struct, traceback
import renderdoc as rd
out = open(os.environ["RD_OUT"], "w", encoding="utf-8")
try:
    cap = rd.OpenCaptureFile(); cap.OpenFile(os.environ["RD_CAPTURE"], "", None)
    got = cap.OpenCapture(rd.ReplayOptions(), None); c = got[1] if isinstance(got, tuple) else got
    sd = c.GetStructuredFile(); draws = []
    def walk(a):
        if "Draw" in a.GetName(sd) and len(a.outputs) and a.outputs[0] != rd.ResourceId.Null(): draws.append(a.eventId)
        for ch in a.children: walk(ch)
    for a in c.GetRootActions(): walk(a)
    k = [x for x in c.EnumerateCounters() if c.DescribeCounter(x).name == "smsp__thread_inst_executed.sum"][0]
    def fetch():
        return {x.eventId: float(x.value.u64) for x in c.FetchCounters([k])}
    ps = {x.eventId: x.value.u64 for x in c.FetchCounters([rd.GPUCounter.PSInvocations])}
    feats = {}; shaders = set()
    for e in draws:
        c.SetFrameEvent(e, False)
        fs = c.GetVulkanPipelineState().fragmentShader
        spec = bytes(getattr(fs, 'specializationData', b''))
        feats[e] = struct.unpack('<I', spec[:4])[0] if len(spec) >= 4 else 0xFFFFFFFF
        shaders.add(c.GetPipelineState().GetShader(rd.ShaderStage.Fragment))
    cols = [("orig", fetch())]
    for f in sorted(glob.glob(os.path.join(os.environ["RD_VARIANTS"], "*.spv"))):
        name = os.path.basename(f)[:-4]; data = open(f, "rb").read()
        nid, err = c.BuildTargetShader("main", rd.ShaderEncoding.SPIRV, data, rd.ShaderCompileFlags(), rd.ShaderStage.Fragment)
        if nid == rd.ResourceId.Null(): out.write("# %s: build failed %s\n" % (name, err)); continue
        for s in shaders: c.ReplaceResource(s, nid)
        cols.append((name, fetch()))
        for s in shaders: c.RemoveReplacement(s)
        c.FreeTargetResource(nid)
    out.write("# fragment shaders: %d\n" % len(shaders))
    out.write("event\tfeatures\tps\t" + "\t".join(n for n, _ in cols) + "\n")
    for e in draws:
        out.write("%d\t%08X\t%d\t%s\n" % (e, feats[e], ps.get(e, 0), "\t".join("%.0f" % v.get(e, 0) for _, v in cols)))
    c.Shutdown(); cap.Shutdown()
except Exception as e:
    out.write("error %r\n%s\n" % (e, traceback.format_exc()))
out.close(); os._exit(0)
