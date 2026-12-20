# Run inside qrenderdoc (--python). P 2026-12-18 (first used on God of War II's dust draw 6529/875): READ ONLY (replay
# only). Proves a shader change exact on one draw before it is built: for event
# RD_EVENT of capture RD_CAPTURE: its sampled image (texels + every mip level as bytes), sampler, depth/stencil and blend
# state, written to RD_DIR; then the fragment shader replaced by each RD_DIR\spv\*.spv in turn: SamplesPassed, PS
# invocations and GPU duration of that event, and a hash of the colour target after event RD_EVENT - 1 and RD_EVENT
# (against the original's) - the image dumps of the original and each variant at RD_EVENT kept for a bytewise compare.
import os, glob, hashlib, json, traceback
import renderdoc as rd
d = os.environ["RD_DIR"]; ev = int(os.environ["RD_EVENT"])
out = open(os.path.join(d, "variants.txt"), "w", encoding="utf-8")
def say(s):
    out.write(s + "\n"); out.flush()
try:
    cap = rd.OpenCaptureFile(); cap.OpenFile(os.environ["RD_CAPTURE"], "", None)
    got = cap.OpenCapture(rd.ReplayOptions(), None); c = got[1] if isinstance(got, tuple) else got
    texs = {t.resourceId: t for t in c.GetTextures()}
    c.SetFrameEvent(ev, True)
    st = c.GetPipelineState(); vk = c.GetVulkanPipelineState()
    ds = vk.depthStencil
    say("depth test %s write %s func %s | stencil test %s front %s back %s" % (ds.depthTestEnable, ds.depthWriteEnable,
        ds.depthFunction, ds.stencilTestEnable, ds.frontFace.function, ds.backFace.function))
    for b in st.GetColorBlends():
        say("blend enabled %s colour %s/%s %s alpha %s/%s %s mask %d" % (b.enabled, b.colorBlend.source, b.colorBlend.destination,
            b.colorBlend.operation, b.alphaBlend.source, b.alphaBlend.destination, b.alphaBlend.operation, b.writeMask))
    target = st.GetOutputTargets()[0].resource
    depth = st.GetDepthTarget().resource
    say("colour target %s, depth %s" % (target, depth))
    for u in st.GetReadOnlyResources(rd.ShaderStage.Fragment, True):
        r = u.descriptor.resource
        if r == rd.ResourceId.Null() or r not in texs: continue
        t = texs[r]
        say("texture %s %dx%d mips %d %s" % (r, t.width, t.height, t.mips, t.format.Name()))
        for m in range(t.mips):
            data = bytes(c.GetTextureData(r, rd.Subresource(m, 0, 0)))
            open(os.path.join(d, "tex_%s_mip%d.bin" % (str(r).split("::")[-1], m)), "wb").write(data)
            a = data[3::4]
            say("  mip %d: %d bytes, alpha max %d, >= 64: %d of %d" % (m, len(data), max(a), sum(1 for x in a if x >= 64), len(a)))
    for u in st.GetSamplers(rd.ShaderStage.Fragment):
        s = u.sampler
        try:
            say("sampler: min %s mag %s mip %s address %s %s %s aniso %s lod %s..%s bias %s" % (s.filter.minify, s.filter.magnify,
                s.filter.mip, s.addressU, s.addressV, s.addressW, s.maxAnisotropy, s.minLOD, s.maxLOD, s.mipBias))
        except Exception as e:
            say("sampler: %r" % (e,))
    def counts():
        r = {}
        for k in (rd.GPUCounter.SamplesPassed, rd.GPUCounter.PSInvocations, rd.GPUCounter.EventGPUDuration):
            for x in c.FetchCounters([k]):
                if x.eventId == ev: r[str(k).split(".")[-1]] = x.value.d * 1000 if k == rd.GPUCounter.EventGPUDuration else x.value.u64
        return r
    def image(at):
        c.SetFrameEvent(at, True)
        return bytes(c.GetTextureData(target, rd.Subresource(0, 0, 0)))
    orig = counts(); b0 = image(ev - 1); a0 = image(ev)
    open(os.path.join(d, "img_orig_%d.bin" % ev), "wb").write(a0)
    say("original: %s | before %s after %s" % (json.dumps(orig), hashlib.sha1(b0).hexdigest()[:12], hashlib.sha1(a0).hexdigest()[:12]))
    c.SetFrameEvent(ev, True)
    shader = c.GetPipelineState().GetShader(rd.ShaderStage.Fragment)
    for f in sorted(glob.glob(os.path.join(d, "spv", "*.spv"))):
        name = os.path.basename(f)[:-4]
        nid, err = c.BuildTargetShader("main", rd.ShaderEncoding.SPIRV, open(f, "rb").read(), rd.ShaderCompileFlags(), rd.ShaderStage.Fragment)
        if nid == rd.ResourceId.Null(): say("%s: build failed %s" % (name, err)); continue
        c.ReplaceResource(shader, nid)
        r = counts(); b = image(ev - 1); a = image(ev)
        open(os.path.join(d, "img_%s_%d.bin" % (name, ev)), "wb").write(a)
        diff = sum(1 for i in range(0, len(a), 4) if a[i:i + 4] != a0[i:i + 4])
        say("%s: %s | before %s (%s) after %s (%s), pixels differing after %d" % (name, json.dumps(r), hashlib.sha1(b).hexdigest()[:12],
            "same" if b == b0 else "DIFFERENT", hashlib.sha1(a).hexdigest()[:12], "same" if a == a0 else "DIFFERENT", diff))
        c.RemoveReplacement(shader); c.FreeTargetResource(nid)
    c.Shutdown(); cap.Shutdown()
except Exception as e:
    say("error %r\n%s" % (e, traceback.format_exc()))
out.close(); os._exit(0)
