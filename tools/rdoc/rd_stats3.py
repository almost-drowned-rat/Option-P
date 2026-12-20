# Run inside qrenderdoc (--python). P 2026-12-18 (order P-GPU-Capture-6611-18-12.md): READ ONLY. Every GPU action of
# capture RD_CAPTURE with a duration (draws, dispatches, copies, clears ...): one row in RD_OUT (tsv) with its GPU time,
# samples passed, pixel shader invocations, colour / depth target (resource id + size + format), blend, write mask,
# depth state, scissor, the fragment shader, its push constants and specialisation (gs.frag family), the images it
# reads. For the gs.frag family's draws (fragment inputs 'range' and 'gs_at'), textured or not, the post-VS output
# raw (base64, stride, index buffer) one JSON line a draw in RD_OUT.jsonl.
import os, json, base64, traceback
import renderdoc as rd
out = open(os.environ["RD_OUT"], "w", encoding="utf-8")
js = open(os.environ["RD_OUT"] + ".jsonl", "w", encoding="utf-8")
try:
    cap = rd.OpenCaptureFile(); cap.OpenFile(os.environ["RD_CAPTURE"], "", None)
    got = cap.OpenCapture(rd.ReplayOptions(), None); c = got[1] if isinstance(got, tuple) else got
    dur = {x.eventId: x.value.d for x in c.FetchCounters([rd.GPUCounter.EventGPUDuration])}
    def counter(k):
        try: return {x.eventId: x.value.u64 for x in c.FetchCounters([k])}
        except Exception: return {}
    px = counter(rd.GPUCounter.SamplesPassed); ps = counter(rd.GPUCounter.PSInvocations)
    texs = {t.resourceId: t for t in c.GetTextures()}
    def tname(r):
        t = texs.get(r)
        return "%s %dx%d %s" % (str(r).split("::")[-1], t.width, t.height, t.format.Name()) if t else "-"
    sd = c.GetStructuredFile()
    acts = []
    def walk(a):
        if a.eventId in dur: acts.append(a)
        for ch in a.children: walk(ch)
    for a in c.GetRootActions(): walk(a)
    out.write("event\tname\tms\tindices\tsamples\tps\tcolour\tdepth\tsrc\tdst\tmask\tztest\tzwrite\tzfunc\tscissor\tshader\tpush\tspec\treads\n")
    for a in acts:
        name = a.GetName(sd)
        row = [str(a.eventId), name[:40], "%.5f" % (dur[a.eventId] * 1000), str(a.numIndices),
               str(px.get(a.eventId, 0)), str(ps.get(a.eventId, 0))]
        if not (a.flags & rd.ActionFlags.Drawcall):
            out.write("\t".join(row + [tname(a.outputs[0]) if len(a.outputs) else "-"] + ["-"] * 12) + "\n")
            continue
        try:
            c.SetFrameEvent(a.eventId, True)
            st = c.GetPipelineState(); vk = c.GetVulkanPipelineState()
            bl = list(st.GetColorBlends()); b = bl[0] if bl else None
            o = a.outputs[0] if len(a.outputs) else rd.ResourceId.Null()
            reads = []
            for u in st.GetReadOnlyResources(rd.ShaderStage.Fragment, True):
                r = u.descriptor.resource
                if r != rd.ResourceId.Null() and r in texs: reads.append(tname(r))
            ds = vk.depthStencil; sc = st.GetScissor(0)
            fs = str(st.GetShader(rd.ShaderStage.Fragment)).split("::")[-1]
            push = bytes(vk.pushconsts).hex(); spec = bytes(vk.fragmentShader.specializationData).hex()
            row += [tname(o), tname(a.depthOut),
                    (str(b.colorBlend.source).split(".")[-1] + ("" if b.enabled else "(off)")) if b else "-",
                    str(b.colorBlend.destination).split(".")[-1] if b else "-", str(b.writeMask) if b else "-",
                    str(ds.depthTestEnable), str(ds.depthWriteEnable), str(ds.depthFunction).split(".")[-1],
                    "%d,%d,%d,%d" % (sc.x, sc.y, sc.width, sc.height), fs, push, spec, " | ".join(reads)]
            out.write("\t".join(row) + "\n"); out.flush()
            refl = st.GetShaderReflection(rd.ShaderStage.Fragment)
            names = [s.varName for s in refl.inputSignature] if refl else []
            if "range" in names and "gs_at" in names:
                d = {"event": a.eventId, "indices": a.numIndices, "push": push, "target": str(o).split("::")[-1]}
                mesh = c.GetPostVSData(0, 0, rd.MeshDataStage.VSOut)
                raw = bytes(c.GetBufferData(mesh.vertexResourceId, mesh.vertexByteOffset, 0))
                d["stride"] = mesh.vertexByteStride
                d["outputs"] = [[s.varName, s.compCount] for s in st.GetShaderReflection(rd.ShaderStage.Vertex).outputSignature]
                d["indexed"] = mesh.indexResourceId != rd.ResourceId.Null() and mesh.indexByteStride != 0
                if d["indexed"]:
                    ib = bytes(c.GetBufferData(mesh.indexResourceId, mesh.indexByteOffset, 0))
                    d["ib"] = base64.b64encode(ib[:mesh.indexByteStride * a.numIndices]).decode(); d["ibstride"] = mesh.indexByteStride
                    ibs = ib[:mesh.indexByteStride * a.numIndices]
                    import struct
                    idx = struct.unpack("<%d%s" % (a.numIndices, "H" if mesh.indexByteStride == 2 else "I"), ibs) if len(ibs) == mesh.indexByteStride * a.numIndices else ()
                    top = (max(idx) + 1) if idx else 0
                    d["vs"] = base64.b64encode(raw[:mesh.vertexByteStride * top]).decode() if a.numIndices <= 6000 else ""
                else:
                    d["vs"] = base64.b64encode(raw[:mesh.vertexByteStride * a.numIndices]).decode() if a.numIndices <= 6000 else ""
                js.write(json.dumps(d) + "\n"); js.flush()
        except Exception as e:
            out.write("\t".join(row) + "\terror %r\n" % (e,))
    c.Shutdown(); cap.Shutdown()
except Exception as e:
    out.write("error %r\n%s\n" % (e, traceback.format_exc()))
out.close(); js.close(); os._exit(0)
