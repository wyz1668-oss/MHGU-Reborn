"""GU D4 mesh streams and World model conversion for em027_00."""

import struct

import numpy as np
from wings import shape_wings


def parse(d):
    magic, version, nb, nm, _, nv, ni = struct.unpack_from("<4shHHHII", d)
    if magic != b"MOD\0" or version != 0xD4:
        raise ValueError("Expected GU D4 model")
    size, _, _, ob, _, _, omesh, ovb, oib, end = struct.unpack_from("<10I", d, 24)
    m = {
        "version": version,
        "bones": nb,
        "meshes": nm,
        "vertices": nv,
        "vbSize": size,
        "dataEnd": end,
        "offsets": {"meshes": omesh, "vb": ovb, "ib": oib},
        "envelopes_off": omesh + 48 * nm,
    }
    m["bone_list"] = [{"parent": d[ob + 24 * i + 1]} for i in range(nb)]
    p = ob + 24 * nb
    for field in ("local", "invbind"):
        m[field] = [struct.unpack_from("<16f", d, p + 64 * i) for i in range(nb)]
        p += 64 * nb
    meshes = []
    for i in range(nm):
        offset = omesh + 48 * i
        row = d[offset : offset + 48]
        lo, stream, _, start, count = struct.unpack_from("<5I", row, 12)
        meshes.append(
            {
                "raw": row,
                "vertexStart": lo,
                "streamOff": stream,
                "indexStart": start,
                "numIndices": count,
                "numVertices": struct.unpack_from("<H", row, 2)[0],
                "stride": row[10],
                "weights": row[8] >> 3,
                "envelopes": row[37],
            }
        )
    m.update(mesh_list=meshes, vb=d[ovb : ovb + size], ib=d[oib : oib + 2 * ni])
    return m


def gu_parts(m):
    from geometry import faces

    world = []
    for i, bone in enumerate(m["bone_list"]):
        local = np.array(m["local"][i]).reshape(4, 4)
        world.append(local if i == 0 else local @ world[bone["parent"]])
    ibm = np.array(m["invbind"]).reshape(-1, 4, 4)
    base = ibm[0]
    error = np.max(np.abs(ibm @ world - base))
    assert error < 0.001

    def readmesh(i):
        w = m["mesh_list"][i]
        n = w["numVertices"]
        stride = w["stride"]
        lo = w["vertexStart"]
        v = np.frombuffer(
            m["vb"], "u1", n * stride, w["streamOff"] + lo * stride
        ).reshape(n, stride)
        ix = np.frombuffer(m["ib"], "<u2", w["numIndices"] + 1, w["indexStart"] * 2)
        assert ix[-1] == 65535
        f = faces(ix, lo)
        assert f.min() >= 0 and f.max() < n
        f = f[(np.diff(np.sort(f, axis=1), axis=1) != 0).all(1)]
        p = v[:, :6].view("<i2") / 32767 * base[0, 0] + base[3, :3]
        normal = v[:, 8:11].view("i1").astype(float)
        normal /= np.maximum(1, np.linalg.norm(normal, axis=1, keepdims=True))
        j = np.zeros((n, 4), int)
        wt = np.zeros((n, 4))
        if w["weights"] == 1:
            j[:, 0] = v[:, 6:8].view("<u2")[:, 0]
            wt[:, 0] = 1
            off = 16
        else:
            wt[:, 0] = v[:, 6:8].view("<i2")[:, 0] / 32767
            if w["weights"] == 2:
                j[:, :2] = v[:, 16:20].view("<f2")
                off = 20
                wt[:, 1] = 1 - wt[:, 0]
            else:
                j[:] = v[:, 16:20]
                off = 20
                wt[:, 1:3] = v[:, 24:28].view("<f2")
                wt[:, 3] = 1 - wt[:, :3].sum(1)
        assert wt.min() > -0.001 and j.max() < 49 and j.min() >= 0
        wt = np.clip(wt, 0, 1)
        for col in range(1, 4):
            for prev in range(col):
                same = j[:, col] == j[:, prev]
                wt[same, prev] += wt[same, col]
                wt[same, col] = 0
        j[wt == 0] = 0
        wt /= wt.sum(1, keepdims=True)
        uv = v[:, off : off + 4].view("<f2").astype(float)
        assert np.isfinite(uv).all()
        return p, normal, uv, j, wt, f

    # Exclude untextured proxy geometry and separate effect passes.
    return world, base, {i: readmesh(i) for i in [22, 23, 24]}


def world_parts(model, world):
    """Retarget the local frames, keeping World rest data for the paint projection."""
    raw = model.read_bytes()
    bo, _go, _ma, me, vo, fo = struct.unpack_from("<6Q", raw, 48)
    nb, nm, _nmat = struct.unpack_from("<3H", raw, 6)
    bones = [struct.unpack_from("<hBB5f", raw, bo + 24 * i) for i in range(nb)]
    ml = np.frombuffer(raw, "<f4", 16 * nb, bo + 24 * nb).reshape(-1, 4, 4)
    mi = np.frombuffer(raw, "<f4", 16 * nb, bo + 88 * nb).reshape(-1, 4, 4)
    wc = np.linalg.inv(mi)[:, 3, :3]
    rows = [struct.unpack_from("<4HIHBB6I", raw, me + i * 80) for i in range(nm)]

    def get(i):
        (
            _,
            n,
            _group,
            _mat,
            _lod,
            _,
            stride,
            _,
            sub,
            offset,
            _fmt,
            start,
            count,
            spill,
        ) = rows[i]
        v = np.frombuffer(
            raw, "u1", n * stride, vo + offset + (sub + spill) * stride
        ).reshape(n, stride)
        p = v[:, :12].view("<f4").astype(float)
        normal = v[:, 12:15].view("i1") / 127
        uv = v[:, 20:24].view("<f2").astype(float)
        packed = v[:, -8:-4].view("<u4")
        w3 = ((packed >> np.array([0, 10, 20])) & 1023) / 1023
        wt = np.maximum(0, np.column_stack([w3, 1 - w3.sum(1)]))
        wt /= wt.sum(1, keepdims=True)
        j = v[:, -4:].astype(int)
        f = (
            np.frombuffer(raw, "<u2", count, fo + start * 2).astype(int).reshape(-1, 3)
            - sub
        )
        assert f.min() >= 0 and f.max() < n and j.max() < nb
        return p, normal, uv, j, wt, f

    # World slots -> GU slots, with local frames for moving limbs.
    mapping = {}

    def chain(a, b, target, anchor=None):
        for k in range(a, b + 1):
            mapping[k] = (target, a if anchor is None else anchor)

    for i in range(3):
        chain(i, i, i)
    chain(3, 3, 31)
    for start, dst in [(4, 13), (19, 18)]:
        for k in range(4):
            chain(start + k, start + k, dst + k)
        chain(start + 4, start + 10, dst + 4, start + 3)
        chain(start + 11, start + 11, dst + 3, start + 3)
        for k in range(3):
            chain(start + 12 + k, start + 12 + k, dst + 2 - k, start + 2 - k)
    for start, dst in [(34, 27), (69, 23)]:
        chain(start, start + 1, dst, start + 1)
        chain(start + 2, start + 2, dst + 1)
        chain(start + 3, start + 24, dst + 2, start + 3)
        chain(start + 25, start + 32, dst + 1, start + 2)
        chain(start + 33, start + 34, dst, start + 1)
    for k in range(5):
        chain(104 + k, 104 + k, 3 + k)
    chain(109, 109, 8, 108)
    chain(110, 110, 9, 108)
    chain(111, 116, 10, 108)
    chain(117, 132, 7, 108)
    chain(133, 133, 6, 107)
    chain(134, 142, 5, 106)
    chain(143, 144, 2, 2)
    for start, dst in [(145, 37), (157, 32)]:
        for k in range(4):
            chain(start + k, start + k, dst + k)
        chain(start + 4, start + 11, dst + 4, start + 3)
    chain(169, 170, 42)
    chain(171, 171, 43)
    chain(172, 172, 44)
    chain(173, 173, 45)
    chain(174, 177, 46)

    def pose(i):
        p, no, uv, j, wt, f = get(i)
        q = np.zeros_like(p)
        normal = np.zeros_like(p)
        weights = np.zeros((len(p), 49))
        for b in np.unique(j[wt > 0]):
            slot, anchor = mapping[b]
            influence = (wt * (j == b)).sum(1)
            weights[:, slot] += influence
            rot = np.eye(3)
            shift = np.zeros(3)
            if 4 <= b <= 33 or 145 <= b <= 168:
                rot = mi[anchor, :3, :3]
                shift = world[mapping[anchor][0]][3, :3] - wc[anchor] @ rot
            elif 34 <= b <= 103:
                rot = np.array(
                    [[0.62, -0.192 * np.sign(wc[b, 0]), 0], [0, 0.61, 0], [0, 0, 0.72]]
                )
                shift = np.array([0, 17, 50])
            elif 104 <= b <= 142:
                rot = (
                    mi[anchor, :3, :3]
                    if anchor != 108
                    else np.array([[1, 0, 0], [0, 0.94, -0.342], [0, 0.342, 0.94]])
                )
                shift = world[mapping[anchor][0]][3, :3] - wc[anchor] @ rot
            elif b in (2, 3, 143, 144):
                shift[2] = -25
            elif b >= 169:
                shift[2] = min(60, max(0, (-wc[b, 2] - 650) * 0.15))
            q += (p @ rot + shift) * influence[:, None]
            normal += (no @ rot) * influence[:, None]

        # Use source facial influences to isolate side locks from jaw, teeth and mane.
        def amount(lo, hi):
            return (wt * ((j >= lo) & (j <= hi))).sum(1)

        def ease(t):
            t = np.clip(t, 0, 1)
            return t * t * (3 - 2 * t)

        side = amount(117, 124) * ease((-p[:, 1] - 35) / 133)
        chin = amount(113, 116) * ease((-p[:, 1] - 123) / 94)
        # Ease tips away from the teeth and towards the mane, keeping roots seated.
        q[:, 0] += np.sign(p[:, 0]) * side * 12
        q[:, 1] += side * 23 + chin * 9
        q[:, 2] -= side * 18
        # Align the lower bite in the GU rest frame. Keep the beard pointing down.
        jaw = weights[:, 10].copy()
        pivot = world[7][3, :3] + (wc[111] - wc[108]) @ np.array(
            [[1, 0, 0], [0, 0.94, -0.342], [0, 0.342, 0.94]]
        )
        theta = np.deg2rad(31) * jaw
        c = np.cos(theta)
        s = np.sin(theta)
        dy, dz = (q - pivot)[:, 1:].T.copy()
        dy = np.maximum(dy, -96)
        q[:, 1] += dy * (c - 1) + dz * s
        q[:, 2] += dz * (c - 1) - dy * s
        ny, nz = normal[:, 1:].T.copy()
        normal[:, 1] = ny * c + nz * s
        normal[:, 2] = nz * c - ny * s
        # Anchor cheek tufts to skull and keep clear of the canines.
        q[:, 0] += np.sign(p[:, 0]) * side * 7
        q[:, 2] -= side * 9
        mix = chin * 0.31 * jaw
        weights[:, 10] -= mix
        weights[:, 7] += mix
        # Keep the horn sockets seated, approach GU's wider arch along the shaft.
        x = np.abs(q[:, 0])
        y = q[:, 1]
        z = q[:, 2]
        if i in (10, 13, 14):
            span = ease((606 - z) / 117)
            arch = ease((603 - z) / 85) * ease((z - 420) / 90)
            q[:, 0] += np.sign(q[:, 0]) * (span * 23 + arch * 9)
            q[:, 1] += arch * 39
            q[:, 2] -= span * 12
        # Keep paired crest cards on a common frame, including rear tips.
        if i in (55, 56):
            weights[:] = 0
            weights[:, 7] = 1
        if i in (55, 56, 7):
            crest = amount(125, 127) * ease((y - 54) / 82)
            q[:, 0] *= 1 - 0.105 * crest
        # Recess the neck fringe inside the horn arc, feather down the neck.
        if i in (6, 7, 54, 59, 61):
            rim = (
                ease((y - 35) / 67)
                * ease((z - 359) / 115)
                * ease((610 - z) / 88)
                * ease((x - 26) / 60)
                * ease((198 - x) / 43)
            )
            rim *= np.clip(weights[:, 5:8].sum(1), 0, 1)
            q[:, 1] -= rim * 29
            q[:, 0] *= 1 - 0.118 * rim
            align = rim * 0.88 * (weights[:, 7] > 0)
            for b in (5, 6):
                delta = weights[:, b] * align
                weights[:, 7] += delta
                weights[:, b] -= delta
        if i in (7, 60):
            lock = amount(117, 124) * ease((-p[:, 1] - 32) / 86)
            q[:, 0] -= np.sign(q[:, 0]) * lock * 9
            q[:, 2] += lock * 15
            q[:, 1] += lock * 10
            for b in (5, 6, 8, 9, 10):
                delta = weights[:, b] * lock * (weights[:, 7] > 0)
                weights[:, 7] += delta
                weights[:, b] -= delta
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        # Fold the inner wing with the forearm, not the distant outer membrane pivot.
        # Same spatial transfer on the main, intact claw and broken claw meshes.
        if i in (7, 11, 15):
            x = np.abs(q[:, 0])
            tip = ease((x - 530) / 235)
            aft = ease((325 - q[:, 2]) / 245)
            keep = tip * (0.27 + 0.73 * aft)
            for outer in (25, 29):
                change = weights[:, outer] * (1 - keep)
                weights[:, outer - 1] += change
                weights[:, outer] -= change
        joints = np.argsort(-weights, axis=1)[:, :4]
        wt = np.take_along_axis(weights, joints, axis=1)
        joints[wt == 0] = 0
        assert wt.sum(1).min() > 0.998
        wt /= wt.sum(1, keepdims=True)
        return q, normal, uv, joints, wt, f

    ids = [0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, *range(54, 62)]
    allparts = {i: pose(i) for i in ids}

    def packed(i):
        p, n, uv, j, w, f = allparts[i]
        if i >= 54:
            uv = uv.copy()
            uv[:, 0] = np.where(uv[:, 0] < -0.01, uv[:, 0] + 1, uv[:, 0])
            uv[:, 0] = np.where(uv[:, 0] > 1.01, uv[:, 0] - 1, uv[:, 0])
            uv = (uv.clip(0.002, 0.998) * [1024, 512] + [3072, 512]) / 4096
        elif i == 0:
            uv = (uv * 512 + [3072, 0]) / 4096
        else:
            uv = uv.clip(0.0004, 0.9996) * 0.75
        return p, n, uv, j, w, f

    active = [0, 6, 7, 9, 10, 11, *range(54, 62)]

    return packed, (get, active, bones, ml, mi)


def assemble(entries, model, motion, hd, tex, textures):
    def find(name, kind):
        return next(
            k
            for k in entries
            if k[0].startswith("enemy")
            and k[0].split("\\")[-1] == name
            and k[1] == kind
        )

    key = find("em027_00_BM", 0x241F5DEB)
    body = find("em027_00", 0x58A15856)
    tail = find("em027_00_tail", 0x58A15856)
    m = parse(entries[body])
    assert (m["version"], m["bones"], m["meshes"], m["vertices"]) == (212, 49, 37, 7221)

    world, base, parts = gu_parts(m)
    packed, rig = world_parts(model, world)

    def subset(i, mask=None):
        p, n, u, j, w, f = packed(i)
        if mask is not None:
            f = f[mask]
        idx, fi = np.unique(f.flatten(), return_inverse=True)
        return p[idx], n[idx], u[idx], j[idx], w[idx], fi.reshape(-1, 3)

    def join(*meshes):
        ids = []
        offset = 0
        for x in meshes:
            ids.append(x[-1] + offset)
            offset += len(x[0])
        return tuple(np.vstack(a) for a in list(zip(*meshes))[:-1]) + (np.vstack(ids),)

    replace = {
        0: subset(0),
        8: subset(8),
        9: join(subset(13), subset(14)),
        10: subset(12),
        13: subset(10),
        14: subset(9),
        28: join(subset(57), subset(58)),
        29: join(*map(subset, [54, 55, 56, 60])),
        30: join(*map(subset, [59, 61])),
    }
    for source_id, slots in [(11, [21, 23]), (15, [15, 16])]:
        p, *_, f = packed(source_id)
        side = p[f, 0].mean(1) < 0
        for slot, mask in zip(slots, [side, ~side]):
            replace[slot] = subset(source_id, mask)
    p, _n, _u, j, _w, f = packed(7)

    # Split the large body over the four GU body draws by dominant bone family.
    family = np.zeros(49, int)
    family[13:23] = 2
    family[32:42] = 1
    family[42:47] = 3
    family[23:31] = 1
    category = family[j[f, 0]].astype(int)
    which = np.eye(4)[category].sum(1).argmax(1)
    for k, slot in enumerate([22, 24, 25, 26]):
        replace[slot] = subset(7, which == k)
    replace[22] = join(replace[22], subset(6))

    def envs(p, j, w):
        result = bytearray()
        for b in np.unique(j[w > 0]):
            v = p[((j == b) & (w > 0)).any(1)] - world[b][3, :3]
            low = v.min(0) - 0.25
            high = v.max(0) + 0.25
            center = (low + high) * 0.5
            e = np.zeros((9, 4), "<f4")
            e[0].view("<u4")[0] = b
            e[1, :3] = center
            e[1, 3] = np.linalg.norm(high - center)
            e[2, :3] = low
            e[3, :3] = high
            e[4:8] = np.eye(4)
            e[7, :3] = center
            e[8, :3] = (high - low) * 0.5
            result.extend(e.tobytes())
        return result

    def convert(i, mesh):
        p, n, u, j, w, f = mesh
        rigid = i == 0
        width = 20 if rigid else 40
        buf = np.zeros((len(p), width), "u1")
        pos = np.rint((p - base[3, :3]) / base[0, 0] * 32767)
        assert pos.min() >= -32767 and pos.max() <= 32767
        buf[:, :6].view("<i2")[:] = pos
        buf[:, 8:11].view("i1")[:] = np.rint(n * 127)
        buf[:, 11] = 127
        a, b, c = f.T
        d1 = u[b] - u[a]
        d2 = u[c] - u[a]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        t = np.zeros_like(p)
        bt = np.zeros_like(p)
        for ix in [a, b, c]:
            np.add.at(
                t,
                ix,
                ((p[b] - p[a]) * d2[:, 1, None] - (p[c] - p[a]) * d1[:, 1, None])
                * np.sign(det[:, None]),
            )
            np.add.at(
                bt,
                ix,
                ((p[c] - p[a]) * d1[:, 0, None] - (p[b] - p[a]) * d2[:, 0, None])
                * np.sign(det[:, None]),
            )
        t -= n * (t * n).sum(1, keepdims=True)
        bad = np.linalg.norm(t, axis=1) < 1e-8
        t[bad] = np.cross(n[bad], np.eye(3)[np.abs(n[bad]).argmin(1)])
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        buf[:, 12:15].view("i1")[:] = np.rint(t * 127)
        buf[:, 15] = np.where((np.cross(n, t) * bt).sum(1) < 0, 129, 127)
        if rigid:
            assert np.all(j[:, 0] == 7)
            buf[:, 6] = 7
        else:
            buf[:, 6:8].view("<i2")[:, 0] = np.rint(w[:, 0] * 32767)
            buf[:, 16:20] = np.where(w == 0, j[:, :1], j)
            buf[:, 20:24].view("<f2")[:] = u
            buf[:, 24:28].view("<f2")[:] = w[:, 1:3]
        buf[:, -4:].view("<f2")[:] = u
        ids = np.column_stack((f, np.full(len(f), 65535))).astype("<u2")
        assert len(p) < 65535
        return buf.tobytes(), ids.tobytes(), envs(p, j, w)

    def rebuild():
        raw0 = entries[body]
        header = bytearray(raw0[: m["envelopes_off"]])
        vb = bytearray()
        ib = bytearray()
        envelopes = bytearray()
        cursor = m["envelopes_off"]
        nv = 0
        triangles = 0
        for i, r in enumerate(m["mesh_list"]):
            head = bytearray(r["raw"])
            env = raw0[cursor : cursor + 144 * r["envelopes"]]
            cursor += len(env)
            if i in replace:
                verts, indices, env = convert(i, replace[i])
                count = len(replace[i][0])
                if i != 0:
                    head[8:12] = m["mesh_list"][22]["raw"][8:12]
                    head[20:24] = m["mesh_list"][22]["raw"][20:24]
                triangles += len(replace[i][-1])
            else:
                count = r["numVertices"]
                stride = r["stride"]
                start = r["streamOff"] + r["vertexStart"] * stride
                vv = (
                    np.frombuffer(m["vb"], "u1", stride * count, start)
                    .reshape(count, stride)
                    .copy()
                )
                if i in (11, 12, 17, 18, 19, 20):
                    for off in [16, 28] if stride == 32 else [20, 36]:
                        uv = vv[:, off : off + 4].view("<f2")
                        uv[:] = 0.75 + 0.25 * uv
                verts = vv.tobytes()
                ix = np.frombuffer(
                    m["ib"], "<u2", r["numIndices"] + 1, r["indexStart"] * 2
                ).copy()
                ix[ix != 65535] -= r["vertexStart"]
                assert ix[ix != 65535].max() < count
                indices = ix.tobytes()
            assert len(verts) == head[10] * count
            struct.pack_into("<H", head, 2, count)
            struct.pack_into("<II", head, 12, 0, len(vb))
            struct.pack_into("<II", head, 24, len(ib) // 2, len(indices) // 2 - 1)
            head[37] = len(env) // 144
            struct.pack_into("<HH", head, 40, 0, count - 1)
            off = m["offsets"]["meshes"] + 48 * i
            header[off : off + 48] = head
            envelopes += env
            vb += verts
            ib += indices
            nv += count
        assert cursor == m["offsets"]["vb"]
        off = len(header) + len(envelopes)
        struct.pack_into("<II", header, 12, nv, len(ib) // 2)
        struct.pack_into("<I", header, 24, len(vb))
        struct.pack_into(
            "<III", header, 52, off, off + len(vb), off + len(vb) + len(ib)
        )
        struct.pack_into("<I", header, 128, len(envelopes) // 144)
        new = bytes(header + envelopes + vb + ib + raw0[m["dataEnd"] :])
        print("new body", len(new), nv, triangles)
        return new

    def tailuv():
        dst = bytearray(entries[tail])
        tm = parse(dst)
        v = np.frombuffer(dst, "u1", tm["vbSize"], tm["offsets"]["vb"]).reshape(-1, 28)
        for off in [20, 24]:
            uv = v[:, off : off + 4].view("<f2")
            uv[:] = 0.75 + 0.25 * uv
        return bytes(dst)

    # Use the pre-warp UV coverage to protect the surrounding body and cutouts.
    maps = textures(entries, find, key, tex, hd, motion, rig, packed, replace)
    shape_wings(parts, replace)
    for positions, normals, uv, joints, weights, indices in replace.values():
        assert all(np.isfinite(a).all() for a in (positions, normals, uv, weights))
        assert indices.min() >= 0 and indices.max() < len(positions)
        assert joints.min() >= 0 and joints.max() < m["bones"]
        assert weights.min() >= 0 and np.allclose(weights.sum(axis=1), 1)

    new_body = rebuild()
    verify = parse(new_body)
    assert verify["local"] == m["local"] and verify["invbind"] == m["invbind"]
    return {body: new_body, tail: tailuv(), **maps}
