"""Build a local Kirin overlay from the supported GU and World layouts."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GU_SHA = "24e32de38b6f2c2b49eb41cf233e328ee6fe6f093383ab1f59f455b7e36a5237"
WORLD_SHA = "3939a32d56cb8af198f3da7e2c29dec6f8a6ece7ba50b3b5fa185349d6ab1279"
TEXTURES = {
    "_BM": "60ecc4f38ef7f1d5abd4e1673f4fba234b4cbe13379c4dd61de03356bbc0d2a7",
    "_EM": "5fefefcb8c840a83ed92a48e1ed72c389b7ee2e185ae76f0ba802306b6cae165",
    "_NM": "6c9911d33e482e414931b7be0801d6efe693dcc3706b8ee4eaedaebc3be05ee6",
    "_eye_BM": "6c4ced9616dc6499dccdac69c21e6b26aca0303686d28514bed99f6a76133b9a",
    "_eye_NM": "3c7636b26a2e955b6982fbaa04926dc1fdc5531dec8f5d355b2c36f7605e2999",
    "_heir_BM": "814deb2af5ec4a07816b2b0d6bfc4638b1abc9d774448b5ab4e156ed6cc2aa77",
    "_heir_EM": "0439e39d2a854fe90994ea25c084eed9184b4a714f8aeb81cd15c2fb65072e78",
    "_heir_NM": "5d76f4e3da70009df3b079f31042a2bccbf104de6a69a8a53c86e7b77b4da339",
    "_damage_EM": "f89062a02acdbb4c89dcab555cab71f9b731c9f8e8a07d2fb6af6fde5295e606",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Unsupported input revision: {path.name}")
    return data


def parse(d):
    """Read only the D4 mesh fields needed for Kirin and round-trip checks."""
    magic, ver, nb, nm, _nmat, nv, ni = struct.unpack_from("<4s4HII", d)
    assert magic == b"MOD\0" and ver == 212 and nb == 25 and nm == 15
    size, _, _ng, ob, _og, _omat, omesh, ovb, oib, end = struct.unpack_from(
        "<10I", d, 24
    )
    p = ob + 24 * nb
    mesh_list = []
    for i in range(nm):
        offset = omesh + 48 * i
        head = d[offset : offset + 48]
        draw, count, flags, layout, start, stream, _, index, length = (
            struct.unpack_from("<HH7I", head)
        )
        mesh_list.append(
            {
                "raw": head,
                "drawMode": draw,
                "numVertices": count,
                "group": flags & 4095,
                "material": (flags >> 12) & 4095,
                "lod": flags >> 24,
                "visible": layout & 1,
                "weights": (layout >> 3) & 31,
                "stride": (layout >> 16) & 255,
                "vertexStart": start,
                "streamOff": stream,
                "indexStart": index,
                "numIndices": length,
                "envelopes": head[37],
                "meshIndex": struct.unpack_from("<H", head, 38)[0],
            }
        )
    return {
        "bones": nb,
        "vertices": nv,
        "indices": ni,
        "dataEnd": end,
        "mesh_list": mesh_list,
        "offsets": {"meshes": omesh, "vb": ovb},
        "vb": d[ovb : ovb + size],
        "ib": d[oib : oib + 2 * ni],
        "envelopes_off": omesh + 48 * nm,
        "envCount": struct.unpack_from("<I", d, 128)[0],
        "rig": d[ob:omesh],
        "metadata": d[64:128],
        "parents": [d[ob + 24 * i + 1] for i in range(nb)],
        "local": np.frombuffer(d, "<f4", 16 * nb, p).astype(float).reshape(nb, 4, 4),
        "invbind": np.frombuffer(d, "<f4", 16 * nb, p + 64 * nb)
        .astype(float)
        .reshape(nb, 4, 4),
    }


def build(source, model_path, hd, out):
    if not __debug__:
        raise RuntimeError("Run without -O to enable mesh validation")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    checked(source, GU_SHA)
    raw = checked(model_path, WORLD_SHA)
    for suffix, expected in TEXTURES.items():
        path = hd / ("em011_00" + suffix + ".tex")
        checked(path, expected)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "player"))
    import play
    from geometry import faces

    tex = play.codec()
    arc = play.arc
    original = GU_SHA
    entries = arc.read(source)

    def find(name, kind):
        return next(
            k
            for k in entries
            if k[0].startswith("enemy")
            and k[0].split("\\")[-1] == name
            and k[1] == kind
        )

    key = find("em011_00_BM", 0x241F5DEB)
    body = find("em011_00", 0x58A15856)
    m = parse(entries[body])
    world = []
    for i, bone in enumerate(m["parents"]):
        local = np.array(m["local"][i]).reshape(4, 4)
        world.append(local if i == 0 else local @ world[bone])
    ibm = np.array(m["invbind"]).reshape(-1, 4, 4)
    base = ibm[0]
    error = np.max(np.abs(ibm @ world - base))
    assert error < 0.001

    def readmesh(i, m):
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
        assert wt.min() > -0.001 and j.max() < 25 and j.min() >= 0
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

    bo, _go, _ma, me, vo, fo = struct.unpack_from("<6Q", raw, 48)
    nb, nm, _nmat = struct.unpack_from("<3H", raw, 6)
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

    def image(name):
        data = (hd / ("em011_00" + name + ".tex")).read_bytes()
        w, h, _, fmt = struct.unpack_from("<4I", data, 24)
        offset = struct.unpack_from("<Q", data, 184)[0]
        return Image.frombytes(
            "RGBA", (w, h), data[offset:], "bcn", (1 if fmt == 23 else 7,)
        )

    # Fit World bones to GU in the rest pose. Collapse the secondary mane and tail chains.
    mapping = {
        0: 0,
        1: 10,
        2: 10,
        3: 11,
        4: 12,
        5: 12,
        6: 13,
        7: 13,
        8: 13,
        9: 13,
        10: 13,
    }
    for i in range(11, 23):
        mapping[i] = 13 if i < 15 else 12 if i < 19 else 11
    for start, dst in [(23, 17), (32, 21), (41, 6), (50, 2)]:
        for k in range(9):
            mapping[start + k] = dst + min(k, 3)
    for i in range(59, 64):
        mapping[i] = 1

    def pose(i):
        p, no, uv, j, wt, f = get(i)
        q = np.zeros_like(p)
        normal = np.zeros_like(p)
        weights = np.zeros((len(p), 25))
        for b in np.unique(j[wt > 0]):
            slot = mapping[b]
            alpha = (wt * (j == b)).sum(1)
            weights[:, slot] += alpha
            rot = np.eye(3)
            if 23 <= b <= 58:
                start = 23 + 9 * ((b - 23) // 9)
                anchor = min(b, start + 3)
                rot = mi[anchor, :3, :3]
                v = (p - wc[anchor]) @ rot * 0.415 + world[slot][3, :3]
            elif b >= 59:
                v = (p - wc[60]) * 0.385 + world[1][3, :3]
            elif b <= 2:
                v = p * [0.415, 0.415, 0.37] + [0, -5, -20]
            elif b == 3:
                v = (p - wc[3]) * 0.415 + world[11][3, :3]
            elif 15 <= b <= 22:
                anchor = 5 if b <= 18 else 4
                v = (
                    (p - wc[anchor]) * 0.40
                    + world[12][3, :3]
                    + [0, 0, 7 if anchor == 5 else -6]
                )
            elif b in (4, 5):
                v = (p - wc[b]) * 0.4 + world[12][3, :3] + [0, 0, (-6 if b == 4 else 7)]
            else:
                v = (p - wc[6]) * 0.38 + world[13][3, :3]
            q += v * alpha[:, None]
            normal += no @ rot * alpha[:, None]
        # Keep foot soles on the GU ground plane. Preserve torso width.
        lower = np.clip((-q[:, 1] - 70) / 15, 0, 1)
        q[:, 1] += lower * np.where(q[:, 2] > 0, -2.08, 4.02)
        q[:, 0] = np.sign(q[:, 0]) * np.interp(
            abs(q[:, 0]), [0, 20, 46.3], [0, 20, 31.42]
        )
        q[:, 2] *= 0.9996
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        joints = np.argsort(-weights, axis=1)[:, :4]
        wt = np.take_along_axis(weights, joints, axis=1)
        joints[wt == 0] = 0
        assert np.allclose(wt.sum(1), 1)
        return q, normal, uv, joints, wt, f

    ids = [*range(4, 66), 71, 75, 76, 77, 78]
    allparts = {i: pose(i) for i in ids}
    layouts = {
        "_BM": ((0, 0), (2048, 2048)),
        "_eye_BM": ((2048, 0), (256, 256)),
        "_heir_BM": ((0, 2048), (4096, 1024)),
    }

    def atlas():
        sheet = Image.new("RGBA", (4096, 4096), (122, 146, 156, 255))
        for label, (xy, size) in layouts.items():
            im = image(label)
            assert im.size == size
            if label != "_heir_BM":
                im.putalpha(255)
            sheet.paste(im, xy)
        sheet.paste(Image.fromarray(tex.decode(entries[key])), (3072, 3584))
        return sheet

    def packed(i):
        p, n, uv, j, w, f = allparts[i]
        xy, size = layouts["_heir_BM" if i < 66 else "_eye_BM" if i == 71 else "_BM"]
        return p, n, (uv.clip(0.0005, 0.9995) * size + xy) / 4096, j, w, f

    def subset(i, mask=None):
        p, n, u, j, w, f = packed(i)
        if mask is not None:
            f = f[mask]
        idx, fi = np.unique(f.flatten(), return_inverse=True)
        return p[idx], n[idx], u[idx], j[idx], w[idx], fi.reshape(-1, 3)

    def join(*meshes):
        ids = []
        l = 0
        for x in meshes:
            ids.append(x[-1] + l)
            l += len(x[0])
        return tuple(np.vstack(a) for a in zip(*meshes))[:-1] + (np.vstack(ids),)

    # Keep GU material and visibility groups. World 75 is the socket, 78 is the removable horn.
    replace = {
        1: join(subset(4), subset(5)),
        2: join(*map(subset, range(6, 24))),
        4: subset(71),
        6: join(*map(subset, range(24, 45))),
        7: join(*map(subset, range(45, 66))),
        10: subset(77),
        13: join(subset(75), subset(76)),
        14: subset(78),
    }

    def fracture():
        # Same damage surface as the World socket; GU group 2 only draws it after the horn breaks.
        p, n, uv, j, w, f = pose(94)
        # Connected island on the World damage texture, seeded at its top vertex.
        ids = {int(np.linalg.norm(uv - [0.832, 0.01], axis=1).argmin())}
        while True:
            select = np.isin(f, list(ids)).any(1)
            expanded = set(f[select].ravel())
            if expanded == ids:
                break
            ids = expanded
        idx, fi = np.unique(f[select].ravel(), return_inverse=True)
        assert len(idx) == 28 and select.sum() == 26
        cap = p[idx]
        faces = fi.reshape(-1, 3)
        assert (
            np.linalg.norm(cap[:, None] - packed(75)[0][None, :, :], axis=2)
            .min(1)
            .max()
            < 0.001
        )
        # Tiny outward bias avoids coincident triangles after GU vertex quantization.
        triangles = cap[faces]
        normal = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        ).sum(0)
        normal /= np.linalg.norm(normal)
        cap = cap + normal * 0.045
        return cap, n[idx], (uv[idx] * 1024 + [2048, 512]) / 4096, j[idx], w[idx], faces

    replace[3] = fracture()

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
        rigid = i in (3, 4, 10, 14)
        width = m["mesh_list"][i]["stride"] if i != 1 else 40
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
            assert np.all(j[:, 0] == 13)
            buf[:, 6] = 13
            buf[:, 16:20].view("<f2")[:] = u
        else:
            buf[:, 6:8].view("<i2")[:, 0] = np.rint(w[:, 0] * 32767)
            buf[:, 16:20] = np.where(w == 0, j[:, :1], j)
            buf[:, 20:24].view("<f2")[:] = u
            buf[:, 24:28].view("<f2")[:] = w[:, 1:3]
        if width != 28:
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
                template = {1: 2, 7: 6, 13: 12}.get(i, i)
                for begin, end in [(8, 12), (20, 24)]:
                    head[begin:end] = m["mesh_list"][template]["raw"][begin:end]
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
                if i in (3, 11, 12):
                    for off in (
                        [16] if stride == 20 else [16, 28] if stride == 32 else [20, 36]
                    ):
                        uv = vv[:, off : off + 4].view("<f2")
                        uv[:] = [0.75, 0.875] + [0.25, 0.125] * uv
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

    def clip(a):
        return np.rint(a).clip(0, 255).astype("u1")

    def curve(a, x, y):
        return np.interp(a, x, y).astype("f4")

    def horn_area():
        im = Image.new("L", (2048, 2048))
        d = ImageDraw.Draw(im)
        for i in (75, 78):
            _p, _n, uv, _j, _w, f = get(i)
            for tri in (uv[f] * 2048).astype(int):
                d.polygon(tri.flatten().tolist(), fill=255)
        return (
            np.array(
                im.filter(ImageFilter.MaxFilter(7)).filter(
                    ImageFilter.GaussianBlur(1.2)
                ),
                dtype="f4",
            )
            / 255
        )

    def cap_color():
        # Use the existing GU fracture pattern, rotating its long axis to the World UV island.
        y, x = np.mgrid[:1024, :1024]
        a = (y - 300) / 288
        b = (x - 888 - 28 * a) / 132
        r = np.sqrt(a * a + b * b)
        q = 1 / np.maximum(1, r / 0.91)
        gx = 806 + (65 * a + 29 * b) * q
        gy = 253 + (-33 * a + 41 * b) * q
        ref = tex.decode(entries[key])[gy.astype(int), gx.astype(int), :3].astype("f4")
        detail = np.asarray(image("_damage_EM").resize((1024, 1024)), dtype="f4")[
            :, :, 0
        ]
        bright = np.exp(-2.7 * r * r)
        rgb = ref * [0.73, 0.92, 1.04] + (detail[:, :, None] - 120) * [0.06, 0.13, 0.05]
        rgb += bright[:, :, None] * [13, 36, 30]
        rgb[:, :, 2] = np.maximum(rgb[:, :, 2], 154 + 101 * bright)
        rgb[:, :, 1] = np.maximum(rgb[:, :, 1], 30 + 58 * bright)
        rgb[:, :, 0] = np.minimum(rgb[:, :, 0], 72)
        return clip(rgb)

    def paint():
        im = atlas()
        mask = Image.new("L", im.size, 76)
        region = horn_area()
        # Work from original World sources to avoid a second BC compression pass.
        src = np.array(image("_BM"), dtype="f4")[:, :, :3]
        lum = src @ np.array([0.25, 0.6, 0.15], dtype="f4")
        value = curve(
            lum,
            [0, 35, 60, 90, 120, 155, 190, 226, 255],
            [4, 41, 80, 137, 182, 214, 232, 246, 254],
        )
        rgb = value[:, :, None] + (src - lum[:, :, None]) * 0.93
        rgb += np.array([-3, 2, 7], dtype="f4")
        # Keep the warmer belly and narrow dark dorsal stripes.
        warm = np.clip((src[:, :, 0] - src[:, :, 2] + 3) / 22, 0, 1)
        rgb += warm[:, :, None] * [6, 2, -6]
        horn_l = curve(lum, [0, 52, 86, 125, 168, 255], [5, 68, 118, 171, 211, 251])
        horn = horn_l[:, :, None] + (src - lum[:, :, None]) * 1.05 + [-8, 1, 21]
        rgb += (horn - rgb) * region[:, :, None]
        im.paste(Image.fromarray(clip(rgb)), (0, 0))
        em = np.asarray(image("_EM"), dtype="f4")[:, :, 0]
        body_mask = curve(
            lum, [0, 60, 110, 160, 255], [26, 40, 74, 102, 146]
        ) + 0.22 * (em - 120)
        body_mask += region * (np.clip(horn_l * 0.72 + 28, 76, 191) - body_mask)
        mask.paste(Image.fromarray(clip(body_mask)), (0, 0))
        hair = image("_heir_BM")
        src = np.asarray(hair, dtype="f4")[:, :, :3]
        lum = src @ np.array([0.25, 0.6, 0.15], dtype="f4")
        value = curve(
            lum,
            [0, 48, 95, 125, 151, 174, 196, 255],
            [16, 98, 175, 208, 229, 243, 251, 255],
        )
        rgb = value[:, :, None] + (src - lum[:, :, None]) * 0.51 + [0, 2, 5]
        lit = Image.fromarray(clip(rgb))
        lit.putalpha(hair.getchannel("A"))
        im.paste(lit, (0, 2048))
        em = np.asarray(image("_heir_EM"), dtype="f4")[:, :, 0]
        mask.paste(
            Image.fromarray(
                clip(np.clip(99 + 0.082 * em + 0.09 * (lum - 138), 80, 130))
            ),
            (0, 2048),
        )
        im.paste(Image.fromarray(cap_color()), (2048, 512))
        mask.paste(
            Image.fromarray(
                tex.decode(entries[find("em011_00_NM_MIRROR+A", 0x241F5DEB)])[:, :, 0]
            ),
            (3072, 3584),
        )
        return im, mask

    def normal_map():
        nm = Image.new("RGBA", (4096, 4096), (128, 128, 0, 255))
        for label, (xy, size) in layouts.items():
            srcnm = (
                hd / ("em011_00" + label.replace("_BM", "_NM") + ".tex")
            ).read_bytes()
            w, h, _, fmt = struct.unpack_from("<4I", srcnm, 24)
            assert (w, h * 2) == size and fmt == 26
            pos = struct.unpack_from("<Q", srcnm, 184)[0]
            nm.paste(
                Image.frombytes("RGB", (w, h), srcnm[pos:], "bcn", (5,)).resize(size),
                xy,
            )

        k = find("em011_00_NM_MIRROR", 0x241F5DEB)
        nm.paste(Image.fromarray(tex.decode(entries[k])), (3072, 3584))
        return nm

    def validate(patch):
        model = parse(patch[body])
        assert all(model[k] == m[k] for k in ["rig", "metadata"])
        assert model["dataEnd"] + 4 == len(patch[body])
        assert model["envCount"] == sum(w["envelopes"] for w in model["mesh_list"])
        assert model["vertices"] == sum(w["numVertices"] for w in model["mesh_list"])
        assert model["indices"] == sum(w["numIndices"] + 1 for w in model["mesh_list"])
        for x, y in zip(model["mesh_list"], m["mesh_list"]):
            assert all(
                x[k] == y[k]
                for k in [
                    "group",
                    "material",
                    "drawMode",
                    "meshIndex",
                    "visible",
                    "lod",
                ]
            )
            ix = np.frombuffer(
                model["ib"], "<u2", x["numIndices"] + 1, x["indexStart"] * 2
            )
            assert ix[-1] == 65535 and ix[ix != 65535].max() < x["numVertices"]
        read = {i: readmesh(i, model) for i in replace}
        for i, (p, n, u, j, w, f) in read.items():
            q, _nn, uv, jj, ww, ff = replace[i]
            assert np.array_equal(f, ff) and np.max(abs(p - q)) < 0.004
            assert np.max(abs(u - uv)) < 0.0005
            for b in np.unique(jj):
                assert (
                    np.max(abs(((j == b) * w).sum(1) - ((jj == b) * ww).sum(1))) < 0.001
                )
        return {
            "bones": model["bones"],
            "vertices": model["vertices"],
            "modified_mesh_slots": sorted(read),
            "converted_triangles": sum(len(x[-1]) for x in read.values()),
            "normal_state_triangles": sum(
                len(x[-1]) for x in [v for i, v in read.items() if i not in (3, 10)]
            ),
            "indices": model["indices"],
            "max_position_error": max(
                float(np.abs(read[i][0] - replace[i][0]).max()) for i in read
            ),
        }

    patch = {body: rebuild()}
    im, mask = paint()
    for suffix, data, fmt in [
        ("_BM", im, "bc3"),
        ("_NM_MIRROR", normal_map(), "bc5"),
        ("_NM_MIRROR+A", mask.convert("RGBA"), "bc4"),
    ]:
        k = find("em011_00" + suffix, 0x241F5DEB)
        patch[k] = tex.encode_gu(np.asarray(data), fmt, 13)
        assert tex.parse(patch[k])["fmt"] == tex.parse(entries[k])["fmt"]
    assert arc.verify(entries, patch) == 4
    out.mkdir(parents=True)
    candidate = out / "em011_00.arc"
    arc.write(candidate, patch)
    recovered = arc.read(candidate)
    assert recovered == patch
    report = validate(recovered)
    digest = sha(candidate.read_bytes())
    label = "KirinSilver-" + digest[:16]
    target = out / label / "romfs/nativeNX/partial" / label / "arc/enemy/em011_00.arc"
    target.parent.mkdir(parents=True)
    assert sha(source.read_bytes()) == original
    candidate.rename(target)
    report.update(
        base=original,
        mod3=sha(raw),
        arc=digest,
        staged=target.relative_to(out).as_posix(),
    )
    (out / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gu", "model", "textures", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.gu, args.model, args.textures, args.out)


if __name__ == "__main__":
    main()
