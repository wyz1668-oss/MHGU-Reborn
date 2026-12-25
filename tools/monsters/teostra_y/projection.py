"""Map the two hand-drawn ridge masks to visible texels in a World side pose."""

import struct

import numpy as np


def trace(rig, packed, motion, texels):
    get, active, bones, ml, mi = rig
    # Only clip 1's base channels are used. No animation playback or export.
    data = motion.read_bytes()
    header = struct.unpack_from("<Q", data, 24)[0]
    off, count = struct.unpack_from("<Qi", data, header)
    channels = [
        struct.unpack_from("<4BifiQ4fQ", data, off + 48 * i) for i in range(count)
    ]

    def matrix(q):
        x, y, z, w = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
                [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
            ]
        )

    def calc(c):
        loc = ml.copy()
        idx = {b[0]: i for i, b in enumerate(bones)}
        for k in c:
            if k[4] not in idx:
                continue
            i = idx[k[4]]
            if k[1] == 0:
                loc[i, :3, :3] = matrix(k[8:12])
            if k[1] == 1:
                loc[i, 3, :3] = k[8:11]
            if k[1] == 2:
                loc[i, :3, :3] *= np.array(k[8:11])[:, None]
        for i, b in enumerate(bones):
            if b[1] != 255:
                loc[i] = loc[i] @ loc[b[1]]
        return loc

    def skin(mesh, M):
        p, n, u, j, w, f = mesh
        mats = np.einsum("nk,nkij->nij", w, M[j])
        return (
            np.einsum("ni,nij->nj", p, mats[:, :3, :3]) + mats[:, 3, :3],
            np.einsum("ni,nij->nj", n, mats[:, :3, :3]),
            u,
            j,
            w,
            f,
        )

    M = mi @ calc(channels)
    parts = {i: skin((*get(i)[:2], packed(i)[2], *get(i)[3:]), M) for i in active}
    angle, el, W, H = np.pi * 0.5, 0.085, 1800, 1100
    xx, yy, midmap = np.full((3, H, W), -1, "i4")
    c, s = np.cos(angle), np.sin(angle)
    forward = np.array([s * np.cos(el), np.sin(el), c * np.cos(el)])
    right = np.array([c, 0, -s])
    mat = np.stack((right, np.cross(right, forward), forward), 1)
    mesh = [(p @ mat, no, uv, f) for i, (p, no, uv, j, wt, f) in parts.items()]
    allp = np.vstack([p for p, *_ in mesh])
    center = (allp.min(0) + allp.max(0)) / 2
    scale = 0.94 * min(np.array([W, H]) / np.ptp(allp, axis=0)[:2])
    buf = np.full((H, W), -1e6)
    for mid, (p, no, uv, faceset) in zip(parts, mesh):
        pos = (p - center) * scale + [W / 2, H / 2, 0]
        for tri in faceset:
            q = pos[tri]
            a, b, d = q[:, :2]
            lo = np.ceil(q.min(0)[:2]).astype(int)
            hi = np.floor(q.max(0)[:2]).astype(int)
            e = b - a
            g = d - a
            det = e[0] * g[1] - e[1] * g[0]
            if abs(det) < 0.01 or (hi < lo).any():
                continue
            y, x = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            u = ((x - a[0]) * g[1] - (y - a[1]) * g[0]) / det
            v = (e[0] * (y - a[1]) - e[1] * (x - a[0])) / det
            bary = np.stack([1 - u - v, u, v], -1)
            z = bary @ q[:, 2]
            ok = (bary.min(2) >= -1e-6) & (z > buf[y, x])
            if not ok.any():
                continue
            y, x = y[ok], x[ok]
            bc = bary[ok]
            tx, ty = ((bc @ uv[tri] * len(texels)).astype(int) % len(texels)).T
            color = texels[ty, tx]
            keep = color[:, 3] > 80
            buf[y[keep], x[keep]] = z[ok][keep]

            y, x = y[keep], x[keep]
            xx[y, x] = tx[keep]
            yy[y, x] = ty[keep]
            midmap[y, x] = mid
    return xx, yy, midmap
