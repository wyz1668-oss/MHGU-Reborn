"""Warp the wing in bind space and interpolate GU weights on both sides."""

import numpy as np


def shape_wings(parts, replace):
    def ease(t):
        t = t.clip(0, 1)
        return t * t * (3 - 2 * t)

    # x,z in converted World mesh and in GU bind space
    anchors = np.array(
        [
            [90, 270, 90, 270],
            [140, 115, 143, 115],
            [140, -150, 140, -150],
            [215, 217, 277, 233],
            [235, 270, 356, 274],
            [290, 320, 488, 300],
            [380, 331, 646, 281],
            [407, 382, 710, 299],
            [315, 475, 615, 448],
            [443, 417, 777, 256],
            [555, 372, 782, 99],
            [645, 265, 796, -7],
            [749, 190, 789, -119],
            [870, 55, 756, -318],
            [752, 54, 684, -222],
            [612, 23, 578, -116],
            [555, -18, 512, -95],
            [449, -120, 446, -151],
            [350, -150, 350, -157],
            [300, 55, 350, 68],
            [450, 170, 572, 99],
            [500, 300, 656, 149],
            [245, -150, 245, -150],
        ],
        float,
    )
    srcp = anchors[:, :2] / 500

    def basis(p):
        d = ((p[:, None] - srcp) ** 2).sum(2)
        return np.c_[d * np.log(d + 1e-10), p, np.ones(len(p))]

    A = basis(srcp)
    coeff = np.linalg.solve(
        np.vstack((A, np.c_[A[:, -3:].T, np.zeros((3, 3))]))
        + np.diag([0.034] * len(A) + [0] * 3),
        np.vstack((anchors[:, 2:] - anchors[:, :2], np.zeros((3, 2)))),
    )

    def warp(p):
        x, y, z = p.T
        a = abs(x)
        d = basis(np.c_[a, z] / 500) @ coeff
        q = (
            np.c_[a, z]
            + d * ease((a - 100) / 132)[:, None] * ease((z + 314) / 158)[:, None]
        )
        # Lower the raised inner trailing edge while leaving wrist and outer finger unchanged.
        q[:, 1] += (
            77 * ease((a - 140) / 138) * ease((578 - a) / 226) * ease((177 - z) / 285)
        )

        # Roll the leading edge, fading at the wrist and wing tip.
        X = q[:, 0] - 732
        Y = y - 44
        phi = (
            -0.34
            * ease((212 - np.hypot(X, Y)) / 135)
            * ease((q[:, 1] + 102) / 205)
            * ease((410 - q[:, 1]) / 134)
        )
        c, s = np.cos(phi), np.sin(phi)
        return np.c_[np.sign(x) * (732 + c * X - s * Y), 44 + s * X + c * Y, q[:, 1]]

    # interpolate GU wing weights in the flat wing plane
    Q = []
    V = []
    for slot in (22, 23, 24):
        p, _, _, j, w, _ = parts[slot]
        sel = (j[:, 0] >= 23) & (j[:, 0] <= 26)
        Q.extend(p[sel][:, [0, 2]])

        V.extend(
            np.stack([np.sum((j[sel] == b) * w[sel], 1) for b in range(23, 27)], 1)
        )
    Q = np.array(Q)
    V = np.array(V)
    V /= V.sum(1, keepdims=True)
    for slot in [15, 16, 21, 23, 24, 22, 25, 26]:
        p, n, _u, j, w, _f = replace[slot]
        W = (w * np.isin(j, range(23, 31))).sum(1)
        mask = (W > 0) & (abs(p[:, 0]) > 100)
        if not mask.any():
            continue
        v = p[mask]
        b = warp(v)
        deriv = np.stack([(warp(v + d) - b) * 100 for d in np.eye(3) * 0.01], 1)

        nn = np.linalg.solve(deriv, n[mask, :, None])[:, :, 0]
        n[mask] = nn / np.linalg.norm(nn, axis=1, keepdims=True).clip(1e-6)
        p[mask] = b
        for start, sg in [(23, 1), (27, -1)]:
            k = mask & (p[:, 0] * sg > 0) & (W > 0.99)
            if not k.any():
                continue
            D = np.zeros((k.sum(), 49))
            np.add.at(D, (np.arange(len(D))[:, None], j[k]), w[k])
            d = ((np.c_[abs(p[k, 0]), p[k, 2]][:, None] - Q) ** 2).sum(2)
            ratio = (1 + d / 6600) ** -3
            res = ratio @ V / ratio.sum(1)[:, None]
            ax = abs(p[k, 0])
            tail = ease((155 - p[k, 2]) / 187)
            main = tail * ease((ax - 234) / 130) * ease((695 - ax) / 204)
            res *= 1 - 0.34 * main[:, None]
            res[:, 1] += 0.34 * main
            mix = ease((abs(p[k, 0]) - 175) / 175)[:, None]
            part = D[:, start : start + 4]
            part[:] = part * (1 - mix) + mix * res * part.sum(1)[:, None]
            j[k] = np.argsort(-D, axis=1)[:, :4]
            w[k] = np.take_along_axis(D, j[k], axis=1)
            w[k] /= w[k].sum(1)[:, None]
            j[w == 0] = 0
        if slot in [22, 24]:
            ax = abs(p[:, 0])
            follow = (
                0.38
                * ease((ax - 140) / 78)
                * ease((393 - ax) / 160)
                * ease((101 - p[:, 2]) / 151)
            )
            sel = (follow > 0.001) & (W > 0.15)
            if sel.any():
                D = np.zeros((sel.sum(), 49))
                np.add.at(D, (np.arange(len(D))[:, None], j[sel]), w[sel])
                delta = np.maximum(0, follow[sel] - D[:, 0])
                D *= 1 - delta[:, None] / (1 - D[:, 0, None])
                D[:, 0] = np.maximum(follow[sel], (w[sel] * (j[sel] == 0)).sum(1))
                j[sel] = np.argsort(-D, axis=1)[:, :4]
                w[sel] = np.take_along_axis(D, j[sel], axis=1)
                w[sel] /= w[sel].sum(1)[:, None]
                j[w == 0] = 0

    def contour(sg, amount, outer, tip):
        for i in (15, 16, 21, 23, 24, 22, 25, 26):
            p, n, _u, j, w, _f = replace[i]
            x = p[:, 0] * sg
            k = (
                (x > 68)
                & (p[:, 2] < 170)
                & ((w * np.isin(j, np.arange(23, 31))).sum(1) > 0)
            )
            if not k.any():
                continue
            D = np.zeros((k.sum(), 49))
            np.add.at(D, (np.arange(len(D))[:, None], j[k]), w[k])
            ax = x[k]
            z = p[k, 2]
            idx = 24 if sg == 1 else 28
            fall = ease((120 - z) / 240)
            r = amount * ease((ax - 68) / 85) * ease((431 - ax) / 263) * fall
            change = D[:, idx] * r
            D[:, idx] -= change
            D[:, 0] += change
            h = (
                outer
                * ease((ax - 196) / 226)
                * ease((655 - ax) / 185)
                * ease((158 - z) / 239)
            )
            D[:, idx + 1] += D[:, idx] * h
            D[:, idx] *= 1 - h
            j[k] = np.argsort(-D, axis=1)[:, :4]
            w[k] = np.take_along_axis(D, j[k], axis=1)
            w[k] /= w[k].sum(1)[:, None]
            j[w == 0] = 0
            # Stretch only the free end and taper smoothly across the membrane.
            fac = ease((ax - 500) / 225)
            t = ((-z - 50) / 270).clip(0, 1)
            p[k, 2] -= tip * t * t * fac
            nn = n[k].copy()
            nn[:, 2] /= 1 + 2 * tip * t * fac / 270
            g = ((ax - 500) / 225).clip(0, 1)
            nn[:, 0] += sg * nn[:, 2] * tip * t * t * 6 * g * (1 - g) / 225
            n[k] = nn / np.linalg.norm(nn, axis=1, keepdims=True).clip(1e-7)

    def sweep(v):
        x, y, z = v.T
        a = abs(x)
        fac = ease((a - 325) / 340)
        tip = ((-z + 60) / 490).clip(0, 1)
        rim = ease((a - 533) / 157) * ease((465 - z) / 178) * ease((z + 304) / 213)
        lift = (88 - 72 * ease((82 - z) / 190)) * rim + 97 * ease(
            (a - 455) / 148
        ) * ease((z - 220) / 186)
        wrist = ease((a - 538) / 170) * ease((463 - z) / 130) * ease((z + 120) / 196)
        radius = wrist * (a - 746) * 0.24
        return np.c_[
            x + np.sign(x) * (lift + radius - 151 * tip * tip * fac),
            y + wrist * (0.38 * (y - 46) - 18),
            z - 32 * ease((a - 402) / 180) * ease((z - 310) / 135),
        ]

    def polish(sg):
        contour(sg, 0.58, 0.535, 107)
        for slot in (15, 16, 21, 23, 24, 22, 25, 26):
            p, n, _u, j, w, _f = replace[slot]
            k = (
                (sg * p[:, 0] > 325)
                & (p[:, 2] < 465)
                & ((w * np.isin(j, range(23, 31))).sum(1) > 0)
            )
            if not k.any():
                continue
            v = p[k]
            b = sweep(v)
            J = np.stack([(sweep(v + d) - b) * 100 for d in np.eye(3) * 0.01], 1)
            assert np.linalg.det(J).min() > 0.22
            nn = np.linalg.solve(J, n[k, :, None])[:, :, 0]
            n[k] = nn / np.linalg.norm(nn, axis=1, keepdims=True).clip(1e-7)
            p[k] = b

    for sg in (1, -1):
        polish(sg)
