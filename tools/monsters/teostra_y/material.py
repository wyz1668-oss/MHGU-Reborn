"""Build the GU maps, then repaint the membrane and the forearm ridge."""

import struct

import cv2
import numpy as np
from PIL import Image
from projection import trace


def patch_rgb(tex, base, im, mask):
    """Replace only BC3 colour blocks covered by the mask, preserving alpha."""
    out = bytearray(base)
    for (w, h, bpp, bh, off, size), m in zip(
        tex.gu_layout(4096, 4096, 13, "bc3"), tex.mip_chain(im, 13)
    ):
        if w < 8:
            break
        active = mask.reshape(h, 4, w, 4).max((1, 3)) > 0
        pos = 72 + off + tex.bl_offsets(w, h, bpp, bh)[active, None] + np.arange(8, 16)
        np.frombuffer(out, "u1")[pos] = tex.bc_encode(m, "bc3").reshape(h, w, bpp)[
            active, 8:
        ]
        mask = cv2.resize(mask, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
    v = tex.decode(bytes(out))
    assert np.array_equal(v[:, :, 3], tex.decode(base)[:, :, 3])
    return bytes(out)


def textures(entries, find, key, tex, hd, motion, rig, packed, replace):
    def image(name):
        data = (hd / ("em027_00" + name + ".tex")).read_bytes()
        w, h, _, fmt = struct.unpack_from("<4I", data, 24)
        offset = struct.unpack_from("<Q", data, 184)[0]
        return Image.frombytes(
            "RGBA", (w, h), data[offset:], "bcn", (1 if fmt == 23 else 7,)
        )

    def atlas():
        sheet = Image.new("RGBA", (4096, 4096), (97, 35, 25, 255))
        for label, xy, size in [
            ("_BML", (0, 0), (3072, 3072)),
            ("_eye_BML", (3072, 0), (512, 512)),
            ("_hair_BM", (3072, 512), (1024, 512)),
        ]:
            im = image(label).resize(size, Image.Resampling.LANCZOS)
            if label != "_hair_BM":
                im.putalpha(255)
            sheet.paste(im, xy)
        sheet.paste(Image.fromarray(tex.decode(entries[key])), (3072, 3072))
        return sheet

    def norm(label, size):
        data = (hd / ("em027_00" + label + ".tex")).read_bytes()
        w, h, _, fmt = struct.unpack_from("<4I", data, 24)
        assert fmt == 26
        pos = struct.unpack_from("<Q", data, 184)[0]
        return Image.frombytes("RGB", (w, h), data[pos:], "bcn", (5,)).resize(size)

    def u8(x):
        return np.rint(x).clip(0, 255).astype("u1")

    def paint():
        im = atlas()
        nm = Image.new("RGBA", im.size, (128, 128, 0, 255))
        mask = Image.new("L", im.size, 50)
        for label, box in [
            ("_NM", (0, 0, 3072, 3072)),
            ("_hair_NM", (3072, 512, 4096, 1024)),
            ("_eye_NM", (3072, 0, 3584, 512)),
        ]:
            x, y, b, r = box
            nm.paste(norm(label, (b - x, r - y)), (x, y))
        # Preserve the black scale gaps. Give the warmer plates a stronger red response.
        em = np.asarray(image("_EM").resize((3072, 3072)))[:, :, 0].copy()
        for y in range(0, 3072, 256):
            a = np.array(im.crop((0, y, 3072, y + 256)), dtype="f4")
            r, g, b = a[:, :, :3].transpose(2, 0, 1).copy()
            red = np.clip((r - g - 7) / 53, 0, 1)
            a[:, :, 0] = (
                np.interp(
                    r, [0, 35, 72, 105, 142, 195, 255], [0, 37, 84, 128, 171, 213, 255]
                )
                + red * 8
            )
            a[:, :, 1] = g * (1.19 - 0.14 * red)
            a[:, :, 2] = b * (1.15 - 0.13 * red)
            im.paste(Image.fromarray(u8(a)), (0, y))
            mask.paste(
                Image.fromarray(
                    u8(np.clip(49 + 0.27 * em[y : y + 256] + 0.24 * r, 50, 138))
                ),
                (0, y),
            )
        a = np.array(im.crop((3072, 512, 4096, 1024)), dtype="f4")
        r, g, b = a[:, :, :3].transpose(2, 0, 1).copy()
        gold = np.clip((g - b - 16) / 9, 0, 1) * np.clip((g - 73) / 19, 0, 1)
        a[:, :, 0] = np.interp(
            r, [0, 72, 99, 117, 133, 160, 255], [0, 70, 110, 151, 178, 213, 255]
        )
        a[:, :, 1] = g * (0.89 + 0.39 * gold)
        a[:, :, 2] = b * (0.88 + 0.10 * gold)
        im.paste(Image.fromarray(u8(a)), (3072, 512))
        mask.paste(Image.fromarray(u8(62 + 0.2 * r)), (3072, 512))
        maps = {}
        for x, suffix, fmt in [
            (im, "_BM", "bc3"),
            (nm, "_NM_MIRROR", "bc5"),
            (mask.convert("RGBA"), "_NM_MIRROR+A", "bc4"),
        ]:
            k = find("em027_00" + suffix, 0x241F5DEB)
            x.paste(Image.fromarray(tex.decode(entries[k])), (3072, 3072))
            data = tex.encode_gu(np.asarray(x), fmt, 13)
            assert tex.parse(data)["fmt"] == tex.parse(entries[k])["fmt"]
            maps[k] = data
            print(suffix, len(data), flush=True)
        return maps

    def membrane(base):
        wing, keep = np.zeros((2, 4096, 4096), "u1")
        for p, n, u, j, w, f in replace.values():
            q = np.rint(u * 4096).astype("i4")
            power = (w * np.isin(j, range(23, 31))).sum(1)
            mask = (power[f].mean(1) > 0.78) & (np.abs(p[f, 0]).mean(1) > 165)
            for face, flag in zip(q[f], mask):
                cv2.fillConvexPoly(wing if flag else keep, face, 255)
        mask = cv2.dilate(wing, np.ones((7, 7), "u1"))
        mask[keep > 0] = 0
        mask = cv2.GaussianBlur(mask, (17, 17), 3)
        mask[keep > 0] = 0
        im = tex.decode(base).copy()
        orig = np.asarray(atlas())
        for y in range(0, 4096, 256):
            sl = np.s_[y : y + 256, :4096, :3]
            m = mask[y : y + 256, :, None].astype("f4") / 255
            im[sl] = np.rint(im[sl] * (1 - m) + orig[sl] * m)
        return patch_rgb(tex, base, im, mask)

    def ridge(base):
        im = tex.decode(base).copy()
        x, y, ids = trace(rig, packed, motion, im)
        mask = np.zeros(im.shape[:2], "u1")
        orig = np.array(atlas())
        for k, (pts, gain) in enumerate(
            [
                (
                    [
                        (42, 238),
                        (63, 158),
                        (59, 96),
                        (73, 66),
                        (114, 54),
                        (320, 54),
                        (530, 53),
                        (634, 65),
                        (777, 96),
                        (855, 130),
                        (756, 115),
                        (565, 91),
                        (463, 83),
                        (343, 95),
                        (158, 130),
                        (115, 108),
                        (110, 150),
                        (60, 243),
                    ],
                    (1.31, 1.29, 1.23),
                ),
                (
                    [
                        (217, 62),
                        (271, 54),
                        (320, 59),
                        (345, 76),
                        (316, 97),
                        (236, 106),
                        (204, 98),
                    ],
                    (1.16, 1.17, 1.08),
                ),
            ]
        ):
            sel = cv2.fillPoly(
                np.zeros(x.shape, "u1"), [np.int32(pts) + [210, 210]], 1
            ).astype(bool) & np.isin(ids, [7, 11])
            m = np.zeros_like(mask)
            m[y[sel], x[sel]] = 255
            m = cv2.dilate(m, np.ones((13, 13), "u1"))
            m = cv2.GaussianBlur(m, (25, 25), 5)
            active = m > 0
            vals = (im if k else orig)[active, :3].astype("f4")
            delta = (vals * np.float32(gain) - vals - 3) * (m[active, None] / 255)
            im[active, :3] = np.rint(im[active, :3] + delta).clip(0, 255)
            mask = np.maximum(m, mask)
        return patch_rgb(tex, base, im, mask)

    maps = paint()
    maps[key] = ridge(membrane(maps[key]))
    return maps
