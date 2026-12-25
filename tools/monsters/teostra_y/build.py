"""Build the Teostra Y partial ARC from local inputs. No installation or launch."""

import argparse
import hashlib
import sys
from pathlib import Path

EXPECTED = {
    "em027_00.arc": "4a0b66dab6c4c7de86b6189e8c3778c0070faa108e3d3dc39b90d95e3fdeeb46",
    "em027_00.mod3": "a163b3cc82d146b770d1a63763f4e58599b681c9b9815a6167b50c34df650896",
    "em027_00.lmt": "dd2b9aff581245a3c96f727d0397d745c669ca01aac497f2b690ee590a64828d",
    "em027_00_BML.tex": "348700620658667bb501ab9a71783db35e2aa7299457aadf4fd115b3211f8339",
    "em027_00_hair_BM.tex": "142ae3f5e62c310103aad5714c0b453b924fc06243bb2c7800c17d3aeeb0a73b",
    "em027_00_eye_BML.tex": "04cd083df64bf1eaae12015b185e0e4d850d4fb3422855b2342155fe3af0ec43",
    "em027_00_NM.tex": "05cfcde5c37609c6dda7f129919448617c06a1cedade877e37656c9c3e746cff",
    "em027_00_hair_NM.tex": "d2118e0ee1ab3269d61a35ef877fd6d69d7686e078af6c1e41af7f2d85c13aff",
    "em027_00_eye_NM.tex": "6a02469b255088bc0e5e69fcfe8a8bd987bc451eea16cb135bd6e89d3e723365",
    "em027_00_EM.tex": "7c3eee1f2df3f8907e2f339870906a2c7f8a0aeec3992e7b94e680c114ac9f9b",
}


def validate(gu, model, motion, hd, output):
    if output.exists():
        raise FileExistsError(output)
    if output.name != "em027_00.arc":
        raise ValueError("Output filename must be em027_00.arc")
    inputs = {"em027_00.arc": gu, "em027_00.mod3": model, "em027_00.lmt": motion}
    for name, digest in EXPECTED.items():
        path = inputs.get(name, hd / name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unsupported input for {name}: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, help_text in [
        ("gu", "Original GU em027_00.arc"),
        ("model", "World em027_00.mod3"),
        ("motion", "World em027_00.lmt"),
        ("hd", "High resolution texture directory"),
        ("output", "New partial ARC path"),
    ]:
        parser.add_argument("--" + arg, type=Path, required=True, help=help_text)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable geometry checks")
    validate(**vars(args))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "player"))
    import play
    from material import textures
    from model import assemble

    entries = play.arc.read(args.gu)
    tex = play.codec()
    patch = assemble(entries, args.model, args.motion, args.hd, tex, textures)
    if play.arc.verify(entries, patch) != 5:
        raise ValueError("Expected two models and three textures")
    play.arc.write(args.output, patch)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
