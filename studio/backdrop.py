# SPDX-License-Identifier: Apache-2.0
"""Non-destructive Studio portrait candidates using the engine's local image editor."""

import base64
import io
import random
from pathlib import Path

from .builder import _http_json

COLORS = {
    "green": "green",
    "charcoal": "deep charcoal grey",
    "slate": "muted blue grey",
    "stone": "warm stone grey",
    "pearl": "light luminous pearl grey",
    "teal": "muted dark teal",
}

# Naming what is fake and what takes its place is what works: asked for "a photograph", the editor hardly
# changes a rendered face. Words for age (lines, spots) make a drawn face old.
REAL = (
    "RAW candid photograph, unretouched, 85mm f/4, ISO 400, film grain. "
    "Replace smooth rendered or drawn skin with real skin: visible pores, natural sheen, peach fuzz. "
    "Replace rendered hair or fur with real strands: loose flyaways, no glow. "
    "Replace glossy rendered clothes with real cloth: visible weave and wrinkles. "
    "Keep the exact face, expression, age, pose, framing, hair color and haircut, clothes and background. "
    "Markings and lights on the skin stay where they are, as bright as they are."
)


def make_real(engine: str, portrait: bytes, seed: int = 0):
    """The same character as a photograph. The live painter's eight steps leave skin smooth, sixteen do not,
    and from about thirty it turns rough."""
    real, seed = edit_reference(engine, portrait, REAL, seed, size=1024, steps=16, same_face=True)
    return _in_the_colors_of(portrait, real), seed


def _in_the_colors_of(portrait: bytes, real: bytes) -> bytes:
    """A photograph comes out darker than what it was made from. The two show the same picture, so one gain for
    each color, read from small copies, puts that right. Black stays black: lifted shadows look like a haze over
    the picture, and brown eyes turn green in it."""
    import numpy as np
    from PIL import Image

    def read(raw, side=0):
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            return np.asarray(im.resize((side, side), Image.BOX) if side else im, float)

    was, now = read(portrait, 32), read(real, 32)
    gain = (was.sum((0, 1)) + 1) / (now.sum((0, 1)) + 1)
    out = io.BytesIO()
    Image.fromarray((read(real) * gain.clip(0.8, 1.25)).clip(0, 255).round().astype("uint8")).save(out, format="PNG")
    return out.getvalue()


def edit_portrait(engine: str, portrait: bytes, color: str, seed: int = 0):
    if color not in COLORS:
        raise ValueError("Select a Studio backdrop")
    # Qwen Image 2.1 often interprets other colored "screens" as a
    # lighting change. For those, ask explicitly to replace everything
    # behind the person with an empty solid studio background.
    prompt = (
        "just the person in front of a green screen"
        if color == "green"
        else f"将人物背后的所有背景替换成纯色的{COLORS[color]}摄影棚背景。背景干净均匀，没有任何物体。保持人物原貌不变。"
    )
    raw, seed = edit_reference(engine, portrait, prompt, seed)
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as out:
        from .motion_review import backdrop_detail
        import numpy as np

        image = np.asarray(out.convert("RGB").resize((160, 160)), dtype="f")
        if backdrop_detail(image.mean(axis=2)) > 2.5:
            raise ValueError("Both sides of the portrait still look busy. Try a different backdrop or seed.")
        if color == "green":
            left, right = image[10:91, :19], image[10:91, -19:]
            for side in (left, right):
                r, g, b = np.median(side, axis=(0, 1))
                if g - max(r, b) < 35:
                    raise ValueError("The editor did not produce a green screen.")
    return raw, seed


def edit_reference(engine: str, portrait: bytes, prompt: str, seed: int = 0, *, size: int = 0, **options):
    from PIL import Image

    if not prompt.strip() or not 0 <= seed < 2**31:
        raise ValueError("Use a nonempty edit prompt and a nonnegative 31-bit seed")
    try:
        source = Image.open(io.BytesIO(portrait))
    except OSError as error:
        raise ValueError("Select a valid portrait image") from error
    with source as im:
        if im.width != im.height or im.width < 256:
            raise ValueError("Use a square head-and-shoulders portrait at least 256 pixels wide")
        size = size or min(1024, max(512, round(im.width / 32) * 32))
        im.verify()
    seed = seed or random.SystemRandom().randint(1, 2**31 - 1)
    result = _http_json(
        engine.rstrip("/") + "/v1/images/edits",
        dict(
            prompt=prompt,
            image_b64=base64.b64encode(portrait).decode("ascii"),
            width=size,
            height=size,
            seed=seed,
            response_format="b64_json",
            **options,
        ),
        timeout=240.0,
    )
    data = (result.get("data") or [{}])[0].get("b64_json")
    if not data:
        raise RuntimeError("Studio needs a local reference image editor for backdrop changes")
    raw = base64.b64decode(data, validate=True)
    with Image.open(io.BytesIO(raw)) as out:
        if out.format != "PNG" or out.size != (size, size):
            raise ValueError("Unexpected format or size from the image editor")
        out.verify()
    if raw == portrait:
        raise ValueError("The image editor returned the unmodified reference")
    return raw, seed


def configure(parser, *, custom=False, real=False):
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    if custom:
        parser.add_argument("--prompt", required=True)
    elif not real:
        parser.add_argument("--color", choices=COLORS, default="charcoal")
    parser.add_argument("--seed", type=int, default=0, help="0 picks a new one")
    parser.add_argument("--glitter-url", default="http://127.0.0.1:8791")
    parser.set_defaults(func=run)


def run(args):
    if args.output.exists() or args.output.suffix.lower() != ".png":
        raise ValueError("Choose a new PNG filename for the candidate")
    portrait = args.image.read_bytes()
    if hasattr(args, "prompt"):
        raw, seed = edit_reference(args.glitter_url, portrait, args.prompt, args.seed)
    elif hasattr(args, "color"):
        raw, seed = edit_portrait(args.glitter_url, portrait, args.color, args.seed)
    else:
        raw, seed = make_real(args.glitter_url, portrait, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(raw)
    print(f"{args.output} (seed {seed})")
    return 0
