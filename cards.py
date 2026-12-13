"""Review cards: for each requested position write a PNG with three panels (8.8" square, north not rotated):
RGB composite (F213, F146, F062), detection-stack image, host-subtracted stack residual. Optional injection.
Cards carry only an opaque ID; no scores. Usage via make_card(cell, x, y, path, inject=None)."""
import numpy as np

import cell as C
import lenscore as lc
import pngio


def make_card(cl, x, y, path, inject=None, scale=3):
    half = int(round(C.HALF_AS / cl.pix))
    panels = []
    band = {}
    for b in ("f213", "f146", "f062"):
        src = cl.img.get(b)
        if src is None:
            src = cl.stack
        c, _ = cl.cutout(src, x, y, half)
        if c is None:
            return False
        if inject is not None and b in inject:
            c = c + inject[b]
        band[b] = c - np.nanmedian(c)
    panels.append(pngio.rgb_composite(band["f213"], band["f146"], band["f062"]))
    st, (cx, cy) = cl.cutout(cl.stack, x, y, half)
    if inject is not None:
        st = st + inject["stack"]
    valid = np.isfinite(st)
    st0 = np.where(valid, st, 0.0)
    _, res, _ = lc.host_model(st0, valid, cx, cy, C.RMAX_MODEL_AS / cl.pix)
    g1 = pngio.asinh_stretch(st0 - np.median(st0), 1, 99.8, 0.05)
    g2 = pngio.asinh_stretch(np.where(valid, res, 0.0), 2, 99.5, 0.3)
    panels.append(np.repeat(g1[..., None], 3, -1))
    panels.append(np.repeat(g2[..., None], 3, -1))
    sep = np.full((panels[0].shape[0], 4, 3), 255, np.uint8)
    img = np.concatenate([panels[0], sep, panels[1], sep, panels[2]], 1)
    img = img[::-1]                       # row 0 at top = north up for this skycell orientation (y increases north)
    pngio.write_png(path, pngio.upscale(img, scale))
    return True
