"""Candidate criteria. Geometry is fixed here; the stack S/N threshold T is fixed by calibrate.py's rule
and recorded in PREDECLARATION.md before any un-injected host is scored."""

GEOM = dict(rmin=0.40, rmax=3.00, min_az_deg=25.0, min_tang_len=0.40, min_elong=2.5, max_misalign=25.0,
            band_sn=3.0, min_bands=2)


def passes_geom(arc, geom=GEOM):
    """Geometry only (no band or S/N condition): used to decide which segments get per-band measurement."""
    g = geom
    if not (g["rmin"] <= arc["radius"] <= g["rmax"]):
        return False
    if arc["az_extent_deg"] < g["min_az_deg"] or arc["tang_len"] < g["min_tang_len"]:
        return False
    if arc["polar_elong"] < g["min_elong"] or arc["misalign_deg"] > g["max_misalign"]:
        return False
    return True


def passes(arc, T, geom=GEOM):
    g = geom
    if not (g["rmin"] <= arc["radius"] <= g["rmax"]):
        return False
    if arc["az_extent_deg"] < g["min_az_deg"] or arc["tang_len"] < g["min_tang_len"]:
        return False
    if arc["polar_elong"] < g["min_elong"] or arc["misalign_deg"] > g["max_misalign"]:
        return False
    if arc["az_extent_deg"] >= 60.0 and arc["curv_gain"] < 0:
        return False
    nb = sum(1 for k, v in arc.items() if k.startswith("sn_f") and v is not None and v >= g["band_sn"])
    if nb < g["min_bands"]:
        return False
    return arc["sn_int"] >= T


def best_passing(arcs, T):
    p = [a for a in (arcs or []) if passes(a, T)]
    return max(p, key=lambda a: a["sn_int"]) if p else None
