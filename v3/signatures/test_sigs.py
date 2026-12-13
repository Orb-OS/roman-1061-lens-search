"""Synthetic tests for sigs.py (numpy + scipy only):  python test_sigs.py

Stamps are white noise (unit per-pixel sigma) plus, optionally: a Gaussian-profile ring or arc at 1" around the
centre (all bands, same colour), a radial streak, a compact blob, or an arc in one band only."""
import numpy as np

import eval_sigs as E
import sigs

N = 2 * int(np.ceil(3.4 / sigs.PIX)) + 1
C0 = N // 2
META = {"xc": float(C0), "yc": float(C0), "fwhm": {b: 0.25 for b in sigs.BANDS},
        "sm_ratio": {b: 0.5 for b in sigs.BANDS}}


def stamp(signal=None, bands=range(6), seed=0, amp=1.0):
    rng = np.random.default_rng(seed)
    res = rng.normal(0, 1, (6, N, N))
    if signal is not None:
        for k in bands:
            res[k] += amp * signal
    return {"res": res.astype(np.float32), "err": np.ones((6, N, N), np.float32),
            "valid": np.ones((N, N), bool), "ext": np.zeros((N, N), bool)}


yy, xx = np.mgrid[0:N, 0:N]
R = np.hypot(xx - C0, yy - C0) * sigs.PIX
TH = np.arctan2(yy - C0, xx - C0)
RING = np.exp(-0.5 * ((R - 1.0) / 0.08) ** 2)
ARC = RING * (np.abs(np.angle(np.exp(1j * (TH - 0.5)))) < 0.9)
COUNTER = np.exp(-0.5 * (((xx - C0) * sigs.PIX + 0.6 * np.cos(0.5)) ** 2 + ((yy - C0) * sigs.PIX + 0.6 * np.sin(0.5)) ** 2) / 0.08 ** 2)
STREAK = np.exp(-0.5 * ((yy - C0) * sigs.PIX / 0.08) ** 2) * (xx > C0) * (R > 0.5) * (R < 2.5)
BLOB = np.exp(-0.5 * (((xx - C0) * sigs.PIX - 1.5) ** 2 + ((yy - C0) * sigs.PIX) ** 2) / 0.1 ** 2)


def prep(st):
    return sigs.Prep(st, META)


def test_uf_and_auc():
    u = sigs.UF(5)
    u.p[1] = 0
    u.p[2] = 1
    assert u.find(2) == 0 and u.p[2] == 0
    assert E.auc([2, 3], [0, 1]) == 1.0 and E.auc([0], [0]) == 0.5 and E.auc([0, 1], [2, 3]) == 0.0


def test_noise_is_quiet():
    p = prep(stamp(seed=3))
    assert abs(sigs.s3(p)["s3_xband_t"]) < 4, sigs.s3(p)
    assert sigs.s4(p)["s4_ring"] < 2.5
    assert sigs.s1(p)["s1_peak_z"] < 4


def test_ring_and_arc():
    pn, pr, pa = prep(stamp(seed=4)), prep(stamp(RING, amp=1.5, seed=4)), prep(stamp(ARC, amp=1.5, seed=4))
    s1n, s1a = sigs.s1(pn), sigs.s1(pa)
    assert s1a["s1_peak"] > s1n["s1_peak"] + 5 and abs(s1a["s1_radius"] - 1.0) < 0.15, (s1n, s1a)
    assert sigs.s2(pa)["s2_tang_sn"] > 3 and sigs.s2(pa)["s2_tang_frac"] > 0.6
    assert sigs.s3(pa)["s3_xband_t"] > sigs.s3(pn)["s3_xband_t"] + 5
    r4 = sigs.s4(pr)
    assert r4["s4_ring"] > sigs.s4(pn)["s4_ring"] + 1, r4    # closed ring around the centre: H1 persists
    assert sigs.s4(pa)["s4_ring"] < r4["s4_ring"]      # an open arc does not close the loop
    assert sigs.s4(pa)["s4_h0_tang"] > sigs.s4(pn)["s4_h0_tang"]
    s5 = sigs.s5(pr)
    assert s5["s5_theta_e"] is None or abs(s5["s5_theta_e"] - 1.0) < 0.3
    assert s5["s5_comp"] > sigs.s5(pn)["s5_comp"]
    assert sigs.s7(pa)["s7_tang_ratio"] > sigs.s7(pn)["s7_tang_ratio"]


def test_radial_streak_is_not_tangential():
    ps = prep(stamp(STREAK, amp=1.5, seed=5))
    assert sigs.s2(ps)["s2_tang_sn"] < 0, sigs.s2(ps)
    assert sigs.s7(ps)["s7_tang_ratio"] < sigs.s7(prep(stamp(ARC, amp=1.5, seed=5)))["s7_tang_ratio"]


def test_one_band_arc_is_incoherent():
    one = prep(stamp(ARC, bands=[2], amp=1.5, seed=6))
    allb = prep(stamp(ARC, amp=1.5, seed=6))
    assert sigs.s3(allb)["s3_xband_t"] > sigs.s3(one)["s3_xband_t"] + 3


def test_counter_image():
    pc = prep(stamp(ARC + 0.8 * COUNTER, amp=1.5, seed=7))
    pa = prep(stamp(ARC, amp=1.5, seed=7))
    assert sigs.s6(pc)["s6_snB"] > sigs.s6(pa)["s6_snB"], (sigs.s6(pc), sigs.s6(pa))
    assert sigs.s6(pc)["s6_score"] > sigs.s6(pa)["s6_score"]


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            n += 1
            print("ok", k)
    print("%d/%d passed" % (n, n))
