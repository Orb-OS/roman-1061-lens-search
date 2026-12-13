"""ranked_v22 ranking tests (no fitting): known-lens controls never enter the field ranking or counts."""
import ranked_v22 as RV


def rec(cell, label, score, psf="cell empirical PSF", origin="x", ra=None, dec=None):
    ra = 52.5 + 0.01 * label if ra is None else ra
    dec = -52.5 if dec is None else dec
    return {"cell": cell, "label": label, "key": "%s_%d" % (cell, label), "origin": origin, "psf_kind": psf,
            "ra": ra, "dec": dec,
            "seconds": 1.0, "mag_f146": 20.0, "v1_max_sn_int": 5.0,
            "cascade": {"stage1": {"status": "ok", "score": score, "theta_e": 1.0, "checks": {}}, "gated": True,
                        "ensemble": {"score": score, "theta_e": 1.0, "counter_llr": 10.0, "multiply_imaged": True,
                                     "colour": "PASS", "tangential": "PASS", "curvature": "PASS"}}}


def test_control_absent_from_field_ranking_and_counts():
    field = [rec("054m53x60y62", 5, 100.0), rec("054m53x60y62", 6, 50.0),
             rec("054m53x58y55", 7, 900.0, psf="PSF-fallback (Gaussian)")]
    control = rec("054m53x61y64", 2, 1e6)                 # L013749 stub with a top score
    dup = rec("054m53x61y64", 2, 2e6)                     # a second shard's copy of the control
    out, lines = RV.build_ranking(field + [control, dup], cache=None, known=[], known_status={"test": "none"})
    keys = [x["key"] for g in out["groups"].values() for x in g["rows"]]
    assert "054m53x61y64_2" not in keys
    assert sum(g["n"] for g in out["groups"].values()) == 3
    assert out["groups"]["empirical"]["n"] == 2 and out["groups"]["fallback"]["n"] == 1
    assert out["groups"]["empirical"]["rows"][0]["key"] == "054m53x60y62_5"
    assert all("054m53x61y64" not in g["cells"] for g in out["groups"].values())
    assert out["known_lens_controls"]["n"] == 1
    c = out["known_lens_controls"]["rows"][0]
    assert c["key"] == "054m53x61y64_2" and c["control_of"] == "L013749" and c["role"] == "known-lens-control"
    field_md = "\n".join(lines).split("## Known-lens controls")[0]
    assert "054m53x61y64_2" not in field_md


def test_known_lens_and_no_position_split_after_dedup():
    a = rec("054m53x60y62", 5, 100.0)
    k1 = rec("054m53x60y62", 9, 5000.0, ra=52.7, dec=-52.4)
    k2 = dict(k1, cascade=rec("054m53x60y62", 9, 6000.0)["cascade"])     # duplicate of k1 from another shard
    nop = dict(rec("054m53x60y62", 11, 8000.0), ra=None, dec=None)
    known = [{"id": "LTEST", "ra": 52.7 + 1.0 / 3600 / 0.61, "dec": -52.4, "type": "lens", "source": "eclipse"}]
    out, _ = RV.build_ranking([a, k1, k2, nop], known=known, known_status={"eclipse": "ok"})
    assert out["n_unique"] == 3 and out["new_candidates"]["n"] == 1
    assert [x["key"] for x in out["groups"]["empirical"]["rows"]] == ["054m53x60y62_5"]
    rr = out["recovered_known_lenses"]["rows"]
    assert len(rr) == 1 and rr[0]["known_id"] == "LTEST" and 0.5 < rr[0]["known_sep_as"] < 3.0
    assert rr[0]["dbic_median"] == 6000.0                                # de-dup happened before the match
    assert out["no_position"]["n"] == 1 and out["match_radius_as"] == 3.0


if __name__ == "__main__":
    for t in (test_control_absent_from_field_ranking_and_counts, test_known_lens_and_no_position_split_after_dedup):
        t()
        print("PASS", t.__name__)
