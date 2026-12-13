"""Tests for field_controls: the L013749 control never counts as a field flag."""
import field_controls as FC


def test_cell_label_match():
    assert FC.is_control({"cell": "054m53x61y64", "label": 2})
    assert FC.is_control({"cell": "054m53x61y64", "label": "2"})
    assert not FC.is_control({"cell": "054m53x61y64", "label": 3})
    assert not FC.is_control({"cell": "054m53x61y63", "label": 2})


def test_key_only_and_role_tag():
    assert FC.is_control({"key": "054m53x61y64_2"})
    assert FC.is_control({"cell": "054m53x99y99", "label": 7, "role": FC.ROLE})
    assert not FC.is_control({"key": "054m53x61y64_21"})


def test_split_keeps_order_and_tags():
    recs = [{"cell": "054m53x59y61", "label": 69, "score": 9.0},
            {"cell": "054m53x61y64", "label": 2, "score": 99.0},
            {"key": "054m53x60y59_135", "score": 5.0}]
    field, controls = FC.split_controls(recs)
    assert [r.get("label", r.get("key")) for r in field] == [69, "054m53x60y59_135"]
    assert len(controls) == 1 and controls[0]["role"] == FC.ROLE and controls[0]["control_of"] == "L013749"
    assert "role" not in recs[1]  # input not mutated


def test_top_n_and_counts_exclude_control():
    recs = [{"cell": "054m53x61y64", "label": 2, "score": 1e9}] + [
        {"cell": "054m53x60y59", "label": i, "score": float(i)} for i in range(30)]
    top = sorted(FC.drop_controls(recs), key=lambda r: -r["score"])[:20]
    assert len(top) == 20 and all(not FC.is_control(r) for r in top)
    assert len(FC.drop_controls(recs)) == 30


def test_catalogue_match_radius():
    known = [{"id": "EUCL-DR1-L003345", "ra": 52.3968393617, "dec": -52.333296296, "type": "ECLIPSE grade A",
              "source": "eclipse"}]
    near = {"cell": "054m53x63y64", "label": 212, "ra": 52.3968393617 + 2.0 / 3600 / 0.6107, "dec": -52.333296296}
    far = {"cell": "054m53x63y64", "label": 9, "ra": 52.3968393617 + 4.0 / 3600 / 0.6107, "dec": -52.333296296}
    nopos = {"cell": "054m53x63y64", "label": 10}
    ctrl = {"cell": "054m53x61y64", "label": 2, "ra": 52.6912474855, "dec": -52.3940849984}
    new, rec, controls, np_ = FC.split_field([near, far, nopos, ctrl], known)
    assert [r["label"] for r in new] == [9]
    assert len(rec) == 1 and rec[0]["role"] == FC.KNOWN_ROLE and rec[0]["known_id"] == "EUCL-DR1-L003345"
    assert 1.9 < rec[0]["known_sep_as"] < 2.1
    assert len(controls) == 1 and controls[0]["role"] == FC.ROLE
    assert np_ == [nopos]


def test_real_known_file_loads_and_flags_unverified():
    rows, status = FC.load_known()
    assert any(r["id"] == "EUCL-DR1-L013749" for r in rows)
    assert status["eclipse"].startswith("ok")
    assert all(v.startswith("ok") or v.startswith("UNVERIFIED") for v in status.values())


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); n += 1
    print("field_controls tests: %d/%d passed" % (n, n))
