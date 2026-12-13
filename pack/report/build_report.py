"""Build the typeset report (HTML, then PDF through the installed Chrome) from report.md (instructed by Ops, 13 Dec 2026).

usage: python -I build_report.py EXPERIMENT_DIR [CHROME_EXE]

Steps:
1. runs pack/build_tables.py (which checks every input hash, ID, rank and count) to regenerate pack/TABLES.md;
2. reads the two top-20 tables from TABLES.md and the stamp manifest pack/report/img/STAMPS.json;
3. converts pack/report/report.md (a small Markdown subset: headings, paragraphs, nested lists, bold, code, pipe
   tables plus ::: directives for generated tables, figures and the title page) to pack/report/report.html;
4. if CHROME_EXE is given, prints pack/report/report.pdf with headless Chrome.
No number in the generated tables is typed by hand: they all come from TABLES.md.
"""
import html, json, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Public repository the report points readers to (instructed by Ops; name proposed, goes live on sending)
REPO_URL = "https://github.com/Orb-OS/roman-1061-lens-search"


def esc(s):
    return html.escape(s, quote=False)


def inline(s):
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\((https://[^)\s]+)\)", r'<a href="\2">\1</a>', s)
    return s


def parse_tables(md):
    """Return {'empirical': [cells...], 'fallback': [...]} from TABLES.md, plus the header row."""
    out, cur, header = {}, None, None
    for line in md.splitlines():
        if line.startswith("## Empirical"):
            cur = "empirical"
        elif line.startswith("## PSF fallback"):
            cur = "fallback"
        elif line.startswith("## "):
            cur = None
        elif cur and line.startswith("| #"):
            header = [c.strip() for c in line.strip("|").split("|")]
        elif cur and re.match(r"^\| \d+ \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            assert len(cells) == len(header), (len(cells), line[:60])
            out.setdefault(cur, []).append(cells)
    assert len(out.get("empirical", [])) == 20 and len(out.get("fallback", [])) == 20
    return header, out


def main_table(header, rows, caption, tid):
    ix = {h: i for i, h in enumerate(header)}
    cols = ["#", "Host", "RA, Dec (deg)", "Gated", "Statistic (range over 5 fits)", "θE ″ (range)", "Counter-image (LLR)",
            "Colour", "Seen in CNN training"]
    h = ['<figure class="tbl" id="%s"><figcaption>%s</figcaption><table class="main"><thead><tr>' % (tid, inline(caption))]
    h += ["<th>%s</th>" % esc(c) for c in cols] + ["</tr></thead><tbody>"]
    for r in rows:
        st = r[ix["statistic"]]
        rg = r[ix["range over 5 fits"]]
        te = r[ix['θE (")']]
        ter = r[ix["θE range"]]
        h.append("<tr>" + "".join("<td>%s</td>" % esc(v) for v in (
            r[ix["#"]], r[ix["host"]], r[ix["RA, Dec (deg)"]], r[ix["gated"]],
            st if rg == "single fit" else "%s (%s)" % (st, rg),
            te if ter == "single fit" else "%s (%s)" % (te, ter),
            r[ix["counter"]], r[ix["colour"]], r[ix["seen by CNN"]])) + "</tr>")
    h.append("</tbody></table></figure>")
    return "\n".join(h)


def flow_svg():
    """Figure 1b: selection flow, counts from CANDIDATES.md and pack/TABLES.md (Astra review item 7, instructed by Ops)."""
    steps = [("36,256", "host records: extended F146 sources, Kron AB 15 to 22, in 118 skycells"),
             ("33,887", "searchable hosts, clear of edges and gaps"),
             ("651", "v1 flags in 106 skycells (cuts fixed in advance)"),
             ("641", "flag records with a v2.2 score (one a screened zero)"),
             ("634", "unique objects after merging records of the same object (643 list entries)")]
    y, out = 10, []
    for i, (n, txt) in enumerate(steps):
        out.append('<rect x="20" y="%d" width="520" height="40" rx="5"/>' % y)
        out.append('<text x="36" y="%d" font-weight="bold" font-size="15" fill="#123">%s</text>' % (y + 26, n))
        out.append('<text x="110" y="%d" fill="#234">%s</text>' % (y + 25, esc(txt)))
        if i < len(steps) - 1:
            out.append('<line x1="280" y1="%d" x2="280" y2="%d" stroke="#355" stroke-width="1.2" marker-end="url(#ar2)"/>'
                       % (y + 40, y + 58))
        y += 60
    split = [("112", "empirical-PSF list", 20), ("525", "fallback-PSF list", 155), ("4", "not scored", 290),
             ("2", "catalogued candidates", 425)]
    for n, txt, x in split:
        out.append('<line x1="280" y1="%d" x2="%d" y2="%d" stroke="#355" stroke-width="1.2" marker-end="url(#ar2)"/>'
                   % (y - 20, x + 55, y + 8))
        out.append('<rect x="%d" y="%d" width="128" height="44" rx="5"/>' % (x, y + 10))
        out.append('<text x="%d" y="%d" font-weight="bold" fill="#123">%s</text>' % (x + 8, y + 28, n))
        out.append('<text x="%d" y="%d" fill="#234" font-size="11">%s</text>' % (x + 8, y + 45, esc(txt)))
    y += 54
    for x, l1, l2 in ((20, "top 20: the 20", "targets (Table 1)"), (155, "top 20: indicative", "(Table 2)")):
        out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#355" stroke-width="1.2" marker-end="url(#ar2)"/>'
                   % (x + 64, y, x + 64, y + 18))
        out.append('<rect x="%d" y="%d" width="128" height="44" rx="5" fill="#e4efe4"/>' % (x, y + 20))
        out.append('<text x="%d" y="%d" fill="#123" font-size="11">%s</text>' % (x + 8, y + 38, esc(l1)))
        out.append('<text x="%d" y="%d" fill="#123" font-size="11">%s</text>' % (x + 8, y + 55, esc(l2)))
    h = y + 72
    return ('<figure id="f1b"><svg viewBox="0 0 560 %d" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, '
            'sans-serif" font-size="12"><defs><marker id="ar2" markerWidth="8" markerHeight="8" refX="7" refY="4" '
            'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#355"/></marker></defs><g fill="#eef4f6" stroke="#355" '
            'stroke-width="1.2">%s</g></svg><figcaption>Figure 1b. Selection flow. The four groups at the foot add to '
            '643 entries for 634 objects because some objects are kept in more than one group. The top 20 of each list '
            'is the inspection budget we chose, not a significance cut.</figcaption></figure>' % (h, "".join(
                o for o in out if o.startswith("<rect") or o.startswith("<line")) + "</g><g>" + "".join(
                o for o in out if o.startswith("<text"))) ).replace("</g></svg>", "</g></svg>", 1)


def full_table(header, rows, caption, tid):
    h = ['<figure class="tbl wide" id="%s"><figcaption>%s</figcaption><table class="full"><thead><tr>' % (tid, inline(caption))]
    h += ["<th>%s</th>" % esc(c) for c in header] + ["</tr></thead><tbody>"]
    for r in rows:
        h.append("<tr>" + "".join("<td>%s</td>" % esc(v) for v in r) + "</tr>")
    h.append("</tbody></table></figure>")
    return "\n".join(h)


def stamps(man, cls, header, rows, caption, fid, first=True):
    """Appendix I: the same landscape grid as Figures 2 and 3 (5 x 4 equal tiles, one list per page), unmarked."""
    ix = {h: i for i, h in enumerate(header)}
    byrank = {int(r[ix["#"]]): r for r in rows}
    tiles = []
    for m in [m for m in man if m["cls"] == cls]:
        r = byrank[m["rank"]]
        tiles.append('<div class="atile"><div class="apair"><img src="img/%s_colour.png" alt=""><img src="img/%s_residual.png" '
                     'alt=""></div><div class="acap"><strong>#%d</strong> %s<br>statistic %s, θE %s″</div></div>' % (
                         m["stem"], m["stem"], m["rank"], esc(m["cand_id"]), esc(r[ix["statistic"]]), esc(r[ix['θE (")']])))
    return ('<figure class="agrid-fig%s" id="%s"><figcaption>%s</figcaption><div class="agrid">%s</div></figure>'
            % ("" if first else " pagebreak", fid, inline(caption), "".join(tiles)))


def annotated(man, ann, cls, header, rows, caption, fid):
    """One landscape page per list: 5 x 4 equal tiles, colour + marked residual, one-line caption each."""
    ix = {h: i for i, h in enumerate(header)}
    byrank = {int(r[ix["#"]]): r for r in rows}
    cap = {(a["cls"], a["rank"]): a["caption"] for a in ann}
    tiles = []
    for m in [m for m in man if m["cls"] == cls]:
        tiles.append('<div class="atile"><div class="apair"><img src="img/%s_acol.png" alt=""><img src="img/%s_annot.png" '
                     'alt=""></div><div class="acap"><strong>#%d</strong> %s<br>%s</div></div>' % (
                         m["stem"], m["stem"], m["rank"], esc(m["cand_id"]), esc(cap[(cls, m["rank"])])))
    return ('<div class="wide"><figure class="agrid-fig" id="%s"><figcaption>%s</figcaption><div class="agrid">%s</div>'
            '</figure></div>' % (fid, inline(caption), "".join(tiles)))


def convert(md, blocks):
    out, para, lists = [], [], []
    sec = [0, 0]
    tables = []

    def flush_para():
        if para:
            out.append("<p>%s</p>" % inline(" ".join(para)))
            para.clear()

    def close_lists(level=-1):
        while lists and lists[-1][0] > level:
            out.append("</li></%s>" % lists.pop()[1])

    def flush_table():
        if tables:
            cap = None
            rows = tables[:]
            tables.clear()
            if rows[0].startswith("Table:"):
                cap = rows.pop(0)[6:].strip()
            hdr = [c.strip() for c in rows[0].strip().strip("|").split("|")]
            body = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]
            h = ['<figure class="tbl">' + ("<figcaption>%s</figcaption>" % inline(cap) if cap else "") + "<table><thead><tr>"]
            h += ["<th>%s</th>" % inline(c) for c in hdr] + ["</tr></thead><tbody>"]
            h += ["<tr>" + "".join("<td>%s</td>" % inline(c) for c in r) + "</tr>" for r in body]
            out.append("\n".join(h) + "</tbody></table></figure>")

    for line in md.splitlines():
        if line.startswith("|") or (line.startswith("Table:") and not tables):
            flush_para(); close_lists()
            tables.append(line)
            continue
        flush_table()
        s = line.rstrip()
        if s.startswith("<"):                       # raw HTML line (title page, boxes)
            flush_para(); close_lists()
            out.append(s)
            continue
        if s.startswith(":::"):
            flush_para(); close_lists()
            out.append(blocks[s[3:].strip()])
            continue
        m = re.match(r"^(#{1,3}) (.*)$", s)
        if m:
            flush_para(); close_lists()
            lvl, text = len(m.group(1)), m.group(2)
            if text.startswith("!"):
                out.append('<h%d class="nonum">%s</h%d>' % (lvl + 1, inline(text[1:].strip()), lvl + 1))
            elif lvl == 1:
                sec[0] += 1; sec[1] = 0
                out.append('<h2><span class="num">%d</span>%s</h2>' % (sec[0], inline(text)))
            elif lvl == 2:
                sec[1] += 1
                out.append('<h3><span class="num">%d.%d</span>%s</h3>' % (sec[0], sec[1], inline(text)))
            else:
                out.append("<h4>%s</h4>" % inline(text))
            continue
        m = re.match(r"^( *)(- |\d+\. )(.*)$", s)
        if m:
            flush_para()
            level = len(m.group(1)) // 2
            kind = "ul" if m.group(2) == "- " else "ol"
            if lists and lists[-1][0] == level:
                out.append("</li><li>%s" % inline(m.group(3)))
            elif lists and lists[-1][0] > level:
                close_lists(level)
                out.append("</li><li>%s" % inline(m.group(3)))
            else:
                out.append("<%s><li>%s" % (kind, inline(m.group(3))))
                lists.append((level, kind))
            continue
        if not s.strip():
            flush_para(); close_lists()
            continue
        if lists and s.startswith("  "):
            out[-1] += " " + inline(s.strip())
            continue
        close_lists()
        para.append(s.strip())
    flush_para(); close_lists(); flush_table()
    return "\n".join(out)


def main(root, chrome=None):
    root = Path(root)
    sys.path.insert(0, str(root / "pack"))
    import build_tables
    build_tables.main(root)
    header, rows = parse_tables((root / "pack" / "TABLES.md").read_text(encoding="utf-8"))
    man = json.loads((HERE / "img" / "STAMPS.json").read_bytes())
    ann = json.loads((HERE / "img" / "ANNOT.json").read_bytes())
    two = ("Left of each pair: colour composite (red F158, green F106, blue F062). Right: residual after the smooth host "
           "model. Both panels carry the same marks: white cross, catalogue centre; dashed amber line, from the centre "
           "through the flagged residual segment; cyan arc and circle, that segment, drawn from its stored radius and "
           "extent (its pixel outline is not stored); dotted white circle, a radius guide at the fitted \u03b8E. North is "
           "up and east is left (compass, top right). Each panel is 6\u2033 across; the bar is 1\u2033. Display only; "
           "marks come from stored records. Unmarked versions: Appendix I.")
    blocks = {
        "pipeline": (HERE / "pipeline.svg").read_text(encoding="utf-8"),
        "flow": flow_svg(),
        "table-emp": main_table(header, rows["empirical"], "Table 1. Empirical-PSF list, top 20: the 20 flagged targets. "
                                "Statistic is the v2.2 modified ΔBIC (five-fit median when gated). Full columns are in "
                                "Appendix A.", "t1"),
        "table-fb": main_table(header, rows["fallback"], "Table 2. Fallback-PSF list, top 20: indicative only and not "
                               "comparable with Table 1. Full columns are in Appendix A.", "t2"),
        "full-emp": full_table(header, rows["empirical"], "Table A1. Empirical-PSF top 20, all columns.", "ta1"),
        "full-fb": full_table(header, rows["fallback"], "Table A2. Fallback-PSF top 20, all columns.", "ta2"),
        "annot-emp": annotated(man, ann, "empirical", header, rows["empirical"],
                               "**Figure 2. The 20 flagged targets: empirical-PSF list, top 20.** This is the main "
                               "list, scored with a PSF measured from stars in each skycell. " + two, "f2"),
        "annot-fb": annotated(man, ann, "fallback", header, rows["fallback"],
                              "**Figure 3. Fallback-PSF list, top 20 (indicative).** Scored with an assumed Gaussian "
                              "PSF, so these scores are not comparable with Figure 2. " + two, "f3"),
        "stamps-emp": stamps(man, "empirical", header, rows["empirical"],
                             "Figure I1. Empirical-PSF top 20 without marks. Left of each pair: colour composite (F158, "
                             "F106, F062). Right: detection stack minus a smooth host model (v1's harmonic fit, centred "
                             "on the light peak). Stamps are 9.2″ across; the bar is 1″. North is up and east is left. Display only.", "ff1"),
        "stamps-fb": stamps(man, "fallback", header, rows["fallback"],
                            "Figure I2. Fallback-PSF top 20 without marks, laid out as Figure I1. Display only.", "ff2",
                            first=False),
    }
    body = convert((HERE / "report.md").read_text(encoding="utf-8").replace("{{REPO_URL}}", REPO_URL), blocks)
    # Machine names are generalised in everything a reader sees (Ops, 13 Dec, after the Sol check of v2): the
    # quoted table notes and records say "Windows laptop" and "Apple M2 Max Mac"; the public copy applies the same rule to its text files.
    body = re.sub(r"\bXPS\b", "Windows laptop", body)
    body = re.sub(r"(?<!Apple )(?<!M2 Max )\bMac\b", "Apple M2 Max Mac", body)
    css = (HERE / "report.css").read_text(encoding="utf-8")
    page = ('<!DOCTYPE html>\n<html lang="en-GB"><head><meta charset="utf-8"><title>Roman programme 1061 lens search'
            '</title><style>%s</style></head><body>%s</body></html>\n' % (css, body))
    (HERE / "report.html").write_text(page, encoding="utf-8")
    print("wrote report.html")
    if chrome:
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files", "--user-data-dir=%s" % (Path(tempfile.gettempdir()) / "orb-report-chrome-profile"),
                        "--print-to-pdf=%s" % (HERE / "report.pdf"), (HERE / "report.html").as_uri()],
                       check=True, capture_output=True, timeout=540)
        print("wrote report.pdf")


if __name__ == "__main__":
    main(*sys.argv[1:3])
