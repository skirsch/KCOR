"""Correct the prior-death field of a frozen Czech CMR export.

Preserve every other worksheet cell, the original analysis input and its
provenance. The converter itself computes the corrected field on new runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile, ZIP_DEFLATED

ROW = re.compile(rb"<row\b[^>]*>.*?</row>", re.DOTALL)
CELL = re.compile(rb'<c r="([A-Z]+)\d+"[^>]*><v>([^<]*)</v></c>')
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def repair_sheet(content, strings, enrollment):
    totals, last_week, opening_risk = {}, {}, {}
    pieces = []
    cursor = 0
    stats = dict(rows=0, changed=0, opening_nonzero_before=0, risk_recurrence_mismatches=0)
    columns = dict(A="ISOweekDied", B="YearOfBirth", C="Sex", D="DCCI", E="Dose",
                   G="Dead", I="cumDead_prev", J="Alive")
    for row_number, row in enumerate(ROW.finditer(content)):
        cells = {match[1].decode(): match for match in CELL.finditer(row[0])}
        if row_number == 0:
            assert all(strings[int(cells[col][2])] == label for col, label in columns.items())
            continue
        week = strings[int(cells["A"][2])]
        key = tuple(cells[col][2] for col in ("B", "C", "D", "E"))
        death, alive, old = (int(cells[col][2]) for col in ("G", "J", "I"))
        assert key not in last_week or week > last_week[key], (key, week)
        last_week[key] = week
        if week >= enrollment:
            if week == enrollment:
                opening_risk[key] = alive
                stats["opening_nonzero_before"] += int(old != 0)
            expected = totals.get(key, 0)
            stats["risk_recurrence_mismatches"] += int(key not in opening_risk or alive != opening_risk[key] - expected)
            totals[key] = expected + death
        else:
            expected = 0
        stats["rows"] += 1
        if old != expected:
            start, end = (row.start() + offset for offset in cells["I"].span(2))
            pieces.extend((content[cursor:start], str(expected).encode()))
            cursor = end
            stats["changed"] += 1
    pieces.append(content[cursor:])
    corrected = b"".join(pieces)
    # The only edits are to the prior-death cells.
    return corrected, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    if args.destination.exists() or args.source.resolve() == args.destination.resolve():
        raise ValueError("Use a new destination")
    partial = args.destination.with_suffix(".partial.xlsx")
    audit = {}
    with ZipFile(args.source) as src, ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=3) as out:
        names = ElementTree.fromstring(src.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(src.read("xl/_rels/workbook.xml.rels"))
        files = {r.attrib["Id"]: r.attrib["Target"].lstrip("/") for r in relationships}
        selected = {}
        for sheet in names.findall(".//m:sheet", NS):
            name = sheet.attrib["name"]
            if re.fullmatch(r"\d{4}_\d{2}", name):
                target = files[sheet.attrib[REL]]
                selected[target if target.startswith("xl/") else "xl/"+target] = name
        strings = ["".join(t.text or "" for t in item.findall(".//m:t", NS))
                   for item in ElementTree.fromstring(src.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        for entry in src.infolist():
            content = src.read(entry.filename)
            if entry.filename in selected:
                sheet = selected[entry.filename]
                content, stats = repair_sheet(content, strings, sheet.replace("_", "-"))
                audit[sheet] = stats
                print(sheet, stats, flush=True)
            out.writestr(entry, content)
    partial.replace(args.destination)
    for name, path in (("original_sha256", args.source), ("corrected_sha256", args.destination)):
        with path.open("rb") as stream:
            audit[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.audit.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
