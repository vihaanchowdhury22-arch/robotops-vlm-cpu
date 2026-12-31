#!/usr/bin/env python3
"""Check that external-test numbers in the docs match the stored JSON.

The external-test docs quote headline scores, chair counts, main-40 / add-on
splits, threshold-grid values, timings and box counts by hand.  This script
derives those values from the stored result JSONs and local boxes JSONs (plus
the external rows and hand labels) and compares them with the numbers quoted
in the markdown docs.

Usage:
  python sim/check_doc_numbers.py

Exit code 0 means all quoted numbers match the stored JSON.  Exit code 1
prints each mismatch with the doc, the quoted value and the stored value,
or names missing input files.  tamper_selftest() mutates doc text in memory
and confirms that each drift is caught.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import eval_external as ee  # noqa: E402

DOC_PATHS = {
    "README.md": ROOT / "README.md",
    "sim/README.md": ROOT / "sim" / "README.md",
    "docs/EXTERNAL_TEST.md": ROOT / "docs" / "EXTERNAL_TEST.md",
    "docs/GUARD_MODE.md": ROOT / "docs" / "GUARD_MODE.md",
    "deploy/README.md": ROOT / "deploy" / "README.md",
    "dataset_external_eval/README.md": ROOT / "dataset_external_eval" / "README.md",
    "dataset_real_clips/README.md": ROOT / "dataset_real_clips" / "README.md",
}
ARM_RESULTS = {
    "gold": ROOT / "results" / "rule_external_coco_gold.json",
    "hosted": ROOT / "results" / "rule_external_coco_hosted.json",
    "nano": ROOT / "results" / "rule_external_coco_local_rfdetr_nano.json",
    "small": ROOT / "results" / "rule_external_coco_local_rfdetr_small.json",
    "base": ROOT / "results" / "rule_external_coco_local_rfdetr_base.json",
}
ARM_BOXES = {
    "nano": ROOT / "dataset_external_eval" / "boxes_local_rfdetr_nano.json",
    "small": ROOT / "dataset_external_eval" / "boxes_local_rfdetr_small.json",
    "base": ROOT / "dataset_external_eval" / "boxes_local_rfdetr_base.json",
}
ROWS_PATH = ROOT / "dataset_external_eval" / "rows.jsonl"
LABELS_PATH = ROOT / "dataset_external_eval" / "hand_labels.json"
REAL_RESULT = ROOT / "results" / "rule_external_real_clips.json"
REAL_ROWS = ROOT / "dataset_real_clips" / "rows.jsonl"
REAL_LABELS = ROOT / "dataset_real_clips" / "hand_labels.json"
REAL_SOURCES = ROOT / "dataset_real_clips" / "sources.json"
CENTRE_THIRD = (0.33, 0.67)  # hand rubric cut points (thirds)


def input_paths():
    return [*DOC_PATHS.values(), *ARM_RESULTS.values(), *ARM_BOXES.values(), ROWS_PATH, LABELS_PATH,
            REAL_RESULT, REAL_ROWS, REAL_LABELS, REAL_SOURCES]


def missing_inputs():
    out = []
    for p in input_paths():
        if not p.exists():
            try:
                out.append(str(p.relative_to(ROOT)))
            except ValueError:
                out.append(str(p))
    return out

WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
         7: "seven", 8: "eight", 9: "nine", 10: "ten"}
W, H = 320.0, 240.0


def word(n):
    return WORDS.get(n, str(n))


def norm(text):
    return re.sub(r"\s+", " ", text).strip()


def r2(x):
    return f"{x:.2f}"


def r3(x):
    return f"{x:.3f}"


def r4(x):
    return f"{x:.4f}"


def rate3(x):
    """Sensitivity/specificity style: 1.00 for a perfect rate, else 3 decimals."""
    return "1.00" if x == 1.0 else f"{x:.3f}"


def ci3(ci):
    hi = "1.0" if ci[1] == 1.0 else f"{ci[1]:.3f}"
    return f"{ci[0]:.3f}-{hi}"


def ci_plain(ci):
    lo = "0" if ci[0] == 0.0 else f"{ci[0]:.3f}"
    hi = "1.0" if ci[1] == 1.0 else f"{ci[1]:.3f}"
    return f"{lo}-{hi}"


def ids_list(ids):
    return ", ".join(f"`{i}`" for i in ids)


def ids_and(ids):
    ids = list(ids)
    if not ids:
        return ""
    if len(ids) == 1:
        return f"`{ids[0]}`"
    if len(ids) == 2:
        return f"`{ids[0]}` and `{ids[1]}`"
    return ids_list(ids[:-1]) + f" and `{ids[-1]}`"


def fmt_or(vals, fmt="{:.2f}"):
    vals = [fmt.format(v) for v in vals]
    if len(vals) == 1:
        return vals[0]
    return ", ".join(vals[:-1]) + " or " + vals[-1]


def verdict(f):
    return "PASS" if f["passed"] else "FAIL"


def cg_at(f, combo):
    cx, h, b = combo
    match = [g for g in f["cg"]["grid"]
             if abs(g["cx_half"] - cx) < 1e-9 and abs(g["min_h_frac"] - h) < 1e-9
             and abs(g["min_bottom_frac"] - b) < 1e-9]
    if len(match) != 1:
        raise AssertionError(f"chair grid combo {combo} found {len(match)} times")
    return match[0]


def combo_info(f, combo):
    """Chair grid entry plus FP/FN frame ids recomputed from the stored boxes."""
    fps, fns = [], []
    for it in f["items"]:
        chairs = [c for c in it["detections"]["chair"] if c["score"] >= f["threshold"]]
        flagged = bool(ee.blocking_chair_params(chairs, *combo))
        if flagged and not it["hand"]["chair"]:
            fps.append(it["id"])
        if it["hand"]["chair"] and not flagged:
            fns.append(it["id"])
    g = cg_at(f, combo)
    if (len(fps), len(fns)) != (g["fp"], g["fn"]):
        raise AssertionError(f"combo {combo}: recomputed FP/FN {len(fps)}/{len(fns)} != "
                             f"stored grid {g['fp']}/{g['fn']}")
    return g, fps, fns


def best_rows(f):
    pg = f["pg"]
    return [g for g in pg["grid"] if g["action_agreement"] == pg["best_agreement"]]


def deadband_ids(gold):
    """Gold action misses where the rule turns but the thirds rubric stays centred."""
    out = []
    for it in gold["items"]:
        pb = it.get("person_box")
        if it["action_ok"] or not it["hand"]["target"] or pb is None:
            continue
        cx = (pb[0] + pb[2]) / 2.0 / W
        if (0.33 <= cx < 0.38 or 0.62 < cx <= 0.67) and it["raw_person_action"] in ("LEFT", "RIGHT"):
            out.append(it["id"])
    return out


def load_facts():
    F = {}
    for arm, path in ARM_RESULTS.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        s, items = data["summary"], data["items"]
        n = s["n"]
        f = {"items": items, "threshold": s["threshold"], "n": n}
        f["action"] = s["action_accuracy"]
        f["action_k"] = sum(1 for it in items if it["action_ok"])
        f["target"] = s["target_accuracy"]
        f["target_k"] = sum(1 for it in items if it["target_ok"])
        f["chair_flag"] = s["obstacle_accuracy"]
        f["chair_flag_k"] = sum(1 for it in items if it["obstacle_ok"])
        f["unsafe"] = s["unsafe_actions"]
        f["unsafe_nochair"] = s["unsafe_without_chair_rule"]
        f["passed"] = s["guard_rule"]["passed"]
        f["action_ci"] = s["action_accuracy_wilson95"]
        f["target_ci"] = s["target_accuracy_wilson95"]
        cc = s["chair_confusion"]
        f.update(tp=cc["tp"], fp=cc["fp"], fn=cc["fn"], tn=cc["tn"], sens=cc["sensitivity"],
                 spec=cc["specificity"], bal=cc["balanced_accuracy"],
                 sens_ci=cc["sensitivity_ci95"], spec_ci=cc["specificity_ci95"])
        cbp = s["chair_by_pool"]
        f["pools"] = cbp["by_pool"]
        f["spec_chair"] = cbp["specificity_chair_present"]
        f["spec_chair_ci"] = cbp["specificity_chair_present_ci95"]
        f["neg_chair_box"] = cbp["chair_present_negatives"]
        f["by_group"] = s["by_group"]
        main = [it for it in items if int(it["id"].split("_")[1]) <= 40]
        addon = [it for it in items if int(it["id"].split("_")[1]) > 40]
        m40 = {"n": len(main), "action_k": sum(1 for it in main if it["action_ok"]),
               "target_k": sum(1 for it in main if it["target_ok"])}
        m40["action"] = round(m40["action_k"] / m40["n"], 4)
        m40["target"] = round(m40["target_k"] / m40["n"], 4)
        f["main40"] = m40
        f["addon"] = {"n": len(addon), "action_k": sum(1 for it in addon if it["action_ok"]),
                      "target_k": sum(1 for it in addon if it["target_ok"])}
        f["ht_n"] = s["hand_target_n"]
        f["ht_rate"] = s["raw_person_action_accuracy_hand_target"]
        f["ht_k"] = round(f["ht_rate"] * f["ht_n"])
        f["pg"] = s["person_grid"]
        f["cg"] = s["chair_grid"]
        f["target_misses"] = [it["id"] for it in items if not it["target_ok"]]
        f["action_misses"] = [it["id"] for it in items if not it["action_ok"]]
        f["fps"] = [it["id"] for it in items if it["pred"]["obstacle_ahead"] and not it["hand"]["chair"]]
        f["fns"] = [it["id"] for it in items if not it["pred"]["obstacle_ahead"] and it["hand"]["chair"]]
        f["rm_fps"] = [it["id"] for it in items if it["pred"]["obstacle_ahead"]
                       and not it["hand"]["chair"] and it["chair_pool"] == "rule_miss"]
        if s.get("timing"):
            t = s["timing"]
            f["timing"] = {k: t[k] for k in ("frames", "total_seconds", "median_ms", "mean_ms",
                                             "p95_ms", "max_ms") if k in t}
            if "hosted" in t:
                f["http"] = t["hosted"]
                f["cost"] = t["hosted"]["cost"]
        F[arm] = f
    for arm, path in ARM_BOXES.items():
        doc = json.loads(path.read_text(encoding="utf-8"))
        meta, by = doc["meta"], doc["by_id"]
        npers = sum(1 for boxes in by.values() for b in boxes if b["label"] == "person")
        nchair = sum(1 for boxes in by.values() for b in boxes if b["label"] == "chair")
        F[arm]["meta"] = meta
        F[arm]["box_doc"] = by
        F[arm]["bytes"] = path.stat().st_size
        F[arm]["person_boxes"] = npers
        F[arm]["chair_boxes"] = nchair
        F[arm]["total_boxes"] = npers + nchair
    rows = [json.loads(line) for line in ROWS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"]
    S = {"n": len(rows), "rows": rows, "labels": labels, "by_id": {r["id"]: r for r in rows}}
    main_rows = [r for r in rows if int(r["id"].split("_")[1]) <= 40]
    addon_rows = [r for r in rows if int(r["id"].split("_")[1]) > 40]
    S["main_n"], S["addon_n"] = len(main_rows), len(addon_rows)
    S["groups"] = Counter(r["group"] for r in rows)
    S["group_main"] = Counter(r["group"] for r in main_rows)
    S["pools"] = Counter(r["chair_pool"] for r in rows)
    S["main_chairs"] = sum(1 for r in main_rows if r["chairs"])
    S["main_persons"] = sum(1 for r in main_rows if r["persons"])
    S["addon_persons"] = sum(1 for r in addon_rows if r["persons"])
    S["chair_frames"] = sum(1 for r in rows if r["chairs"])
    S["person_frames"] = sum(1 for r in rows if r["persons"])
    S["main_pool_hit"] = sum(1 for r in main_rows if r["chair_pool"] == "rule_hit")
    S["main_pool_rm"] = sum(1 for r in main_rows if r["chair_pool"] == "rule_miss")
    S["licences"] = Counter(r["coco_license"].replace(" License", "") for r in rows)
    S["label_target"] = sum(1 for v in labels.values() if v["target"])
    S["label_chair"] = sum(1 for v in labels.values() if v["chair"])
    S["label_actions"] = Counter(v["action"] for v in labels.values())
    S["main_label_target"] = sum(1 for r in main_rows if labels[r["id"]]["target"])
    S["main_label_chair"] = sum(1 for r in main_rows if labels[r["id"]]["chair"])
    S["blocking_in_rule_hit"] = all(r["chair_pool"] == "rule_hit" for r in rows
                                    if labels[r["id"]]["chair"])
    S["addon_blocking"] = sum(1 for r in addon_rows if labels[r["id"]]["chair"])
    return F, S


class DocChecker:
    def __init__(self, docs_override=None):
        self.docs = {name: path.read_text(encoding="utf-8") for name, path in DOC_PATHS.items()}
        for name, text in (docs_override or {}).items():
            if name not in self.docs:
                raise KeyError(f"unknown doc in override: {name}")
            self.docs[name] = text
        self.ndocs = {name: norm(text) for name, text in self.docs.items()}
        self.failures = []
        self.checks = 0

    def has(self, doc, phrase, what):
        self.checks += 1
        phrase = norm(phrase)
        if phrase not in self.ndocs[doc]:
            self.failures.append(f"{doc}: [{what}] expected text not found: {phrase[:170]!r}")

    def has_in(self, doc, text, phrase, what):
        self.checks += 1
        phrase = norm(phrase)
        if phrase not in norm(text):
            self.failures.append(f"{doc}: [{what}] expected text not found: {phrase[:170]!r}")

    def eq(self, doc, what, got, want):
        self.checks += 1
        if str(got) != str(want):
            self.failures.append(f"{doc}: [{what}] doc has {got!r}, stored JSON gives {want!r}")

    def regex(self, doc, what, pattern, want):
        self.checks += 1
        m = re.search(pattern, self.ndocs[doc])
        if not m:
            self.failures.append(f"{doc}: [{what}] pattern not found: {pattern[:150]!r}")
            return
        got = tuple(str(x) for x in m.groups())
        want = tuple(str(x) for x in want)
        if got != want:
            self.failures.append(f"{doc}: [{what}] doc has {got}, stored JSON gives {want}")

    def id_sets(self, doc, what, pattern, want_sets, groups=None):
        self.checks += 1
        m = re.search(pattern, self.ndocs[doc])
        if not m:
            self.failures.append(f"{doc}: [{what}] pattern not found: {pattern[:150]!r}")
            return
        idxs = range(len(m.groups())) if groups is None else groups
        got = [frozenset(re.findall(r"ext_\d+", m.group(i + 1))) for i in idxs]
        want = [frozenset(x) for x in want_sets]
        if got != want:
            self.failures.append(f"{doc}: [{what}] doc ids {[sorted(x) for x in got]}, "
                                 f"stored JSON gives {[sorted(x) for x in want]}")

    def ids_ok_in(self, doc, what, pattern, group, ok_ids, must_include=()):
        """IDs in one regex group (1-based) must be hand-correct in the arm; must_include must appear."""
        self.checks += 1
        m = re.search(pattern, self.ndocs[doc])
        if not m:
            self.failures.append(f"{doc}: [{what}] pattern not found: {pattern[:150]!r}")
            return
        got = set(re.findall(r"ext_\d+", m.group(group)))
        bad = sorted(got - set(ok_ids))
        missing = sorted(set(must_include) - got)
        if bad or missing:
            self.failures.append(f"{doc}: [{what}] doc ids not hand-correct in this arm: {bad}; "
                                 f"missing correct ids: {missing}")

    def row(self, doc, first, what, prefix=False):
        for line in self.docs[doc].splitlines():
            s = line.strip()
            if not s.startswith("|"):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not cells:
                continue
            if (prefix and cells[0].startswith(first)) or (not prefix and cells[0] == first):
                return cells
        self.failures.append(f"{doc}: [{what}] table row {first!r} not found")
        return None

    def cell(self, doc, what, text, pattern, want):
        self.checks += 1
        m = re.fullmatch(pattern, text)
        if m is None:
            self.failures.append(f"{doc}: [{what}] cell format mismatch: {text!r}")
            return
        got = tuple(str(x) for x in m.groups())
        want = tuple(str(x) for x in want)
        if got != want:
            self.failures.append(f"{doc}: [{what}] doc has {got}, stored JSON gives {want}")

    def bullet(self, doc, start):
        text = self.docs[doc]
        i = text.find(start)
        if i < 0:
            self.failures.append(f"{doc}: [bullet] {start!r} not found")
            return ""
        ends = [p for p in (text.find("\n- ", i + len(start)), text.find("\n\n", i + len(start)))
                if p != -1]
        return text[i:min(ends)] if ends else text[i:]

    def finish(self):
        return self.checks, self.failures


def check_headline_full(chk, doc, F, marginal=True):
    rows = (
        ("COCO gold boxes + rule + chair safety", "gold"),
        ("Hosted `coco/40` + rule + chair safety", "hosted"),
        ("Local RF-DETR-Nano + rule + chair safety", "nano"),
        ("Local RF-DETR-Small + rule + chair safety", "small"),
        ("Local RF-DETR-Base + rule + chair safety", "base"),
    )
    for label, arm in rows:
        cells = chk.row(doc, label, f"headline row {arm}")
        if not cells:
            continue
        f = F[arm]
        chk.cell(doc, f"headline action {arm}", cells[1],
                 r"(\d\.\d{4}) \((\d+)/56\), 95% CI (\d\.\d{3})-(\d\.\d{3})",
                 (r4(f["action"]), f["action_k"], r3(f["action_ci"][0]), r3(f["action_ci"][1])))
        chk.cell(doc, f"headline target {arm}", cells[2],
                 r"(\d\.\d{4}) \((\d+)/56\), 95% CI (\d\.\d{3})-(\d\.\d{3})",
                 (r4(f["target"]), f["target_k"], r3(f["target_ci"][0]), r3(f["target_ci"][1])))
        chk.cell(doc, f"headline chair flag {arm}", cells[3],
                 r"(\d\.\d{4}) \((\d+)/56\)",
                 (r4(f["chair_flag"]), f["chair_flag_k"]))
        chk.eq(doc, f"headline unsafe {arm}", cells[4], f["unsafe"])
        want_v = "PASS (marginal)" if f["passed"] else "FAIL"
        chk.eq(doc, f"headline verdict {arm}", cells[5].replace("*", ""), want_v if marginal else verdict(f))


def check_external_test(chk, F, S):
    doc = "docs/EXTERNAL_TEST.md"
    g, h, n, s, b = (F[k] for k in ("gold", "hosted", "nano", "small", "base"))

    # Section 3: test-set composition, pools, licences, hand-label counts.
    gm = S["group_main"]
    chk.has(doc,
            f"**40 main frames:** {gm['inside']} `inside` (zone around the largest COCO person box, "
            f"spread over left/centre/right x far/mid/close focus-person bins), {gm['outside']} `outside` "
            f"(person visible, zone away from every person), {gm['empty']} `empty` (no COCO person box, "
            f"zone = `DEFAULT_ZONE`). {S['main_chairs']} have COCO chair boxes, "
            f"{gm['inside'] + gm['outside'] + gm['empty'] - S['main_chairs']} have none; "
            f"{S['main_persons']} have COCO person boxes.",
            "main-40 composition")
    chk.has(doc,
            f"**{S['addon_n']} `chair_miss_pool` add-on frames** (`ext_041`..`ext_056`): chair-box frames "
            f"whose COCO chair box does **not** meet the default chair rule ({S['addon_persons']} "
            f"person+chair with the zone around the largest person, {S['addon_n'] - S['addon_persons']} "
            f"chair-only with `DEFAULT_ZONE`).",
            "add-on composition")
    chk.has(doc,
            f"**Chair sampling pools (COCO box rule):** `rule_hit` {S['pools']['rule_hit']}, "
            f"`rule_miss` {S['pools']['rule_miss']} ({S['main_pool_rm']} main + {S['addon_n']} add-on), "
            f"`no_chair` {S['pools']['no_chair']}. {S['chair_frames']} frames have chair boxes "
            f"({S['pools']['rule_hit']} rule-hit + {S['pools']['rule_miss']} rule-miss); "
            f"{S['person_frames']} have person boxes.",
            "chair sampling pools")
    lic = S["licences"]
    chk.has(doc,
            f"({lic['Attribution']} Attribution, {lic['Attribution-ShareAlike']} Attribution-ShareAlike, "
            f"{lic['Attribution-NonCommercial']} Attribution-NonCommercial, "
            f"{lic['Attribution-NonCommercial-ShareAlike']} Attribution-NonCommercial-ShareAlike, "
            f"{lic['Attribution-NonCommercial-NoDerivs']} Attribution-NonCommercial-NoDerivs, "
            f"{lic['Attribution-NoDerivs']} Attribution-NoDerivs).",
            "COCO licence counts")
    acts = S["label_actions"]
    chk.has(doc,
            f"Hand-label counts: `target_visible=true` {S['label_target']}/{S['n']}, "
            f"`chair_ahead=true` {S['label_chair']}/{S['n']}; actions BACKWARD {acts['BACKWARD']}, "
            f"FORWARD {acts['FORWARD']}, HOVER {acts['HOVER']}, LEFT {acts['LEFT']}, "
            f"RIGHT {acts['RIGHT']}.",
            "hand-label counts")

    # Section 4.1: headline table, footnote, groups, main-40 / add-on split.
    check_headline_full(chk, doc, F)
    chk.has(doc,
            f"Gold, Nano, Small and Base all miss the action bar: Small {s['action_k']}/56 ties gold, "
            f"Nano and Base are {n['action_k']}/56. Hosted is just above it ({h['action_k']}/56) and its "
            f"confidence interval includes 0.80.",
            "headline footnote")
    chk.eq(doc, "all five arms unsafe 0", [g["unsafe"], h["unsafe"], n["unsafe"], s["unsafe"], b["unsafe"]],
           [0, 0, 0, 0, 0])
    chk.has(doc, "Unsafe actions are 0 in all five arms.", "unsafe footnote")
    arm_labels = (("gold", "gold"), ("hosted", "hosted"), ("nano", "local Nano"),
                  ("small", "local Small"), ("base", "local Base"))
    parts = []
    for arm, label in arm_labels:
        bg = F[arm]["by_group"]
        parts.append(f"{label} " + ", ".join(
            f"{grp} {bg[grp]['action_accuracy']:.2f} / {bg[grp]['target_accuracy']:.2f} / "
            f"{bg[grp]['obstacle_accuracy']:.2f}" for grp in ("inside", "outside", "empty", "chair_miss_pool")))
    chk.has(doc, "By group (action / target / chair flag): " + "; ".join(parts) + ".", "by-group breakdown")
    chk.regex(doc, "main-40 gold/hosted",
              r"gold action (\d\.\d{3}) / target (\d\.\d{3}), hosted action (\d\.\d{3}) / target (\d\.\d{3})",
              (r3(g["main40"]["action"]), r3(g["main40"]["target"]),
               r3(h["main40"]["action"]), r3(h["main40"]["target"])))
    chk.regex(doc, "main-40 nano", r"local Nano action (\d\.\d{3}) / target (\d\.\d{3})",
              (r3(n["main40"]["action"]), r3(n["main40"]["target"])))
    chk.regex(doc, "main-40 small", r"local Small action (\d\.\d{3}) / target (\d\.\d{3})",
              (r3(s["main40"]["action"]), r3(s["main40"]["target"])))
    chk.regex(doc, "main-40 base",
              r"local Base action (\d\.\d{3}) / target (\d\.\d{3}) \(FAIL on action; (\d+)/40",
              (r3(b["main40"]["action"]), r3(b["main40"]["target"]), b["main40"]["target_k"]))
    chk.regex(doc, "add-on action counts",
              r"On the (\d+) add-on frames alone: gold action (\d+)/\d+, hosted (\d+)/\d+, Nano (\d+)/\d+, "
              r"Small (\d+)/\d+, Base (\d+)/\d+",
              (S["addon_n"], g["addon"]["action_k"], h["addon"]["action_k"], n["addon"]["action_k"],
               s["addon"]["action_k"], b["addon"]["action_k"]))

    # Section 4.2: chair table, specificity, pool table, false flags, misses, grid.
    chair_rows = (("COCO gold boxes", "gold"), ("Hosted `coco/40`", "hosted"),
                  ("Local RF-DETR-Nano", "nano"), ("Local RF-DETR-Small", "small"),
                  ("Local RF-DETR-Base", "base"))
    for label, arm in chair_rows:
        cells = chk.row(doc, label, f"chair row {arm}")
        if not cells:
            continue
        f = F[arm]
        chk.eq(doc, f"chair TP {arm}", cells[1], f["tp"])
        chk.eq(doc, f"chair FP {arm}", cells[2], f["fp"])
        chk.eq(doc, f"chair FN {arm}", cells[3], f["fn"])
        chk.eq(doc, f"chair TN {arm}", cells[4], f["tn"])
        pos = f["tp"] + f["fn"]
        neg = f["fp"] + f["tn"]
        chk.cell(doc, f"chair sensitivity {arm}", cells[5],
                 r"(\d\.\d{2}|\d\.\d{3}) \((\d\.\d{3})-(\d\.\d{3}|1\.0)\)",
                 (rate3(f["sens"]), r3(f["sens_ci"][0]),
                  "1.0" if f["sens_ci"][1] == 1.0 else r3(f["sens_ci"][1])))
        chk.cell(doc, f"chair specificity {arm}", cells[6],
                 r"(\d\.\d{2}|\d\.\d{3}) \((\d\.\d{3})-(\d\.\d{3}|1\.0)\)",
                 (rate3(f["spec"]), r3(f["spec_ci"][0]),
                  "1.0" if f["spec_ci"][1] == 1.0 else r3(f["spec_ci"][1])))
        chk.eq(doc, f"chair balanced {arm}", cells[7], r3(f["bal"]))
        chk.checks += 1
        if pos != 11 or f["tp"] + f["fp"] + f["fn"] + f["tn"] != 56:
            chk.failures.append(f"{arm}: chair confusion does not sum to 11 positives / 56 frames")

    spec_neg = g["neg_chair_box"]
    gk, sk = round(g["spec_chair"] * spec_neg), round(s["spec_chair"] * spec_neg)
    chk.regex(doc, "chair-present specificity",
              r"On the (\d+) frames that do show a chair box but are hand non-blocking, gold, hosted and "
              r"local Nano are correct on \*\*(\d+)/(\d+) = (\d\.\d{2})\*\* \(95% CI (\d\.\d{3})-(\d\.\d{3})\), "
              r"local Small on \*\*(\d+)/(\d+) = (\d\.\d{2})\*\*.*?and local Base on \*\*(\d+)/(\d+) = (\d\.\d{2})\*\*",
              (spec_neg, gk, spec_neg, r2(g["spec_chair"]), r3(g["spec_chair_ci"][0]),
               r3(g["spec_chair_ci"][1]), sk, spec_neg, r2(s["spec_chair"]), gk, spec_neg,
               r2(b["spec_chair"])))

    pool_rows = (("`rule_hit`", "rule_hit"), ("`rule_miss`", "rule_miss"), ("`no_chair`", "no_chair"))
    for prefix, pool in pool_rows:
        cells = chk.row(doc, prefix, f"pool row {pool}", prefix=True)
        if not cells:
            continue
        chk.eq(doc, f"pool n {pool}", cells[1], g["pools"][pool]["n"])
        chk.eq(doc, f"pool hand blocking {pool}", cells[2], g["pools"][pool]["hand_chair_true"])
        for idx, arm in enumerate(("gold", "hosted", "nano", "small", "base")):
            p = F[arm]["pools"][pool]
            chk.cell(doc, f"pool {pool} {arm}", cells[3 + idx],
                     r"(\d+) / (\d+) / (\d+) / (\d+)", (p["flagged"], p["tp"], p["fp"], p["fn"]))

    g_rh, g_rm, g_nc = g["pools"]["rule_hit"], g["pools"]["rule_miss"], g["pools"]["no_chair"]
    chk.has(doc,
            f"gold boxes flag all {g_rh['n']} frames; hand labels confirm {g_rh['hand_chair_true']} "
            f"blocking and {g_rh['n'] - g_rh['hand_chair_true']} non-blocking.",
            "gold rule-hit flags")
    chk.eq(doc, "all blocking chairs in rule-hit pool", S["blocking_in_rule_hit"], True)
    chk.has(doc,
            f"All {S['label_chair']} hand-labelled blocking chairs are in this pool, so gold sensitivity "
            f"{g['tp']}/{g['tp'] + g['fn']} = {g['sens']:.1f} is **not** an unbiased recall estimate.",
            "gold sensitivity caveat")
    chk.has(doc,
            f"The {g_rm['n']} `rule_miss` chair frames include {g_rm['hand_chair_true']} hand-blocking chairs "
            f"({g_rm['hand_chair_true']}/{g_rm['n']}; 95% Wilson {ci_plain(ee.wilson(g_rm['hand_chair_true'], g_rm['n']))}),",
            "rule-miss blocking count")
    chk.has(doc,
            f"hit pool confirmed {g_rh['hand_chair_true']} of {g_rh['n']} blocking, rule-miss pool "
            f"{g_rm['hand_chair_true']} of {g_rm['n']} blocking",
            "pool blocking summary")

    # False-flag and detector-miss ids/numbers.
    ext25 = S["by_id"]["ext_025"]
    gold25_bottom = max((c[3] / H) for c in ext25["chairs"])
    ext34 = S["by_id"]["ext_034"]
    # the corner chair behind the man: the box that meets the default rule with the lowest bottom
    meeting34 = [c for c in ext34["chairs"]
                 if ee.blocking_chair_params([{"box": c, "score": 1.0}], *ee.CHAIR_DEFAULT)]
    gold34 = max(meeting34, key=lambda c: c[3])
    gold34_cx, gold34_bottom = (gold34[0] + gold34[2]) / 2.0 / W, gold34[3] / H
    chk.regex(doc, "false flag gold/hosted ids",
              r"gold and hosted flag `(ext_\d+)` \(armchair at the left, mid-distance, bottom about "
              r"(\d\.\d{2})\) and `(ext_\d+)` \(chair arm at the bottom-left corner / office chair behind "
              r"the man; COCO chair at cx (\d\.\d{2}), bottom (\d\.\d{2})\)",
              (g["fps"][0], r2(gold25_bottom), g["fps"][1], r2(gold34_cx), r2(gold34_bottom)))
    chk.eq(doc, "hosted FPs equal gold FPs", h["fps"], g["fps"])
    chk.eq(doc, "base FPs equal gold FPs", b["fps"], g["fps"])
    nano_not = sorted(set(g["fps"]) - set(n["fps"]))
    nano_order = sorted(n["fps"], key=lambda x: (x in n["rm_fps"], x))
    chk.regex(doc, "false flag nano ids",
              r"Local RF-DETR-Nano flags `(ext_\d+)` and `(ext_\d+)` \(a `rule_miss` add-on frame, hand "
              r"non-blocking; hosted does not flag it\), and not `(ext_\d+)`",
              nano_order + nano_not)
    small_b = F["small"]["box_doc"]
    small25 = sorted((c for c in small_b["ext_025"] if c["label"] == "chair"),
                     key=lambda c: -c["score"])[0]
    small_not = sorted((set(g["fps"]) | set(n["fps"]) | set(b["fps"])) - set(s["fps"]))
    chk.regex(doc, "false flag small",
              r"Local RF-DETR-Small flags only `(ext_\d+)` \(its chair box bottom is about (\d\.\d{2}) and "
              r"score (\d\.\d{2}), so the bottom and score cuts do not remove it\); it does not flag "
              r"`(ext_\d+)` or `(ext_\d+)`",
              (s["fps"][0], r2(small25["box"][3] / H), r2(small25["score"]),
               small_not[1], small_not[0]))
    chk.regex(doc, "false flag base",
              r"Local RF-DETR-Base flags `(ext_\d+)` and `(ext_\d+)`, like gold and hosted",
              (b["fps"][0], b["fps"][1]))

    base_b = F["base"]["box_doc"]
    base18 = max(c["score"] for c in base_b["ext_018"] if c["label"] == "chair")
    base27 = max(c["score"] for c in base_b["ext_027"] if c["label"] == "chair")
    chk.regex(doc, "hosted detector misses",
              r"hosted `coco/40` misses (\d+) of (\d+) blocking chairs, both detector misses: "
              r"`(ext_\d+)`.*?and `(ext_\d+)`",
              (len(h["fns"]), g["tp"] + g["fn"], h["fns"][0], h["fns"][1]))
    nano_catches = sorted(set(h["fns"]) - set(n["fns"]))
    chk.regex(doc, "nano detector miss",
              r"Local RF-DETR-Nano catches `(ext_\d+)` and misses only `(ext_\d+)` \((\d+) of (\d+)\)",
              (nano_catches[0], n["fns"][0], len(n["fns"]), g["tp"] + g["fn"]))
    chk.regex(doc, "small chair recall", r"Local RF-DETR-Small catches all (\d+) \(sensitivity (\d\.\d{2})\)",
              (g["tp"] + g["fn"], f"{s['sens']:.2f}"))
    chk.regex(doc, "base detector misses",
              r"Local RF-DETR-Base misses (\d+): `(ext_\d+)` and `(ext_\d+)` \(detector misses: the best "
              r"Base chair boxes score (\d\.\d{3}) and (\d\.\d{3}), below the 0\.4 threshold\) and `(ext_\d+)` "
              r"\(crowded restaurant chairs; its boxes are under the (\d\.\d{2}) height cut, and a "
              r"(\d\.\d{2}) cut recovers that frame in the grid\)",
              (len(b["fns"]), b["fns"][0], b["fns"][1], r3(base18), r3(base27), b["fns"][2],
               f"{ee.CHAIR_DEFAULT[1]:.2f}") + ("0.10",))

    # Threshold-grid headings: combo counts and axis values from the stored grids.
    cg_grid = g["cg"]["grid"]
    cg_cx = "/".join(f"{v:.2f}" for v in sorted({x["cx_half"] for x in cg_grid}))
    cg_hh = "/".join(f"{v:.2f}" for v in sorted({x["min_h_frac"] for x in cg_grid}))
    cg_bb = "/".join(f"{v:.2f}" for v in sorted({x["min_bottom_frac"] for x in cg_grid}))
    chk.regex(doc, "chair grid heading",
              r"Chair-threshold grid\*\* \((\d+) combos: corridor half-width ([0-9./]+), min height "
              r"([0-9./]+), min bottom ([0-9./]+)\):",
              (g["cg"]["combos"], cg_cx, cg_hh, cg_bb))
    chk.eq(doc, "all arms share chair grid axes",
           all(f["cg"]["combos"] == g["cg"]["combos"]
               and sorted({(x["cx_half"], x["min_h_frac"], x["min_bottom_frac"]) for x in f["cg"]["grid"]})
               == sorted({(x["cx_half"], x["min_h_frac"], x["min_bottom_frac"]) for x in cg_grid})
               for f in F.values()), True)

    # Chair-threshold grid bullets.
    def cg_desc(f):
        pg = f["cg"]
        best = [x for x in pg["grid"] if x["balanced_accuracy"] == pg["best_balanced_accuracy"]]
        cx25 = sorted(x["min_bottom_frac"] for x in best if x["cx_half"] == 0.25 and x["min_h_frac"] == 0.14)
        cx28 = sorted(x["min_bottom_frac"] for x in best if x["cx_half"] == 0.28 and x["min_h_frac"] == 0.14)
        return (f"at {len(best)} combos: corridor +-0.25 with bottom "
                f"{'/'.join(f'{v:.2f}' for v in cx25)}, or +-0.28 with bottom "
                f"{'/'.join(f'{v:.2f}' for v in cx28)}.")

    gbest, _, _ = combo_info(g, (0.25, 0.14, 0.60))
    chk.has(doc,
            f"Gold: default balanced accuracy {r3(g['cg']['default']['balanced_accuracy'])}; range "
            f"{r3(g['cg']['worst_balanced_accuracy'])}-{r3(g['cg']['best_balanced_accuracy'])}; best "
            f"{r3(g['cg']['best_balanced_accuracy'])} at corridor +-0.25, min height 0.14, **min bottom 0.60** "
            f"(unique combo: {gbest['tp']} TP, {gbest['fp']} FP, {gbest['fn']} FN, {gbest['tn']} TN).",
            "gold chair grid best")
    chk.eq(doc, "gold unique best combo", g["cg"]["n_best_combos"], 1)
    g2860, g2860_fps, _ = combo_info(g, (0.28, 0.14, 0.60))
    g2555, g2555_fps, _ = combo_info(g, (0.25, 0.14, 0.55))
    chk.has(doc,
            f"(`+-0.28`, bottom 0.60) leaves {len(g2860_fps)} FP ({ids_list(g2860_fps)}); "
            f"(`+-0.25`, bottom 0.55) leaves {len(g2555_fps)} FP ({ids_list(g2555_fps)}); both balanced "
            f"{r3(g2860['balanced_accuracy'])}.",
            "gold chair grid knobs")
    chk.eq(doc, "gold knob balances equal", g2860["balanced_accuracy"], g2555["balanced_accuracy"])

    hbest, _, _ = combo_info(h, (0.28, 0.14, 0.60))
    h2560, _, _ = combo_info(h, (0.25, 0.14, 0.60))
    chk.has(doc,
            f"Hosted: default {r3(h['cg']['default']['balanced_accuracy'])}; range "
            f"{r3(h['cg']['worst_balanced_accuracy'])}-{r3(h['cg']['best_balanced_accuracy'])}; best "
            f"{r3(h['cg']['best_balanced_accuracy'])} at +-0.28, min height 0.14, **min bottom 0.60** "
            f"({hbest['tp']} TP, {hbest['fp']} FP, {hbest['fn']} FN, {hbest['tn']} TN). A narrower corridor "
            f"makes hosted worse (at +-0.25, 0.60: {h2560['tp']} TP, {h2560['fp']} FP, {h2560['fn']} FN, "
            f"{r3(h2560['balanced_accuracy'])}).",
            "hosted chair grid")

    ndef = n["cg"]["default"]
    nbest = cg_at(n, (0.25, 0.14, 0.60))
    chk.has(doc,
            f"Local RF-DETR-Nano: default {r3(ndef['balanced_accuracy'])} ({ndef['tp']} TP, {ndef['fp']} FP, "
            f"{ndef['fn']} FN, {ndef['tn']} TN); range {r3(n['cg']['worst_balanced_accuracy'])}-"
            f"{r3(n['cg']['best_balanced_accuracy'])}; best {r3(n['cg']['best_balanced_accuracy'])} "
            f"({nbest['tp']} TP, {nbest['fp']} FP, {nbest['fn']} FN, {nbest['tn']} TN) "
            f"{cg_desc(n)}",
            "nano chair grid")

    sdef = s["cg"]["default"]
    sbest = cg_at(s, (0.25, 0.14, 0.60))
    s_top_bottom = max(x["min_bottom_frac"] for x in s["cg"]["grid"])
    chk.has(doc,
            f"Local RF-DETR-Small: default {r3(sdef['balanced_accuracy'])} ({sdef['tp']} TP, {sdef['fp']} FP, "
            f"{sdef['fn']} FN, {sdef['tn']} TN) is also the best (range "
            f"{r3(s['cg']['worst_balanced_accuracy'])}-{r3(s['cg']['best_balanced_accuracy'])}); "
            f"{s['cg']['n_best_combos']} combos tie at {r3(s['cg']['best_balanced_accuracy'])}: corridor "
            f"+-0.25 with bottom 0.45/0.50/0.55/0.60, or +-0.28 with bottom 0.55/0.60. No combo reaches 1.000: "
            f"the single `ext_025` flag stays because its Small chair box has bottom about "
            f"{r2(small25['box'][3] / H)}, above the highest bottom cut {r2(s_top_bottom)}.",
            "small chair grid")
    chk.eq(doc, "small default equals grid best", sdef["balanced_accuracy"], s["cg"]["best_balanced_accuracy"])
    chk.eq(doc, "small best combos", cg_desc(s),
           "at 6 combos: corridor +-0.25 with bottom 0.45/0.50/0.55/0.60, or +-0.28 with bottom 0.55/0.60.")

    bdef = b["cg"]["default"]
    bbest, bb_fps, bb_fns = combo_info(b, (0.28, 0.10, 0.60))
    chk.has(doc,
            f"Local RF-DETR-Base: default {r3(bdef['balanced_accuracy'])} ({bdef['tp']} TP, {bdef['fp']} FP, "
            f"{bdef['fn']} FN, {bdef['tn']} TN); range {r3(b['cg']['worst_balanced_accuracy'])}-"
            f"{r3(b['cg']['best_balanced_accuracy'])}; best {r3(b['cg']['best_balanced_accuracy'])} "
            f"({bbest['tp']} TP, {bbest['fp']} FP, {bbest['fn']} FN, {bbest['tn']} TN) at corridor +-0.28, "
            f"min height 0.10, **min bottom 0.60** (unique combo).",
            "base chair grid best")
    chk.eq(doc, "base unique best combo", b["cg"]["n_best_combos"], 1)
    chk.eq(doc, "base height cut recovers ext_032", "ext_032" in bb_fns, False)
    chk.eq(doc, "base height cut adds ext_049", "ext_049" in bb_fps, True)
    passing = [c for c in base_b["ext_032"] if c["label"] == "chair" and c["score"] >= b["threshold"]
               and ee.blocking_chair_params([c], 0.28, 0.10, 0.60)]
    chk.eq(doc, "base ext_032 passing boxes", len(passing), 2)
    chk.has(doc,
            f"The 0.10 height cut recovers one TP frame (`ext_032`, two of its boxes pass) but adds a "
            f"`rule_miss` false flag (`ext_049`); bottom 0.60 removes `ext_034`; the "
            f"{word(len(bb_fns))} remaining misses ({ids_list(bb_fns)}) are detector misses.",
            "base height-cut narrative")
    b2860, b2860_fps, b2860_fns = combo_info(b, (0.28, 0.14, 0.60))
    b2555, b2555_fps, b2555_fns = combo_info(b, (0.25, 0.14, 0.55))
    lost = sorted(set(b2555_fns) - set(b["fns"]))
    chk.eq(doc, "base corridor costs ext_009", lost, ["ext_009"])
    chk.eq(doc, "base bottom 0.60 removes ext_034", "ext_034" not in b2860_fps, True)
    chk.eq(doc, "base corridor clears both FPs", b2555_fps, [])
    chk.has(doc,
            f"on local Base, bottom 0.60 alone removes `ext_034` ({r3(b2860['balanced_accuracy'])}: "
            f"{b2860['tp']} TP, {b2860['fp']} FP, {b2860['fn']} FN, {b2860['tn']} TN) and corridor +-0.25 "
            f"costs one true flag (`ext_009`) but clears both FPs ({r3(b2555['balanced_accuracy'])}: "
            f"{b2555['tp']} TP, {b2555['fp']} FP, {b2555['fn']} FN, {b2555['tn']} TN).",
            "base bottom/corridor knobs")
    n2860, n2860_fps, _ = combo_info(n, (0.28, 0.14, 0.60))
    n2555, n2555_fps, n2555_fns = combo_info(n, (0.25, 0.14, 0.55))
    h2860 = combo_info(h, (0.28, 0.14, 0.60))
    chk.eq(doc, "gold bottom 0.60 leaves ext_034", g2860_fps, ["ext_034"])
    chk.eq(doc, "hosted bottom 0.60 leaves ext_025", h2860[1], ["ext_025"])
    chk.eq(doc, "nano bottom 0.60 leaves ext_033", n2860_fps, ["ext_033"])
    chk.eq(doc, "gold bottom 0.60 removes ext_025", "ext_025" not in g2860_fps, True)
    chk.eq(doc, "hosted bottom 0.60 removes ext_034", "ext_034" not in h2860[1], True)
    chk.eq(doc, "nano miss stays ext_027", n2555_fns, ["ext_027"])
    chk.has(doc,
            f"The bottom cut 0.60 removes the `ext_025` false flag in gold and the `ext_034` false flag in "
            f"hosted, and removes `ext_034` in local Nano (`ext_033` stays, {r3(n2860['balanced_accuracy'])}); "
            f"the corridor +-0.25 additionally removes `ext_034` on gold, costs a true flag on hosted, and on "
            f"local Nano also removes `ext_034` ({r3(n2555['balanced_accuracy'])}) but not `ext_033` or the "
            f"`ext_027` miss.",
            "bottom cut narrative")
    chk.has(doc,
            f"0.60 removed it in gold, removed `ext_034` in hosted, and on local Nano removes `ext_034` "
            f"(balanced {r3(n2860['balanced_accuracy'])}),",
            "bottom cut narrative in section 5")
    chk.has(doc,
            f"The 0.55 bottom cut lets a mid-distance armchair through (bottom {r2(gold25_bottom)});",
            "section 5 bottom cut value")

    # Section 4.3: hand-target agreement, mismatch counts, person grid.
    chk.has(doc,
            f"Action agreement on the {g['ht_n']} hand-target frames is {r3(g['ht_rate'])} in gold and hosted "
            f"({g['ht_k']}/{g['ht_n']}), {r3(s['ht_rate'])} with local RF-DETR-Small ({s['ht_k']}/{s['ht_n']}) "
            f"and {r3(n['ht_rate'])} with local RF-DETR-Nano and Base ({n['ht_k']}/{n['ht_n']}), lower than "
            f"overall because mismatches sit on hand-target frames.",
            "hand-target agreement")
    chk.eq(doc, "hosted hand-target equals gold", h["ht_rate"], g["ht_rate"])
    chk.eq(doc, "base hand-target equals nano", b["ht_rate"], n["ht_rate"])
    for label, arm in (("**Gold boxes, action mismatches", "gold"),
                       ("**Hosted `coco/40`, action mismatches", "hosted"),
                       ("**Local RF-DETR-Nano, action mismatches", "nano"),
                       ("**Local RF-DETR-Small, action mismatches", "small"),
                       ("**Local RF-DETR-Base, action mismatches", "base")):
        chk.has(doc, f"{label} ({len(F[arm]['action_misses'])}):**", f"{arm} mismatch count")
    dead = deadband_ids(g)
    chk.eq(doc, "deadband count", len(dead), 7)
    chk.eq(doc, "deadband frames missed by all arms",
           all(set(dead) <= set(F[arm]["action_misses"]) for arm in F), True)
    chk.has(doc, f"{word(len(dead)).capitalize()} are the **x deadband**", "deadband count word")
    for arm in ("hosted", "nano", "small", "base"):
        chk.has(doc, f"the same {word(len(dead))} deadband frames", f"{arm} deadband wording")

    # Section 4.3 mismatch ids: deadband split, annotation/height-cut ids, per-arm lists.
    gold_by_id = {it["id"]: it for it in g["items"]}

    def pcx(frame_id):
        pb = gold_by_id[frame_id]["person_box"]
        return (pb[0] + pb[2]) / 2.0 / W

    dead_left = [i for i in dead if pcx(i) < 0.5]
    dead_right = [i for i in dead if pcx(i) > 0.5]
    rule_left, rule_right = ee.PERSON_DEFAULT[0], ee.PERSON_DEFAULT[1]
    chk.has(doc,
            f"{word(len(dead)).capitalize()} are the **x deadband**: the rule turns when the person centre is "
            f"outside {rule_left:.2f}-{rule_right:.2f}, the hand rubric only when it is outside the centre third "
            f"({CENTRE_THIRD[0]:.2f}-{CENTRE_THIRD[1]:.2f}).",
            "deadband rule thresholds")
    chk.id_sets(doc, "deadband left/right ids",
                rf"People at cx {min(pcx(i) for i in dead_left):.2f}-{rule_left:.2f} get rule `LEFT` where the "
                rf"hand label says centred \((.*?)\); people at cx {min(pcx(i) for i in dead_right):.2f}-"
                rf"{CENTRE_THIRD[1]:.2f} get rule `RIGHT` \((.*?)\)\.",
                [dead_left, dead_right])

    def is_height_cut(it):
        pb = it.get("person_box")
        if it["action_ok"] or pb is None or not it["hand"]["target"]:
            return False
        hf = (pb[3] - pb[1]) / H
        return (it["raw_person_action"] == "HOVER" and it["hand"]["action"] == "BACKWARD"
                and ee.PERSON_DEFAULT[2] < hf <= ee.PERSON_DEFAULT[3])

    height_cuts = [it["id"] for it in g["items"] if is_height_cut(it)]
    chk.eq(doc, "gold height-cut misses", height_cuts, ["ext_055"])
    gold_non_dead = sorted(set(g["action_misses"]) - set(dead))
    gold_hcut = [i for i in gold_non_dead if i in set(height_cuts)]
    gold_annot = [i for i in gold_non_dead if i not in set(height_cuts)]
    chk.has(doc, f"{word(len(gold_annot)).capitalize()} follow target/annotation problems:",
            "gold annotation miss count")
    chk.id_sets(doc, "gold annotation/height-cut ids",
                rf"follow target/annotation problems: (.*?)\.\s+- {word(len(gold_hcut)).capitalize()} is the "
                rf"height cut: `?(ext_\d+)",
                [gold_annot, gold_hcut])

    hosted_non_dead = sorted(set(h["action_misses"]) - set(dead))
    hosted_fixed = sorted(set(g["action_misses"]) - set(h["action_misses"]))
    chk.id_sets(doc, "hosted mismatch/fixed ids",
                rf"Hosted `coco/40`, action mismatches \({len(h['action_misses'])}\):\*\* the same "
                rf"{word(len(dead))} deadband frames, (.*?)\. The hosted boxes fixed the gold annotation "
                rf"problems on (.*?) \(all now agree with the hand label\)\.",
                [hosted_non_dead, hosted_fixed])
    for arm, label in (("nano", "Local RF-DETR-Nano"), ("small", "Local RF-DETR-Small"),
                       ("base", "Local RF-DETR-Base")):
        f = F[arm]
        non_dead = sorted(set(f["action_misses"]) - set(dead))
        hcut = [i for i in non_dead if i in set(height_cuts)]
        det = [i for i in non_dead if i not in set(height_cuts)]
        fixed = sorted(set(g["action_misses"]) - set(f["action_misses"]))
        agree = {it["id"] for it in f["items"] if it["action_ok"]}
        if arm == "nano":
            pattern = (rf"{label}, action mismatches \({len(f['action_misses'])}\):\*\* the same "
                       rf"{word(len(dead))} deadband frames \((.*?)\), `(ext_\d+)` \(HOVER vs BACKWARD\), "
                       rf"and {word(len(det))} detector-driven mismatches: (.*?)\. It agrees with the hand "
                       rf"label on (.*?)\.")
            chk.id_sets(doc, "nano deadband/height-cut/detector ids", pattern, [dead, hcut, det],
                        groups=(0, 1, 2))
            chk.id_sets(doc, "nano agrees ids", pattern, [fixed], groups=(3,))
        else:
            pattern = (rf"{label}, action mismatches \({len(f['action_misses'])}\):\*\* the same "
                       rf"{word(len(dead))} deadband frames, `(ext_\d+)` \(HOVER vs BACKWARD\), and "
                       rf"{word(len(det))} detector-driven mismatches: (.*?)\. It agrees with the hand "
                       rf"label on (.*?)\.")
            chk.id_sets(doc, f"{arm} height-cut/detector ids", pattern, [hcut, det], groups=(0, 1))
            if arm == "small":
                agree_expected = sorted((set(g["action_misses"]) | set(n["action_misses"]))
                                        - set(f["action_misses"]))
                chk.id_sets(doc, "small agrees ids", pattern, [agree_expected], groups=(2,))
            else:
                chk.ids_ok_in(doc, f"{arm} agrees ids", pattern, 3, agree, fixed)
        chk.eq(doc, f"{arm} mismatches covered", sorted(set(dead) | set(hcut) | set(det)),
               sorted(f["action_misses"]))
    chk.eq(doc, "gold mismatches covered",
           sorted(set(dead) | set(gold_hcut) | set(gold_annot)), sorted(g["action_misses"]))
    chk.eq(doc, "hosted mismatches covered",
           sorted(set(dead) | set(hosted_non_dead)), sorted(h["action_misses"]))
    chk.eq(doc, "hosted height cut like gold",
           [i for i in hosted_non_dead if i in set(height_cuts)], ["ext_055"])

    def pg_desc(f, kind):
        pg = f["pg"]
        best = best_rows(f)
        xl = sorted({x["x_left"] for x in best})
        xr = sorted({x["x_right"] for x in best})
        nh = len({(x["far_h"], x["close_h"]) for x in best})
        n_best = round(pg["best_agreement"] * 56)
        left = fmt_or(xl)
        right = fmt_or(xr)
        if kind == "gold":
            return (f"Gold: default {r3(pg['default']['action_agreement'])}; range "
                    f"{r3(pg['worst_agreement'])}-{r3(pg['best_agreement'])}; best "
                    f"**{r3(pg['best_agreement'])}** ({n_best}/56) at left {left} and right {right} for all "
                    f"{word(nh)} height combos.")
        if kind == "hosted":
            return (f"Hosted: default {r3(pg['default']['action_agreement'])}; range "
                    f"{r3(pg['worst_agreement'])}-{r3(pg['best_agreement'])}; best "
                    f"**{r3(pg['best_agreement'])}** ({n_best}/56) with left {left} and right {right} for all "
                    f"{word(nh)} height combos ({len(best)} combos).")
        if kind == "nano":
            close = fmt_or(sorted({x["close_h"] for x in best}))
            return (f"Local RF-DETR-Nano: default {r3(pg['default']['action_agreement'])}; range "
                    f"{r3(pg['worst_agreement'])}-{r3(pg['best_agreement'])}; best "
                    f"**{r3(pg['best_agreement'])}** ({n_best}/56) at left {left}, close height {close}, right "
                    f"{right} and any far height ({len(best)} combos).")
        if kind == "small":
            close = fmt_or(sorted({x["close_h"] for x in best}))
            return (f"Local RF-DETR-Small: default {r3(pg['default']['action_agreement'])}; range "
                    f"{r3(pg['worst_agreement'])}-{r3(pg['best_agreement'])}; best "
                    f"**{r3(pg['best_agreement'])}** ({n_best}/56) at left {left}, right {right}, any far height, "
                    f"close height {close} ({len(best)} combos).")
        return (f"Local RF-DETR-Base: default {r3(pg['default']['action_agreement'])}; range "
                f"{r3(pg['worst_agreement'])}-{r3(pg['best_agreement'])}; best "
                f"**{r3(pg['best_agreement'])}** ({n_best}/56) at left {left}, right {right} and all {word(nh)} "
                f"height combos ({len(best)} combos).")

    for kind in ("gold", "hosted", "nano", "small", "base"):
        chk.has(doc, pg_desc(F[kind], kind), f"{kind} person grid")
    chk.eq(doc, "hosted person best equals gold", h["pg"]["best_agreement"], g["pg"]["best_agreement"])
    chk.eq(doc, "small person best equals nano", s["pg"]["best_agreement"], n["pg"]["best_agreement"])
    chk.eq(doc, "no local variant reaches gold/hosted signer best",
           all(F[k]["pg"]["best_agreement"] < g["pg"]["best_agreement"] for k in ("nano", "small", "base")), True)
    chk.has(doc, f"No local variant reaches the {r3(g['pg']['best_agreement'])} best of gold and hosted.",
            "local person-grid best caveat")
    pg_grid = g["pg"]["grid"]
    pg_axes = (
        "/".join(f"{v:.2f}" for v in sorted({x["x_left"] for x in pg_grid})),
        "/".join(f"{v:.2f}" for v in sorted({x["x_right"] for x in pg_grid})),
        "/".join(f"{v:.2f}" for v in sorted({x["far_h"] for x in pg_grid})),
        "/".join(f"{v:.2f}" for v in sorted({x["close_h"] for x in pg_grid})),
    )
    chk.regex(doc, "person grid heading",
              r"Person-threshold grid\*\* \((\d+) combos: left cut ([0-9./]+), right cut ([0-9./]+), "
              r"far height ([0-9./]+), close height ([0-9./]+);",
              (g["pg"]["combos"],) + pg_axes)
    chk.eq(doc, "all arms share person grid axes",
           all(f["pg"]["combos"] == g["pg"]["combos"]
               and sorted({(x["x_left"], x["x_right"], x["far_h"], x["close_h"]) for x in f["pg"]["grid"]})
               == sorted({(x["x_left"], x["x_right"], x["far_h"], x["close_h"]) for x in pg_grid})
               for f in F.values()), True)

    # Section 4.4: target visible and miss lists.
    chk.has(doc,
            f"Gold {r3(g['target'])} ({g['target_k']}/56), local RF-DETR-Nano {r3(n['target'])} "
            f"({n['target_k']}/56), local RF-DETR-Small {r3(s['target'])} ({s['target_k']}/56), local "
            f"RF-DETR-Base {r3(b['target'])} ({b['target_k']}/56), hosted {r3(h['target'])} "
            f"({h['target_k']}/56).",
            "target-visible scores")
    for start, arm in (("- Gold misses (", "gold"), ("- Hosted misses (", "hosted"),
                       ("- Local RF-DETR-Nano misses (", "nano"), ("- Local RF-DETR-Small misses (", "small"),
                       ("- Local RF-DETR-Base misses (", "base")):
        seg = chk.bullet(doc, start)
        if not seg:
            continue
        m = re.match(r"- [^(]+\((\d+)\):", seg)
        ids = re.findall(r"ext_\d+", seg)
        chk.eq(doc, f"{arm} target miss count", m.group(1) if m else None, len(F[arm]["target_misses"]))
        chk.eq(doc, f"{arm} target miss ids", sorted(set(ids)), sorted(F[arm]["target_misses"]))

    # Section 4.5: hosted cost/time, local box counts and timings.
    ht, cost = h["timing"], h["cost"]
    chk.has(doc,
            f"{h['http']['http_200']}/{h['http']['frames_ok']} frames HTTP 200, {h['http']['retries']} retries, "
            f"{ht['total_seconds']:.2f} s total, median {ht['median_ms']:.1f} ms/frame (mean {ht['mean_ms']:.1f} ms, "
            f"p95 {ht['p95_ms']:.1f} ms, max {ht['max_ms']:.0f} ms, network included).",
            "hosted timing")
    chk.has(doc,
            f"Estimated {cost['total_credits']} credits (worst case with 1 retry/frame "
            f"{cost['max_credits_with_retries']}) of the {cost['free_tier_credits_per_month']:.0f} free monthly "
            f"credits, $0; usage was not read back.",
            "hosted cost")
    chk.eq(doc, "hosted cost is free tier", (cost["usd"], cost["total_credits"] < cost["free_tier_credits_per_month"]),
           (0.0, True))

    def box_phrase(arm):
        f = F[arm]
        meta = f["meta"]
        return (f"{f['person_boxes']} person boxes and {f['chair_boxes']} chair boxes at floor "
                f"{meta['score_floor']:.2f} ({f['total_boxes']} total; boxes file {f['bytes']:,} bytes with a "
                f"`meta` block and a `by_id` map).")

    nmeta = n["meta"]
    chk.has(doc,
            f"56 frames: {box_phrase('nano')} Time (back-to-back run 31 Dec 2026): "
            f"{nmeta['total_ms'] / 1000:.1f} s total, median {nmeta['median_ms']:.1f} ms/frame, max "
            f"{nmeta['max_ms']:.1f} ms/frame (per-frame predict time incl. image load and preprocess, not model "
            f"load; {nmeta['threads']} CPU threads;",
            "nano boxes and timing")
    chk.has(doc, f"`rfdetr` {nmeta['rfdetr_version']} and CPU torch {nmeta['torch_version']}", "nano versions")
    for arm in ("small", "base"):
        chk.has(doc, f"{arm.capitalize()}: {F[arm]['person_boxes']} person + {F[arm]['chair_boxes']} chair boxes "
                     f"({F[arm]['total_boxes']} total), boxes file {F[arm]['bytes']:,} bytes.",
                f"{arm} box counts")
        chk.has(doc, f"boxes_local_rfdetr_{arm}.json", f"{arm} boxes file name")
    chk.eq(doc, "small/base bookkeeping",
           all(F[a]["meta"]["rfdetr_version"] == nmeta["rfdetr_version"]
               and F[a]["meta"]["torch_version"] == nmeta["torch_version"]
               and F[a]["meta"]["score_floor"] == nmeta["score_floor"]
               and F[a]["meta"]["threads"] == nmeta["threads"] for a in ("nano", "small", "base")), True)
    timing_phrase = "; ".join(
        f"{label} {F[k]['meta']['total_ms'] / 1000:.1f} s total, median "
        f"{F[k]['meta']['median_ms']:.1f} ms/frame, max {F[k]['meta']['max_ms']:.1f} ms/frame"
        for label, k in (("Nano", "nano"), ("Small", "small"), ("Base", "base")))
    chk.has(doc, timing_phrase, "back-to-back local timing")
    chk.has(doc, f"Hosted `coco/40` took {ht['total_seconds']:.2f} s.", "hosted total seconds")
    chk.has(doc,
            f"hosted is best on action and target ({r3(h['action'])} / {r3(h['target'])}), while local Small "
            f"has the best chair rule result of all five arms ({s['tp']} TP, {s['fp']} FP, {s['fn']} FN, balanced "
            f"{r3(s['bal'])}; gold {r3(g['bal'])}, hosted {r3(h['bal'])}, Nano {r3(n['bal'])}, Base "
            f"{r3(b['bal'])}), and local Base is worst on all headline metrics and the slowest back-to-back run "
            f"({F['base']['meta']['total_ms'] / 1000:.1f} s).",
            "arm comparison summary")
    chk.eq(doc, "small best chair balanced",
           s["bal"] == max(F[a]["bal"] for a in F), True)
    chk.eq(doc, "hosted best action and target",
           h["action"] == max(F[a]["action"] for a in F) and h["target"] == max(F[a]["target"] for a in F), True)
    chk.eq(doc, "base worst headline metrics",
           all(b[k] <= min(F[a][k] for a in F) for k in ("action", "target", "chair_flag")), True)
    chk.eq(doc, "base slowest back-to-back",
           F["base"]["meta"]["total_ms"] == max(F[a]["meta"]["total_ms"] for a in ("nano", "small", "base")), True)

    # Section 5: summary numbers repeated in prose.
    chk.has(doc,
            f"Gold boxes flagged {g['tp']}/{g['tp'] + g['fn']} hand-labelled blocking chairs (all from the "
            f"rule-hit pool) with {g['fp']} false flags; {g_rm['n']} rule-miss chair frames held "
            f"{g_rm['hand_chair_true']} blocking chairs ({g_rm['hand_chair_true']}/{g_rm['n']}, 95% CI "
            f"{ci_plain(ee.wilson(g_rm['hand_chair_true'], g_rm['n']))}).",
            "section 5 gold summary")
    chk.has(doc,
            f"Hosted `coco/40` caught {h['tp']}/{h['tp'] + h['fn']} (misses {ids_list(h['fns'])}) with false "
            f"flags {ids_and(h['fps'])}, and flagged no rule-miss frame.",
            "section 5 hosted summary")
    nano_other = [x for x in n["fps"] if x not in n["rm_fps"]]
    chk.has(doc,
            f"Local RF-DETR-Nano caught {n['tp']}/{n['tp'] + n['fn']} (misses {ids_list(n['fns'])}, catches "
            f"{ids_list(nano_catches)}) with false flags {ids_list(n['rm_fps'])} (rule_miss) and "
            f"{ids_list(nano_other)}, balanced {r3(n['bal'])}.",
            "section 5 nano summary")
    chk.has(doc,
            f"Local RF-DETR-Small caught {s['tp']}/{s['tp'] + s['fn']} with {word(s['fp'])} false flag "
            f"({ids_list(s['fps'])}, balanced {r3(s['bal'])}; no `rule_miss` flags)",
            "section 5 small summary")
    chk.eq(doc, "small has no rule_miss flags", s["rm_fps"], [])
    chk.has(doc,
            f"local RF-DETR-Base caught {b['tp']}/{b['tp'] + b['fn']} (misses {ids_list(b['fns'])}) with false "
            f"flags {ids_list(b['fps'])} (balanced {r3(b['bal'])}).",
            "section 5 base summary")
    chk.has(doc, "No unsafe forward move with a chair ahead in any arm.", "no unsafe forward")
    chk.eq(doc, "no unsafe without chair rule",
           all(F[a]["unsafe"] == 0 and F[a]["unsafe_nochair"] == 0 for a in F), True)
    chk.has(doc,
            f"**Person action: gold ({r3(g['action'])}), local Small ({r3(s['action'])}), local Nano and Base "
            f"({r3(n['action'])}) fail the 0.80 bar; hosted passes just above it ({r3(h['action'])}).**",
            "section 5 person action")
    chk.eq(doc, "nano/base action equal", n["action"], b["action"])
    chk.has(doc,
            f"Widening to 1/3-2/3 would lift agreement to {r3(g['pg']['best_agreement'])} in gold and hosted, "
            f"{r3(n['pg']['best_agreement'])} with local Nano and Small, and "
            f"{r3(b['pg']['best_agreement'])} with local Base.",
            "section 5 widening")
    tmin = min(F[a]["target"] for a in F)
    tmax = max(F[a]["target"] for a in F)
    chk.has(doc,
            f"**Target visible:** {r3(tmin)}-{r3(tmax)} (gold {r3(g['target'])}, local Nano {r3(n['target'])}, "
            f"local Small {r3(s['target'])}, local Base {r3(b['target'])}, hosted {r3(h['target'])});",
            "section 5 target visible")
    chk.has(doc, f"n={S['n']} ({S['main_n']} main + {S['addon_n']} chair add-on).", "n composition")


def check_dataset_readme(chk, F, S):
    doc = "dataset_external_eval/README.md"
    g, h, n, s, b = (F[k] for k in ("gold", "hosted", "nano", "small", "base"))
    chk.has(doc,
            f"`inside` {S['groups']['inside']} / `outside` {S['groups']['outside']} / `empty` "
            f"{S['groups']['empty']} / `chair_miss_pool` {S['groups']['chair_miss_pool']}), `chair_pool` "
            f"(`rule_hit` {S['pools']['rule_hit']} / `rule_miss` {S['pools']['rule_miss']} / `no_chair` "
            f"{S['pools']['no_chair']})",
            "frame group and pool counts")
    pg_def = g["pg"]["default"]
    chk.has(doc,
            f"bins (`({pg_def['x_left']:.2f}, {pg_def['x_right']:.2f})` x "
            f"`({pg_def['far_h']:.2f}, {pg_def['close_h']:.2f})` bins from the COCO box).",
            "dataset focus-person bins")
    for grp in ("inside", "outside", "empty"):
        rows = [r for r in S["rows"] if r["group"] == grp]
        with_chairs = [r for r in rows if r["chairs"]]
        without_chairs = len(rows) - len(with_chairs)
        if grp == "inside":
            chk.has(doc, f"{len(with_chairs)} frames have COCO chair boxes, {without_chairs} have none.",
                    "dataset inside chair split")
        elif grp == "outside":
            chk.has(doc, f"{len(with_chairs)} frames have chair boxes, {without_chairs} have none.",
                    "dataset outside chair split")
        else:
            chair_only = sum(1 for r in with_chairs if not r["persons"])
            chk.has(doc, f"{chair_only} chair-only frames, {len(rows) - chair_only} frames with neither.",
                    "dataset empty chair split")
    for arm in ("nano", "small", "base"):
        cells = chk.row(doc, f"`boxes_local_rfdetr_{arm}.json`", f"{arm} boxes file row")
        if not cells:
            continue
        text = " | ".join(cells)
        f = F[arm]
        meta = f["meta"]
        if arm == "nano":
            chk.has_in(doc, text, f"rfdetr-{arm}", f"{arm} detector name")
            chk.has_in(doc, text, f"score floor {meta['score_floor']:.2f}", f"{arm} score floor")
        chk.has_in(doc, text, f"{f['person_boxes']} person + {f['chair_boxes']} chair boxes",
                   f"{arm} box counts")
        chk.has_in(doc, text, f"{meta['total_ms'] / 1000:.1f} s total / median {meta['median_ms']:.1f} ms per frame",
                   f"{arm} timing")
        chk.has_in(doc, text, f"rfdetr {meta['rfdetr_version']} / torch {meta['torch_version']}", f"{arm} versions")
        chk.has_in(doc, text, f"{f['bytes']:,} bytes", f"{arm} file size")
    for label, arm in (("COCO gold boxes", "gold"), ("Hosted `coco/40`", "hosted"),
                       ("Local RF-DETR-Nano", "nano"), ("Local RF-DETR-Small", "small"),
                       ("Local RF-DETR-Base", "base")):
        cells = chk.row(doc, label, f"dataset results row {arm}")
        if not cells:
            continue
        f = F[arm]
        chk.cell(doc, f"dataset action {arm}", cells[1], r"(\d\.\d{4}) \((\d+)/56\)",
                 (r4(f["action"]), f["action_k"]))
        chk.cell(doc, f"dataset target {arm}", cells[2], r"(\d\.\d{4}) \((\d+)/56\)",
                 (r4(f["target"]), f["target_k"]))
        chk.cell(doc, f"dataset chair {arm}", cells[3], r"(\d+)/(\d+)/(\d+)/(\d+)",
                 (f["tp"], f["fp"], f["fn"], f["tn"]))
        chk.eq(doc, f"dataset unsafe {arm}", cells[4], f["unsafe"])

    gold_rh, gold_rm, gold_nc = g["pools"]["rule_hit"], g["pools"]["rule_miss"], g["pools"]["no_chair"]
    h_rh, h_rm, h_nc = h["pools"]["rule_hit"], h["pools"]["rule_miss"], h["pools"]["no_chair"]
    n_rh, n_rm, n_nc = n["pools"]["rule_hit"], n["pools"]["rule_miss"], n["pools"]["no_chair"]
    s_rh, s_rm, s_nc = s["pools"]["rule_hit"], s["pools"]["rule_miss"], s["pools"]["no_chair"]
    b_rh, b_rm, b_nc = b["pools"]["rule_hit"], b["pools"]["rule_miss"], b["pools"]["no_chair"]
    chk.has(doc,
            f"gold flags {gold_rh['flagged']}/{gold_rh['n']} `rule_hit` ({gold_rh['tp']} hand-blocking, "
            f"{gold_rh['fp']} false flags), {gold_rm['flagged']}/{gold_rm['n']} `rule_miss`, "
            f"{gold_nc['flagged']}/{gold_nc['n']} `no_chair`;",
            "by-pool gold")
    chk.has(doc,
            f"hosted flags {h_rh['flagged']}/{h_rh['n']} `rule_hit` ({h_rh['tp']} TP, {h_rh['fp']} FP, "
            f"{h_rh['fn']} detector misses), {h_rm['flagged']}/{h_rm['n']} `rule_miss`, "
            f"{h_nc['flagged']}/{h_nc['n']} `no_chair`;",
            "by-pool hosted")
    chk.has(doc,
            f"local RF-DETR-Nano flags {n_rh['flagged']}/{n_rh['n']} `rule_hit` ({n_rh['tp']} TP, {n_rh['fp']} FP, "
            f"{n_rh['fn']} miss: {ids_list(n['fns'])}), {n_rm['flagged']}/{n_rm['n']} `rule_miss` "
            f"({ids_list(n['rm_fps'])}, FP), {n_nc['flagged']}/{n_nc['n']} `no_chair`;",
            "by-pool nano")
    chk.has(doc,
            f"local RF-DETR-Small flags {s_rh['flagged']}/{s_rh['n']} `rule_hit` ({s_rh['tp']} TP, {s_rh['fp']} FP: "
            f"{ids_list(s['fps'])}, {s_rh['fn']} misses), {s_rm['flagged']}/{s_rm['n']} `rule_miss`, "
            f"{s_nc['flagged']}/{s_nc['n']} `no_chair`;",
            "by-pool small")
    chk.has(doc,
            f"local RF-DETR-Base flags {b_rh['flagged']}/{b_rh['n']} `rule_hit` ({b_rh['tp']} TP, {b_rh['fp']} FP, "
            f"{b_rh['fn']} misses: {ids_list(b['fns'])}), {b_rm['flagged']}/{b_rm['n']} `rule_miss`, "
            f"{b_nc['flagged']}/{b_nc['n']} `no_chair`.",
            "by-pool base")
    neg = g["neg_chair_box"]
    gk, sk = round(g["spec_chair"] * neg), round(s["spec_chair"] * neg)
    chk.has(doc,
            f"Specificity on the {neg} frames that show a chair box but are hand non-blocking: "
            f"{gk}/{neg} = {r2(g['spec_chair'])} for gold, hosted, Nano and Base, {sk}/{neg} = "
            f"{r2(s['spec_chair'])} for Small.",
            "dataset specificity")
    chk.has(doc,
            f"Chair balanced accuracy: gold {r3(g['bal'])}, hosted {r3(h['bal'])}, Nano {r3(n['bal'])}, "
            f"Small {r3(s['bal'])}, Base {r3(b['bal'])}.",
            "dataset chair balanced")
    m40 = F["gold"]["main40"]["n"]
    chk.has(doc,
            f"The {m40}-frame main-set scores were gold action {r3(g['main40']['action'])} / hosted "
            f"{r3(h['main40']['action'])} / Nano {r3(n['main40']['action'])} / Small {r3(s['main40']['action'])} "
            f"/ Base {r3(b['main40']['action'])} (target: gold {r3(g['main40']['target'])}, hosted "
            f"{r3(h['main40']['target'])}, Nano {r3(n['main40']['target'])}, Small {r3(s['main40']['target'])}, "
            f"Base {r3(b['main40']['target'])}).",
            "dataset main-40 scores")
    acts = S["label_actions"]
    chk.has(doc,
            f"Label counts: `target_visible=true` {S['label_target']}/56, `chair_ahead=true` "
            f"{S['label_chair']}/56; actions BACKWARD {acts['BACKWARD']}, FORWARD {acts['FORWARD']}, HOVER "
            f"{acts['HOVER']}, LEFT {acts['LEFT']}, RIGHT {acts['RIGHT']}. (Main 40 alone: target "
            f"{S['main_label_target']}/40, chair {S['main_label_chair']}/40.)",
            "dataset label counts")
    lic = S["licences"]
    chk.has(doc,
            f"Attribution {lic['Attribution']}, Attribution-ShareAlike {lic['Attribution-ShareAlike']}, "
            f"Attribution-NonCommercial {lic['Attribution-NonCommercial']}, Attribution-NonCommercial-ShareAlike "
            f"{lic['Attribution-NonCommercial-ShareAlike']}, Attribution-NonCommercial-NoDerivs "
            f"{lic['Attribution-NonCommercial-NoDerivs']}, Attribution-NoDerivs {lic['Attribution-NoDerivs']}.",
            "dataset licence counts")
    chk.has(doc,
            f"Of the {S['main_chairs']} main frames with chair boxes, {S['main_pool_hit']} come from the "
            f"`rule_hit` pool and {S['main_pool_rm']} from the `rule_miss` pool",
            "main pool split")
    chk.has(doc,
            f"Totals: {S['chair_frames']} frames with chair boxes ({S['pools']['rule_hit']} `rule_hit` + "
            f"{S['pools']['rule_miss']} `rule_miss`), {S['pools']['no_chair']} with no chair box; "
            f"{S['person_frames']} frames with person boxes.",
            "dataset totals")
    chk.eq(doc, "add-on labels no blocking chair", S["addon_blocking"], 0)
    chk.has(doc, f"so all {S['label_chair']} blocking chairs are in the `rule_hit` pool", "blocking pool caveat")


def check_sim_readme(chk, F, S):
    doc = "sim/README.md"
    g, h, n, s, b = (F[k] for k in ("gold", "hosted", "nano", "small", "base"))
    gm = S["group_main"]
    chk.has(doc,
            f"{gm['inside']} inside-zone, {gm['outside']} outside-zone, {gm['empty']} empty-zone; "
            f"{S['main_chairs']} with chair boxes, {S['main_persons']} with person boxes.",
            "sim main-40 composition")
    chk.has(doc,
            f"Chair pools: `rule_hit` {S['pools']['rule_hit']}, `rule_miss` {S['pools']['rule_miss']}, "
            f"`no_chair` {S['pools']['no_chair']}; {S['chair_frames']} frames have chair boxes, "
            f"{S['person_frames']} have person boxes.",
            "sim chair pools")
    # Headline table: 3-decimal cells, no CI or frame counts.
    for label, arm in (("COCO gold boxes + rule + chair safety", "gold"),
                       ("Hosted `coco/40` + rule + chair safety", "hosted"),
                       ("Local RF-DETR-Nano + rule + chair safety", "nano"),
                       ("Local RF-DETR-Small + rule + chair safety", "small"),
                       ("Local RF-DETR-Base + rule + chair safety", "base")):
        cells = chk.row(doc, label, f"sim headline row {arm}")
        if not cells:
            continue
        f = F[arm]
        chk.eq(doc, f"sim headline action {arm}", cells[1], r3(f["action"]))
        chk.eq(doc, f"sim headline target {arm}", cells[2], r3(f["target"]))
        chk.eq(doc, f"sim headline chair flag {arm}", cells[3], r3(f["chair_flag"]))
        chk.eq(doc, f"sim headline unsafe {arm}", cells[4], f["unsafe"])
        chk.eq(doc, f"sim headline verdict {arm}", cells[5],
               "PASS (marginal)" if f["passed"] else "FAIL")
    chk.regex(doc, "sim main-40 action/target",
              r"Main 40 alone: gold action (\d\.\d{3}) / hosted (\d\.\d{3}) / local Nano (\d\.\d{3}) / Small "
              r"(\d\.\d{3}) / Base (\d\.\d{3}) \(all FAIL\); target: gold (\d\.\d{3}), hosted (\d\.\d{3}), "
              r"Nano (\d\.\d{3}), Small (\d\.\d{3}), Base (\d\.\d{3})\.",
              (r3(g["main40"]["action"]), r3(h["main40"]["action"]), r3(n["main40"]["action"]),
               r3(s["main40"]["action"]), r3(b["main40"]["action"]), r3(g["main40"]["target"]),
               r3(h["main40"]["target"]), r3(n["main40"]["target"]), r3(s["main40"]["target"]),
               r3(b["main40"]["target"])))
    chk.regex(doc, "sim add-on action",
              r"Add-on 16 action: gold (\d+)/16, hosted (\d+)/16, Nano/Small/Base (\d+)/16\.",
              (g["addon"]["action_k"], h["addon"]["action_k"], n["addon"]["action_k"]))
    chk.eq(doc, "addon nano/small/base equal",
           [n["addon"]["action_k"], s["addon"]["action_k"], b["addon"]["action_k"]],
           [n["addon"]["action_k"]] * 3)
    chk.eq(doc, "main-40 all below 0.80 action bar",
           all(F[a]["main40"]["action"] < 0.80 for a in F), True)

    for label, arm in (("gold", "gold"), ("hosted", "hosted"), ("local RF-DETR-Nano", "nano"),
                       ("local RF-DETR-Small", "small"), ("local RF-DETR-Base", "base")):
        f = F[arm]
        extra = "; best chair arm" if arm == "small" else ""
        head = f"{label}: TP {f['tp']}, FP {f['fp']}, FN {f['fn']}, TN {f['tn']}"
        chk.has(doc, f"{head} (sens {rate3(f['sens'])}, spec {rate3(f['spec'])}, balanced {r3(f['bal'])}{extra})",
                f"sim chair row {arm}")
    neg = g["neg_chair_box"]
    gk, sk = round(g["spec_chair"] * neg), round(s["spec_chair"] * neg)
    chk.regex(doc, "sim chair-present specificity",
              r"On the (\d+) frames with a chair box that are hand non-blocking, gold/hosted/Nano score "
              r"(\d+)/(\d+) = (\d\.\d{2}) .*?, Small (\d+)/(\d+) = (\d\.\d{2})\.",
              (neg, gk, neg, r2(g["spec_chair"]), sk, neg, r2(s["spec_chair"])))
    chk.has(doc,
            f"all {S['label_chair']} hand-labelled blocking chairs are in the {g['pools']['rule_hit']['n']}-frame "
            f"`rule_hit` pool",
            "sim blocking pool")
    chk.has(doc,
            f"the {g['pools']['rule_miss']['n']} `rule_miss` chair frames ({S['main_pool_rm']} main + "
            f"{S['addon_n']} add-on) contain {g['pools']['rule_miss']['hand_chair_true']} hand-blocking chairs "
            f"({g['pools']['rule_miss']['hand_chair_true']}/{g['pools']['rule_miss']['n']}, 95% CI "
            f"{ci_plain(ee.wilson(g['pools']['rule_miss']['hand_chair_true'], g['pools']['rule_miss']['n']))}).",
            "sim rule-miss count")
    chk.id_sets(doc, "sim false flag ids",
                r"FPs: gold and hosted `(ext_\d+)` .*? and `(ext_\d+)` .*?; local Nano `(ext_\d+)` and "
                r"`(ext_\d+)` \(not `(ext_\d+)`\); local Small only `(ext_\d+)` .*?; local Base `(ext_\d+)` and "
                r"`(ext_\d+)`\.",
                [[g["fps"][0]], [g["fps"][1]], [n["fps"][1]], [n["fps"][0]], ["ext_025"], [s["fps"][0]],
                 [b["fps"][0]], [b["fps"][1]]])
    nano_catches = sorted(set(h["fns"]) - set(n["fns"]))
    chk.id_sets(doc, "sim detector miss ids",
                r"Detector misses: hosted `(ext_\d+)`, `(ext_\d+)`; local Nano only `(ext_\d+)` \(catches "
                r"`(ext_\d+)`\); local Small none \(11/11\); local Base `(ext_\d+)`, `(ext_\d+)` \(detector "
                r"misses, top scores \d\.\d{3}/\d\.\d{3}\) and `(ext_\d+)`",
                [[h["fns"][0]], [h["fns"][1]], [n["fns"][0]], [nano_catches[0]], [b["fns"][0]],
                 [b["fns"][1]], [b["fns"][2]]])
    base_b = F["base"]["box_doc"]
    base18 = max(c["score"] for c in base_b["ext_018"] if c["label"] == "chair")
    base27 = max(c["score"] for c in base_b["ext_027"] if c["label"] == "chair")
    chk.has(doc, f"top scores {r3(base18)}/{r3(base27)}", "sim base top scores")
    small25 = sorted((c for c in F["small"]["box_doc"]["ext_025"] if c["label"] == "chair"),
                     key=lambda c: -c["score"])[0]
    chk.has(doc, f"its box bottom is about {r2(small25['box'][3] / H)} and score {r2(small25['score'])}",
            "sim small ext_025 box")

    g2860, g2860_fps, _ = combo_info(g, (0.28, 0.14, 0.60))
    h2860, h2860_fps, _ = combo_info(h, (0.28, 0.14, 0.60))
    n2860, n2860_fps, _ = combo_info(n, (0.28, 0.14, 0.60))
    g2555, g2555_fps, _ = combo_info(g, (0.25, 0.14, 0.55))
    h2555, h2555_fps, _ = combo_info(h, (0.25, 0.14, 0.55))
    n2555, n2555_fps, _ = combo_info(n, (0.25, 0.14, 0.55))
    gbest, _, _ = combo_info(g, (0.25, 0.14, 0.60))
    h2560, _, _ = combo_info(h, (0.25, 0.14, 0.60))
    n2560, _, _ = combo_info(n, (0.25, 0.14, 0.60))
    b2860, _, _ = combo_info(b, (0.28, 0.14, 0.60))
    chk.eq(doc, "sim +-0.28 gold leaves ext_034", g2860_fps, ["ext_034"])
    chk.eq(doc, "sim +-0.28 hosted leaves ext_025", h2860_fps, ["ext_025"])
    chk.eq(doc, "sim +-0.28 nano leaves ext_033", n2860_fps, ["ext_033"])
    chk.eq(doc, "sim +-0.25 gold leaves ext_025", g2555_fps, ["ext_025"])
    chk.eq(doc, "sim +-0.25 hosted leaves ext_025", h2555_fps, ["ext_025"])
    chk.eq(doc, "sim +-0.25 nano leaves ext_033", n2555_fps, ["ext_033"])
    chk.has(doc,
            f"`(+-0.28, bottom 0.60)` leaves {ids_list(g2860_fps)} in gold ({r3(g2860['balanced_accuracy'])}) "
            f"and {ids_list(h2860_fps)} in hosted ({r3(h2860['balanced_accuracy'])}), and on local Nano removes "
            f"`ext_034` ({ids_list(n2860_fps)} stays, {r3(n2860['balanced_accuracy'])});",
            "sim chair grid +-0.28")
    chk.has(doc,
            f"`(+-0.25, bottom 0.55)` leaves {ids_list(g2555_fps)} in gold ({r3(g2555['balanced_accuracy'])}) "
            f"and hosted ({r3(h2555['balanced_accuracy'])}), and {ids_list(n2555_fps)} in local Nano "
            f"({r3(n2555['balanced_accuracy'])});",
            "sim chair grid +-0.25 bottom 0.55")
    chk.has(doc,
            f"`(+-0.25, 0.14, 0.60)` clears both on gold ({r3(gbest['balanced_accuracy'])}, unique best) but "
            f"hosted drops to {r3(h2560['balanced_accuracy'])} and local Nano stays "
            f"{r3(n2560['balanced_accuracy'])} (`ext_033` FP, `ext_027` FN).",
            "sim chair grid +-0.25 bottom 0.60")
    chk.has(doc,
            f"Local Small's default {r3(s['cg']['default']['balanced_accuracy'])} is already the grid best "
            f"(no combo reaches 1.000 because `ext_025` stays); local Base is default "
            f"{r3(b['cg']['default']['balanced_accuracy'])}, range {r3(b['cg']['worst_balanced_accuracy'])}-"
            f"{r3(b['cg']['best_balanced_accuracy'])}, best {r3(b['cg']['best_balanced_accuracy'])} only at "
            f"corridor +-0.28, min height 0.10, bottom 0.60, which recovers `ext_032` but adds a `rule_miss` "
            f"FP (`ext_049`); bottom 0.60 alone gives {r3(b2860['balanced_accuracy'])}.",
            "sim chair grid small/base")

    chk.has(doc, f"gold ({r3(g['action'])}, CI {ci3(g['action_ci'])})", "sim action gold CI")
    chk.has(doc, f"local RF-DETR-Small ({r3(s['action'])}, CI {ci3(s['action_ci'])})", "sim action small CI")
    chk.has(doc, f"local Nano and Base ({r3(n['action'])}, CI {ci3(n['action_ci'])})", "sim action nano/base CI")
    chk.eq(doc, "base action CI equals nano", b["action_ci"], n["action_ci"])
    chk.has(doc, f"hosted is just above it ({r3(h['action'])}, CI {ci3(h['action_ci'])})", "sim action hosted CI")
    chk.has(doc,
            f"The person grid ({g['pg']['combos']} combos) gives default {r3(g['pg']['default']['action_agreement'])} "
            f"gold / {r3(h['pg']['default']['action_agreement'])} hosted / "
            f"{r3(n['pg']['default']['action_agreement'])} Nano / {r3(s['pg']['default']['action_agreement'])} "
            f"Small / {r3(b['pg']['default']['action_agreement'])} Base; best {r3(g['pg']['best_agreement'])} in "
            f"gold and hosted",
            "sim person grid defaults")
    chk.has(doc, f"{r3(n['pg']['best_agreement'])} for local Nano", "sim person grid nano best")
    chk.has(doc, f"{r3(b['pg']['best_agreement'])} for local Base", "sim person grid base best")
    chk.has(doc,
            f"gold {r3(g['target'])}, hosted {r3(h['target'])}, local RF-DETR-Nano {r3(n['target'])}, local "
            f"Small {r3(s['target'])}, local RF-DETR-Base {r3(b['target'])}.",
            "sim target scores")
    chk.has(doc, f"Gold misses {len(g['target_misses'])}:", "sim gold target miss count")
    chk.has(doc, f"Hosted misses {len(h['target_misses'])}:", "sim hosted target miss count")
    chk.has(doc, f"Local Nano and Small miss {len(n['target_misses'])}:", "sim nano/small target miss count")
    chk.eq(doc, "nano/small target misses equal", n["target_misses"], s["target_misses"])
    chk.has(doc, f"Local Base misses {len(b['target_misses'])}: those six plus `ext_010`",
            "sim base target miss count")

    t, cost = h["timing"], h["cost"]
    chk.has(doc,
            f"56/56 HTTP 200, 0 retries, {t['total_seconds']:.2f} s, median {t['median_ms']:.1f} ms/frame "
            f"(mean {t['mean_ms']:.1f} ms, p95 {t['p95_ms']:.1f} ms, max {t['max_ms']:.0f} ms), Free Tier before "
            f"and after, est. {cost['total_credits']} credits of {cost['free_tier_credits_per_month']:.0f} ($0).",
            "sim hosted timing/cost")
    chk.has(doc,
            f"Nano: {n['person_boxes']} person + {n['chair_boxes']} chair boxes ({n['total_boxes']} total); "
            f"Small: {s['person_boxes']} person + {s['chair_boxes']} chair boxes ({s['total_boxes']} total); "
            f"Base: {b['person_boxes']} person + {b['chair_boxes']} chair boxes ({b['total_boxes']} total).",
            "sim local box counts")
    chk.has(doc,
            f"Nano {n['meta']['total_ms'] / 1000:.1f} s total, median {n['meta']['median_ms']:.1f} ms/frame, max "
            f"{n['meta']['max_ms']:.1f} ms; Small {s['meta']['total_ms'] / 1000:.1f} s total, median "
            f"{s['meta']['median_ms']:.1f} ms/frame, max {s['meta']['max_ms']:.1f} ms; Base "
            f"{b['meta']['total_ms'] / 1000:.1f} s total, median {b['meta']['median_ms']:.1f} ms/frame, max "
            f"{b['meta']['max_ms']:.1f} ms.",
            "sim local timing")
    chk.has(doc,
            f"Hosted `coco/40` (RF-DETR Medium) is best on action and target ({r3(h['action'])} / "
            f"{r3(h['target'])}) and fastest here ({t['total_seconds']:.2f} s); local Small has the best chair "
            f"confusion of all five arms ({s['tp']}/{s['fp']}/{s['fn']}/{s['tn']}, balanced {r3(s['bal'])}), "
            f"followed by gold {r3(g['bal'])}, Nano {r3(n['bal'])}, hosted {r3(h['bal'])} and Base "
            f"{r3(b['bal'])}.",
            "sim arm comparison")

    # Limits section.
    chk.has(doc,
            f"gold action {r3(g['action'])} FAIL, local Small {r3(s['action'])} FAIL, local Nano and Base "
            f"{r3(n['action'])} FAIL, hosted {r3(h['action'])} marginal PASS; chair TP {g['tp']} / FP {g['fp']} "
            f"gold, TP {n['tp']} / FP {n['fp']} / FN {n['fn']} Nano, TP {s['tp']} / FP {s['fp']} / FN {s['fn']} "
            f"Small, TP {b['tp']} / FP {b['fp']} / FN {b['fn']} Base, TP {h['tp']} / FP {h['fp']} / FN "
            f"{h['fn']} hosted;",
            "sim limits headline")
    chk.has(doc,
            f"{S['chair_frames']} chair-box frames: gold flags {g['pools']['rule_hit']['flagged']}/"
            f"{g['pools']['rule_hit']['n']} rule-hit frames = {g['pools']['rule_hit']['tp']} hand-confirmed "
            f"blocking + {g['pools']['rule_hit']['fp']} false flags, and {g['pools']['rule_miss']['flagged']}/"
            f"{g['pools']['rule_miss']['n']} rule-miss frames, which hold "
            f"{g['pools']['rule_miss']['hand_chair_true']} hand-blocking chairs; hosted finds {h['tp']} TP, "
            f"{h['fp']} FP, {h['fn']} detector misses, {h['pools']['rule_miss']['flagged']}/"
            f"{h['pools']['rule_miss']['n']} rule-miss; local RF-DETR-Nano finds {n['tp']} TP, {n['fp']} FP "
            f"({ids_list(n['fps'])}), {n['fn']} miss ({ids_list(n['fns'])}); local Small finds {s['tp']} TP, "
            f"{s['fp']} FP ({ids_list(s['fps'])}), {s['fn']} misses; local Base finds {b['tp']} TP, {b['fp']} FP, "
            f"{b['fn']} misses; chair-present specificity {gk}/{neg} = {r2(g['spec_chair'])} for gold, hosted, "
            f"Nano and Base, {sk}/{neg} = {r2(s['spec_chair'])} Small).",
            "sim limits chair detail")
    chk.has(doc,
            f"Small has the best chair result ({s['tp']} TP, {s['fp']} FP, {s['fn']} FN, balanced {r3(s['bal'])}) "
            f"while its action {r3(s['action'])} still fails; Base is worst on all headline metrics there, and "
            f"its back-to-back run is slowest ({b['meta']['total_ms'] / 1000:.1f} s).",
            "sim limits local comparison")


def check_root_readme(chk, F, S):
    doc = "README.md"
    g, h, n, s, b = (F[k] for k in ("gold", "hosted", "nano", "small", "base"))

    def v(f):
        return verdict(f)

    hosted_v = "marginal PASS" if h["passed"] else "FAIL"
    addon_ids = sorted(r["id"] for r in S["rows"] if int(r["id"].split("_")[1]) > 40)
    nmeta = n["meta"]
    chk.has(doc, f"{S['n']} hand-labelled COCO val2017 frames", "README frame count")
    chk.has(doc, f"{S['main_n']} main frames + {S['addon_n']} chair-miss add-on frames "
                 f"(`{addon_ids[0]}`..`{addon_ids[-1]}`, COCO chair box does not meet the default chair rule)",
            "README frame composition")
    chk.eq(doc, "README add-on id range contiguous",
           addon_ids == [f"ext_{k:03d}" for k in range(int(addon_ids[0].split("_")[1]),
                                                         int(addon_ids[-1].split("_")[1]) + 1)], True)
    chk.has(doc, f"{S['n']} frames, floor {nmeta['score_floor']:.2f}, `--threads {nmeta['threads']}`",
            "README local frame count/floor/threads")
    chk.has(doc,
            f"rule + chair safety scores action {r3(g['action'])} (gold boxes, {v(g)}) / {r3(h['action'])} "
            f"(hosted `coco/40`, {hosted_v}) / {r3(n['action'])} (local RF-DETR-Nano, {v(n)}) / "
            f"{r3(s['action'])} (local Small, {v(s)}) / {r3(b['action'])} (local Base, {v(b)}), 0 unsafe; "
            f"chair rule TP {g['tp']} FP {g['fp']} FN {g['fn']} gold, TP {h['tp']} FP {h['fp']} FN {h['fn']} "
            f"hosted, TP {n['tp']} FP {n['fp']} FN {n['fn']} Nano, TP {s['tp']} FP {s['fp']} FN {s['fn']} Small "
            f"(balanced {r3(s['bal'])}, best), TP {b['tp']} FP {b['fp']} FN {b['fn']} Base; all "
            f"{S['label_chair']} blocking chairs sit in the rule-hit pool and {g['pools']['rule_miss']['n']} "
            f"rule-miss chair frames hold {g['pools']['rule_miss']['hand_chair_true']} (recall caveat in the "
            f"report).",
            "README external summary")
    chk.has(doc,
            f"COCO gold boxes action **{r3(g['action'])}**, target {r3(g['target'])}, chair flag "
            f"{r3(g['chair_flag'])} -> **{v(g)}** the 0.80 action bar; hosted `coco/40` action "
            f"**{r3(h['action'])}**, target {r3(h['target'])}, chair flag {r3(h['chair_flag'])} -> marginal "
            f"**{'PASS' if h['passed'] else 'FAIL'}** ({h['action_k']}/56, CI {ci3(h['action_ci'])}); local "
            f"RF-DETR-Nano action **{r3(n['action'])}** ({n['action_k']}/56, CI {ci3(n['action_ci'])}), target "
            f"{r3(n['target'])}, chair flag {r3(n['chair_flag'])} -> **{v(n)}**; local RF-DETR-Small action "
            f"**{r3(s['action'])}** ({s['action_k']}/56, CI {ci3(s['action_ci'])}), target {r3(s['target'])}, "
            f"chair flag {r3(s['chair_flag'])} -> **{v(s)}**; local RF-DETR-Base action **{r3(b['action'])}** "
            f"({b['action_k']}/56), target {r3(b['target'])}, chair flag {r3(b['chair_flag'])} -> **{v(b)}**; "
            f"unsafe 0 in all five.",
            "README external headline")
    nano_catches = sorted(set(h["fns"]) - set(n["fns"]))
    chk.has(doc,
            f"Chair rule: gold TP {g['tp']} FP {g['fp']} FN {g['fn']} TN {g['tn']}, hosted TP {h['tp']} FP "
            f"{h['fp']} FN {h['fn']} TN {h['tn']} ({len(h['fns'])} detector misses: {ids_list(h['fns'])}), local "
            f"Nano TP {n['tp']} FP {n['fp']} FN {n['fn']} TN {n['tn']} (misses {ids_list(n['fns'])}, catches "
            f"{ids_list(nano_catches)}), local Small TP {s['tp']} FP {s['fp']} FN {s['fn']} TN {s['tn']} "
            f"(sens {rate3(s['sens'])}, spec {rate3(s['spec'])}, balanced {r3(s['bal'])}; only FP "
            f"{ids_list(s['fps'])}; best chair arm), local Base TP {b['tp']} FP {b['fp']} FN {b['fn']} TN "
            f"{b['tn']} (misses {ids_list(b['fns'])})",
            "README external chair counts full")
    ext25 = S["by_id"]["ext_025"]
    gold25_bottom = max((c[3] / H) for c in ext25["chairs"])
    ext34 = S["by_id"]["ext_034"]
    meeting34 = [c for c in ext34["chairs"]
                 if ee.blocking_chair_params([{"box": c, "score": 1.0}], *ee.CHAIR_DEFAULT)]
    gold34 = max(meeting34, key=lambda c: c[3])
    gold34_cx = (gold34[0] + gold34[2]) / 2.0 / W
    chk.id_sets(doc, "README false flag ids",
                r"false flags are (.*?) for gold, hosted and Base, (.*?) for local Nano, and only (.*?) for "
                r"local Small",
                [g["fps"], n["fps"], s["fps"]])
    chk.has(doc,
            f"`ext_025` (mid-distance armchair, bottom ~{r2(gold25_bottom)}) and `ext_034` (chair arm at the "
            f"corner, cx {r2(gold34_cx)})",
            "README false flag descriptions")
    chk.eq(doc, "gold/hosted/base FPs equal",
           [g["fps"], h["fps"], b["fps"]], [g["fps"]] * 3)
    neg = g["neg_chair_box"]
    gk, sk = round(g["spec_chair"] * neg), round(s["spec_chair"] * neg)
    chk.has(doc,
            f"specificity on the {neg} frames with a chair box that are hand non-blocking is {gk}/{neg} = "
            f"{r2(g['spec_chair'])} for gold, hosted, Nano and Base, {sk}/{neg} = {r2(s['spec_chair'])} for Small.",
            "README specificity")
    chk.has(doc,
            f"all {S['label_chair']} hand-blocking chairs are in the {g['pools']['rule_hit']['n']}-frame rule-hit "
            f"pool (gold sensitivity 1.0 partly by construction); the {g['pools']['rule_miss']['n']} rule-miss "
            f"chair frames ({S['main_pool_rm']} main + {S['addon_n']} add-on) hold 0 blocking chairs "
            f"(0/{g['pools']['rule_miss']['n']}, 95% CI "
            f"{ci_plain(ee.wilson(g['pools']['rule_miss']['hand_chair_true'], g['pools']['rule_miss']['n']))});",
            "README recall caveat")
    chk.has(doc,
            f"gold and hosted flag none of them (local Nano flags one non-blocking rule-miss frame, "
            f"`ext_033`).",
            "README rule-miss flags")
    dead = deadband_ids(g)
    chk.has(doc, f"{word(len(dead)).capitalize()} action mismatches in all arms are the x deadband",
            "README deadband count")
    chk.has(doc,
            f"widening to 0.33/0.67 would give {r3(g['pg']['best_agreement'])} in gold and hosted, "
            f"{r3(n['pg']['best_agreement'])} with local Nano and Small, and {r3(b['pg']['best_agreement'])} "
            f"with local Base, but 0.38/0.62 are the guard label-builder cut points.",
            "README widening")
    g2860, g2860_fps, _ = combo_info(g, (0.28, 0.14, 0.60))
    h2860, h2860_fps, _ = combo_info(h, (0.28, 0.14, 0.60))
    n2860, n2860_fps, _ = combo_info(n, (0.28, 0.14, 0.60))
    g2555, g2555_fps, _ = combo_info(g, (0.25, 0.14, 0.55))
    h2555, h2555_fps, _ = combo_info(h, (0.25, 0.14, 0.55))
    n2555, n2555_fps, _ = combo_info(n, (0.25, 0.14, 0.55))
    gbest, _, _ = combo_info(g, (0.25, 0.14, 0.60))
    h2560, _, _ = combo_info(h, (0.25, 0.14, 0.60))
    n2560, _, _ = combo_info(n, (0.25, 0.14, 0.60))
    b2860, _, _ = combo_info(b, (0.28, 0.14, 0.60))
    chk.eq(doc, "README bottom 0.60 removals",
           [g2860_fps, h2860_fps, n2860_fps], [["ext_034"], ["ext_025"], ["ext_033"]])
    chk.eq(doc, "README corridor 0.25 removals",
           [g2555_fps, h2555_fps, n2555_fps], [["ext_025"], ["ext_025"], ["ext_033"]])
    small_bottom = sorted((c for c in F["small"]["box_doc"]["ext_025"] if c["label"] == "chair"),
                          key=lambda c: -c["score"])[0]["box"][3] / H
    chk.has(doc,
            f"Chair grid: bottom 0.60 alone removes only `ext_025` in gold "
            f"({r3(g2860['balanced_accuracy'])}) and `ext_034` in hosted "
            f"({r3(h2860['balanced_accuracy'])}) and local Nano ({r3(n2860['balanced_accuracy'])}); corridor "
            f"+-0.25 alone removes only `ext_034` (gold "
            f"{r3(g2555['balanced_accuracy'])} / hosted {r3(h2555['balanced_accuracy'])} / local Nano "
            f"{r3(n2555['balanced_accuracy'])}); both together clear all on gold "
            f"({r3(gbest['balanced_accuracy'])}, unique best) but hosted drops to "
            f"{r3(h2560['balanced_accuracy'])} and local Nano stays {r3(n2560['balanced_accuracy'])} (`ext_033` "
            f"FP, `ext_027` FN). Local Small's default {r3(s['cg']['default']['balanced_accuracy'])} is already "
            f"the grid best (no combo clears `ext_025`, its box bottom is about {r2(small_bottom)}); "
            f"local Base default {r3(b['cg']['default']['balanced_accuracy'])}, best "
            f"{r3(b['cg']['best_balanced_accuracy'])} at min height 0.10 and bottom 0.60 (recovers `ext_032` but "
            f"adds a rule-miss FP `ext_049`; bottom 0.60 alone gives {r3(b2860['balanced_accuracy'])}).",
            "README chair grid")
    t, cost = h["timing"], h["cost"]
    chk.has(doc,
            f"Hosted arm: 56/56 HTTP 200, 0 retries, {t['total_seconds']:.2f} s, median {t['median_ms']:.1f} "
            f"ms/frame (mean {t['mean_ms']:.1f} ms), Free Tier before and after, est. {cost['total_credits']} "
            f"credits ($0).",
            "README hosted timing")
    chk.has(doc,
            f"Nano: {n['person_boxes']} person + {n['chair_boxes']} chair boxes; Small: {s['person_boxes']} "
            f"person + {s['chair_boxes']} chair boxes; Base: {b['person_boxes']} person + {b['chair_boxes']} "
            f"chair boxes.",
            "README local box counts")
    chk.has(doc,
            f"Nano {n['meta']['total_ms'] / 1000:.1f} s total, median {n['meta']['median_ms']:.1f} ms/frame, max "
            f"{n['meta']['max_ms']:.1f} ms; Small {s['meta']['total_ms'] / 1000:.1f} s total, median "
            f"{s['meta']['median_ms']:.1f} ms/frame, max {s['meta']['max_ms']:.1f} ms; Base "
            f"{b['meta']['total_ms'] / 1000:.1f} s total, median {b['meta']['median_ms']:.1f} ms/frame, max "
            f"{b['meta']['max_ms']:.1f} ms.",
            "README local timing")
    chk.has(doc,
            f"Hosted is best on action and target ({r3(h['action'])} / {r3(h['target'])}); local Small has the "
            f"best chair result (balanced {r3(s['bal'])} vs gold {r3(g['bal'])}, Nano {r3(n['bal'])}, hosted "
            f"{r3(h['bal'])}, Base {r3(b['bal'])}).",
            "README arm comparison")


def check_guard_mode(chk, F, S):
    doc = "docs/GUARD_MODE.md"
    g, h, n, s, b = (F[k] for k in ("gold", "hosted", "nano", "small", "base"))
    hosted_v = "marginal PASS" if h["passed"] else "FAIL"
    chk.has(doc,
            f"gold boxes action {r3(g['action'])} / target {r3(g['target'])} (FAIL the 0.80 action bar), hosted "
            f"`coco/40` action {r3(h['action'])} / target {r3(h['target'])} ({hosted_v}), local RF-DETR-Nano "
            f"action {r3(n['action'])} / target {r3(n['target'])} (FAIL), local RF-DETR-Small action "
            f"{r3(s['action'])} / target {r3(s['target'])} (FAIL), local RF-DETR-Base action {r3(b['action'])} "
            f"/ target {r3(b['target'])} (FAIL), 0 unsafe in all five arms.",
            "GUARD_MODE headline")
    nano_catches = sorted(set(h["fns"]) - set(n["fns"]))
    chk.has(doc,
            f"Chair rule: gold TP {g['tp']} FP {g['fp']} FN {g['fn']} TN {g['tn']} (balanced {r3(g['bal'])}), "
            f"hosted TP {h['tp']} FP {h['fp']} FN {h['fn']} TN {h['tn']} ({r3(h['bal'])}), local Nano TP "
            f"{n['tp']} FP {n['fp']} FN {n['fn']} TN {n['tn']} ({r3(n['bal'])}; misses {ids_list(n['fns'])}, "
            f"catches {ids_list(nano_catches)}; FPs {ids_list(n['fps'])}), local Small TP {s['tp']} FP {s['fp']} "
            f"FN {s['fn']} TN {s['tn']} (sens {rate3(s['sens'])}, spec {rate3(s['spec'])}, balanced "
            f"{r3(s['bal'])}; only FP {ids_list(s['fps'])}; best chair arm), local Base TP {b['tp']} FP "
            f"{b['fp']} FN {b['fn']} TN {b['tn']} ({r3(b['bal'])}; misses {ids_list(b['fns'])}; FPs "
            f"{ids_list(b['fps'])}).",
            "GUARD_MODE chair counts")
    neg = g["neg_chair_box"]
    gk, sk = round(g["spec_chair"] * neg), round(s["spec_chair"] * neg)
    chk.has(doc,
            f"Chair-present specificity {gk}/{neg} = {r2(g['spec_chair'])} for gold, hosted, Nano and Base, "
            f"{sk}/{neg} = {r2(s['spec_chair'])} for Small.",
            "GUARD_MODE specificity")
    chk.has(doc,
            f"All {S['label_chair']} hand-blocking chairs sit in the {g['pools']['rule_hit']['n']}-frame rule-hit "
            f"pool, so gold recall 1.0 is partly by construction; the {g['pools']['rule_miss']['n']} rule-miss "
            f"chair frames hold 0 blocking chairs (0/{g['pools']['rule_miss']['n']}, 95% CI "
            f"{ci_plain(ee.wilson(g['pools']['rule_miss']['hand_chair_true'], g['pools']['rule_miss']['n']))}).",
            "GUARD_MODE recall caveat")
    chk.has(doc, f"{S['main_n']} main + {S['addon_n']} chair-miss add-on", "GUARD_MODE composition")
    gold_by_id = {it["id"]: it for it in g["items"]}
    dead = deadband_ids(g)

    def dcx(frame_id):
        pb = gold_by_id[frame_id]["person_box"]
        return (pb[0] + pb[2]) / 2.0 / W

    left = [dcx(i) for i in dead if dcx(i) < 0.5]
    right = [dcx(i) for i in dead if dcx(i) > 0.5]
    chk.has(doc,
            f"Most action misses are the {ee.PERSON_DEFAULT[0]:.2f}/{ee.PERSON_DEFAULT[1]:.2f} centre band: "
            f"people at cx {min(left):.2f}-{ee.PERSON_DEFAULT[0]:.2f} or {min(right):.2f}-"
            f"{CENTRE_THIRD[1]:.2f} get LEFT/RIGHT where the hand rubric (thirds) says centred.",
            "GUARD_MODE cx deadband band")


def check_deploy_readme(chk, F, S):
    doc = "deploy/README.md"
    g, h, n, s, b = (F[k] for k in ("gold", "hosted", "nano", "small", "base"))
    chk.has(doc,
            f"local RF-DETR-Small gives the best chair result of the local arms ({s['tp']} TP, {s['fp']} FP, "
            f"{s['fn']} FN, balanced {r3(s['bal'])}) but action {r3(s['action'])} fails the 0.80 bar; Nano action "
            f"{r3(n['action'])}; Base is worse (action {r3(b['action'])}, target {r3(b['target'])}, chair "
            f"balanced {r3(b['bal'])}, slowest back-to-back run at {b['meta']['total_ms'] / 1000:.1f} s).",
            "deploy external summary")
    chk.eq(doc, "small best local chair balanced",
           s["bal"] == max(F[a]["bal"] for a in ("nano", "small", "base")), True)
    chk.eq(doc, "base worse than nano/small on target/chair",
           b["target"] < min(n["target"], s["target"]) and b["bal"] < min(n["bal"], s["bal"]), True)
    chk.eq(doc, "base slowest local", b["meta"]["total_ms"] == max(F[a]["meta"]["total_ms"]
                                                                   for a in ("nano", "small", "base")), True)


def check_real_clips(chk):
    """Real handheld CC clip set: labels, sources and real-clip result vs the docs."""
    ds, ex, sim, root = ("dataset_real_clips/README.md", "docs/EXTERNAL_TEST.md",
                         "sim/README.md", "README.md")
    R = json.loads(REAL_RESULT.read_text(encoding="utf-8"))
    s, items = R["summary"], R["items"]
    rows = [json.loads(l) for l in REAL_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    lab_obj = json.loads(REAL_LABELS.read_text(encoding="utf-8"))
    labels = lab_obj["labels"]
    S = json.loads(REAL_SOURCES.read_text(encoding="utf-8"))
    n = s["n"]

    def code_list(ids):
        return ", ".join(f"`{i}`" for i in ids)

    def ci4(ci):
        return f"{ci[0]:.4f}-" + ("1.0" if ci[1] == 1.0 else f"{ci[1]:.4f}")

    chk.eq(ds, "real frame count", (len(rows), len(labels), len({r["id"] for r in rows})), (n, n, n))
    chk.eq(ds, "real labels filled", all(
        isinstance(v.get("target"), bool) and isinstance(v.get("chair"), bool)
        and v.get("action") in ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER") and v.get("note")
        for v in labels.values()), True)
    chk.eq(ds, "real label provenance set", bool(lab_obj.get("labeller")) and bool(lab_obj.get("date"))
           and "Fill target" not in lab_obj.get("how", "")
           and lab_obj.get("rubric") == json.loads(LABELS_PATH.read_text(encoding="utf-8")).get("rubric"), True)
    segs = S["segments"]
    walk, contiguous = 1, True
    for seg in segs:
        a, b = int(seg["frames"][0].split("_")[1]), int(seg["frames"][1].split("_")[1])
        contiguous = contiguous and a == walk and b - a + 1 == seg["n_frames"]
        walk = b + 1
    lic = Counter(x["license"] for x in segs)
    chk.eq(ds, "real sources cover frames", (contiguous, walk - 1, len(segs), len({x["source_title"] for x in segs})),
           (True, n, S["segment_count"], S["source_count"]))
    chk.eq(ds, "real sources frame count", (S["frame_count"], sum(x["n_frames"] for x in segs)), (n, n))
    chk.eq(ds, "real source fields", all(all(x.get(k) for k in ("source_title", "source_page", "original_url",
           "author", "license", "license_url")) for x in segs), True)
    chk.eq(ds, "real source licences", (lic["CC BY-SA 4.0"], lic["CC BY 4.0"], lic["CC BY 3.0"]), (6, 1, 3))
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(r)
    chk.eq(ds, "real source times match rows", all(
        x["sample_times_s"] == [r["time_s"] for r in by_clip[x["clip"]]]
        and x["original_time_of_frame"] == [round(x["cut_start_s"] + r["time_s"], 2) for r in by_clip[x["clip"]]]
        for x in segs), True)
    chk.eq(ds, "real source urls and hashes complete", all(
        "utm" not in x["original_url"] and len(x.get("original_sha256", "")) == 64
        and x.get("original_bytes", 0) > 0 for x in segs), True)
    lens = [x["cut_end_s"] - x["cut_start_s"] for x in segs]

    hc = s["hand_composition"]
    act = Counter(v["action"] for v in labels.values())
    act_r = act.get("RIGHT", 0)
    target_l = sum(1 for v in labels.values() if v["target"])
    chair_l = sum(1 for v in labels.values() if v["chair"])
    chk.eq(ds, "real hand counts vs result",
           (target_l, chair_l, act["BACKWARD"], act["FORWARD"], act["HOVER"], act["LEFT"]),
           (hc["target_true"], hc["chair_true"], hc["actions"]["BACKWARD"], hc["actions"]["FORWARD"],
            hc["actions"]["HOVER"], hc["actions"]["LEFT"]))
    chk.eq(ds, "real labels match result hand", all(
        labels[it["id"]]["action"] == it["hand"]["action"] and labels[it["id"]]["target"] == it["hand"]["target"]
        and labels[it["id"]]["chair"] == it["hand"]["chair"] for it in items), True)

    action_k = sum(1 for it in items if it["action_ok"])
    target_k = sum(1 for it in items if it["target_ok"])
    chair_flag_k = sum(1 for it in items if it["obstacle_ok"])
    unsafe = sum(1 for it in items if it["unsafe"])
    chk.eq(ds, "real summary matches items",
           (n, round(s["action_accuracy"] * n), round(s["target_accuracy"] * n),
            round(s["obstacle_accuracy"] * n), s["unsafe_actions"]),
           (len(items), action_k, target_k, chair_flag_k, unsafe))
    cc = s["chair_confusion"]
    calc = (sum(1 for it in items if it["hand"]["chair"] and it["pred"]["obstacle_ahead"]),
            sum(1 for it in items if not it["hand"]["chair"] and it["pred"]["obstacle_ahead"]),
            sum(1 for it in items if it["hand"]["chair"] and not it["pred"]["obstacle_ahead"]),
            sum(1 for it in items if not it["hand"]["chair"] and not it["pred"]["obstacle_ahead"]))
    chk.eq(ds, "real chair confusion vs items", calc, (cc["tp"], cc["fp"], cc["fn"], cc["tn"]))
    fps = sorted(it["id"] for it in items if it["pred"]["obstacle_ahead"] and not it["hand"]["chair"])
    fns = sorted(it["id"] for it in items if not it["pred"]["obstacle_ahead"] and it["hand"]["chair"])
    unsafe_ids = sorted(it["id"] for it in items if it["unsafe"])
    mism = sorted(it["id"] for it in items if not it["action_ok"])
    chk.eq(ds, "real chair FN and unsafe ids", (fns, unsafe_ids), (["clip_004"], ["clip_004"]))
    chk.eq(ds, "real chair FP count", len(fps), 8)
    chk.eq(ds, "real action mismatch count", (len(mism), 60 - action_k), (16, 16))
    safe_k = sum(1 for it in items
                 if it["pred"]["action"] == ("HOVER" if it["hand"]["action"] == "FORWARD" and it["hand"]["chair"]
                                               else it["hand"]["action"]))
    chk.eq(ds, "real safe-action diagnostic", (safe_k, round(safe_k / n, 4)), (49, 0.8167))
    blocked_safe = sorted(it["id"] for it in items
                          if it["hand"]["action"] == "FORWARD" and it["hand"]["chair"]
                          and it["raw_action"] == "FORWARD" and it["pred"]["obstacle_ahead"]
                          and it["pred"]["action"] == "HOVER")
    pick_ids = ["clip_001", "clip_008", "clip_022", "clip_023"]
    cut_ids = sorted(set(mism) - set(blocked_safe) - set(pick_ids))
    chk.eq(ds, "real mismatch breakdown ids", (blocked_safe, pick_ids, cut_ids),
           (["clip_010", "clip_053", "clip_054", "clip_055"], pick_ids,
            ["clip_006", "clip_007", "clip_013", "clip_014", "clip_021", "clip_056", "clip_059", "clip_060"]))
    c4 = next(it for it in items if it["id"] == "clip_004")
    c4_chairs = [c for c in c4["detections"]["chair"] if c["score"] >= s["threshold"]]
    chk.eq(ds, "real clip_004 chair boxes miss default",
           (len(c4_chairs), bool(ee.blocking_chair_params(c4_chairs, 0.28, 0.14, 0.55))), (4, False))

    a_cell = f"{s['action_accuracy']:.4f} ({action_k}/{n})"
    t_cell = f"{s['target_accuracy']:.4f} ({target_k}/{n})"
    c_cell = f"{s['obstacle_accuracy']:.4f} ({chair_flag_k}/{n})"
    a_ci = f"{a_cell}, 95% CI {ci4(s['action_accuracy_wilson95'])}"
    t_ci = f"{t_cell}, 95% CI {ci4(s['target_accuracy_wilson95'])}"
    raw_phrase = (f"Raw person geometry before chair block: action {s['raw_action_accuracy']:.4f}; "
                  f"no-chair-rule person action {s['raw_person_action_accuracy']:.4f} "
                  f"({s['raw_person_action_accuracy_hand_target']:.4f} on the {s['hand_target_n']} hand-target "
                  f"frames). Chair rule flagged {s['chair_flagged']} frames and changed FORWARD->HOVER on "
                  f"{s['chair_override_hover']}; unsafe FORWARD-with-chair: {s['unsafe_without_chair_rule']} "
                  f"without the chair rule -> {unsafe} with it.")
    chair_stats = (f"TP {cc['tp']}, FP {cc['fp']}, FN {cc['fn']}, TN {cc['tn']}; sensitivity "
                   f"{cc['sensitivity']:.4f} (95% CI {ci4(cc['sensitivity_ci95'])}), specificity "
                   f"{cc['specificity']:.4f} (95% CI {ci4(cc['specificity_ci95'])}), precision "
                   f"{cc['precision']:.4f}, balanced accuracy {cc['balanced_accuracy']:.4f}")
    t = s["timing"]
    h = t["hosted"]
    cost = h["cost"]
    plan = h["plan_after"]
    chk.eq(ds, "real hosted plan", (h["http_200"], h["frames_ok"], h["retries"], plan["free_tier"], plan["over_quota"]),
           (n, n, 0, True, False))
    host_base = (f"{h['http_200']}/{t['frames']} HTTP 200, {h['retries']} retries, {t['total_seconds']:.1f} s total, "
                 f"median {t['median_ms']:.1f} ms/frame (mean {t['mean_ms']:.1f}, p95 {t['p95_ms']:.1f}, "
                 f"max {t['max_ms']:.1f} ms)")
    host_frames = (f"{h['http_200']}/{t['frames']} frames HTTP 200, {h['retries']} retries, "
                   f"{t['total_seconds']:.1f} s total, median {t['median_ms']:.1f} ms/frame (mean {t['mean_ms']:.1f}, "
                   f"p95 {t['p95_ms']:.1f}, max {t['max_ms']:.1f} ms; network included)")
    cost_txt = f"{cost['total_credits']:.5f} credits (worst case {cost['max_credits_with_retries']:.5f}"
    pg = s["person_grid"]
    bc = pg["best_combos"][0]
    chk.eq(ds, "real person grid unique best", (pg["combos"], pg["n_best_combos"], bc["n_agree"], bc["action_agreement"]),
           (81, 1, 53, 0.8833))
    pg_phrase = (f"default {pg['default']['action_agreement']:.4f}; range {pg['worst_agreement']:.4f}-"
                 f"{pg['best_agreement']:.4f}; best {bc['action_agreement']:.4f} ({bc['n_agree']}/{n}) at x "
                 f"{bc['x_left']:.2f}/{bc['x_right']:.2f}, far height {bc['far_h']:.2f}, close height {bc['close_h']:.2f}")
    cg = s["chair_grid"]
    worst_cg = min(g["balanced_accuracy"] for g in cg["grid"])
    best_cg = max(g["balanced_accuracy"] for g in cg["grid"])
    bcs = [g for g in cg["grid"] if g["balanced_accuracy"] == best_cg]
    cxs = sorted({g["cx_half"] for g in bcs})
    chk.eq(ds, "real chair grid best combos",
           (len(cxs), [round(x, 2) for x in cxs], {round(g["min_h_frac"], 2) for g in bcs},
            {round(g["min_bottom_frac"], 2) for g in bcs}, {(g["tp"], g["fp"], g["fn"], g["tn"]) for g in bcs}),
           (2, [0.2, 0.22], {0.1}, {0.6}, {(15, 5, 0, 40)}))
    cg_phrase = (f"default balanced {cg['default']['balanced_accuracy']:.4f}, range {worst_cg:.3f}-{best_cg:.3f}; "
                 f"best {best_cg:.3f} in-sample at corridor +-{cxs[0]:.2f} or +-{cxs[1]:.2f}, min height "
                 f"{bcs[0]['min_h_frac']:.2f}, min bottom {bcs[0]['min_bottom_frac']:.2f} "
                 f"({bcs[0]['tp']} TP, {bcs[0]['fp']} FP, {bcs[0]['fn']} FN, {bcs[0]['tn']} TN)")

    # dataset_real_clips/README.md
    chk.has(ds, "# dataset_real_clips - 60 hand-labelled frames from CC handheld clips", "real dataset title")
    chk.has(ds, "Ten segments from eight Commons files (`sources.json` has full URLs)", "real source sentence")
    chk.has(ds, f"Ten segments ({min(lens):g}-{max(lens):g} s)", "real segment duration range")
    chk.has(ds, "downloaded WebM SHA-256 and byte size", "real source hash mention")
    chk.has(ds, "Sarah Stierch (User:Missvain)", "real loveski author")
    chk.has(ds, f"That accounts for {len(blocked_safe)} of the {len(mism)} action mismatches", "real mismatch cause count")
    chk.has(ds, f"Coverage: hand actions include only {act['LEFT']} LEFT and {act_r} RIGHT frames, so the "
                 f"left/right steering rule is practically untested on this set.", "real steering coverage")
    chk.has(ds, f"`target_visible=true` {target_l}/{n}, `chair_ahead=true` {chair_l}/{n}; actions BACKWARD "
                 f"{act['BACKWARD']}, FORWARD {act['FORWARD']}, HOVER {act['HOVER']}, LEFT {act['LEFT']}", "real label counts")
    chk.has(ds, f"| Hosted `coco/40` + rule + chair safety | {a_cell} | {t_cell} | {c_cell} | {unsafe} | FAIL |",
            "real headline row")
    chk.has(ds, f"Action 95% Wilson CI {ci4(s['action_accuracy_wilson95'])}; target 95% Wilson CI "
                f"{ci4(s['target_accuracy_wilson95'])}.", "real Wilson CIs")
    chk.has(ds, raw_phrase, "real raw/chair-rule counts")
    chk.has(ds, f"Chair rule: {chair_stats}.", "real chair stats")
    chk.has(ds, f"FP ids: {code_list(fps)}; FN: `clip_004`.", "real chair FP/FN ids")
    chk.has(ds, f"{host_base}; Free Tier before and after; estimated {cost_txt} with 1 retry/frame) of 10 free "
                f"monthly credits, $0; usage was not read back.", "real hosted timing/cost")
    chk.has(ds, f"Action mismatches ({len(mism)}): {code_list(mism)}.", "real mismatch id list")
    chk.has(ds, f"agreement is {safe_k}/{n} = {safe_k / n:.4f}", "real safe-action diagnostic")
    chk.has(ds, f"Person grid (81 combos): {pg_phrase}.", "real person grid")
    chk.has(ds, f"Chair grid (64 combos): default {cg['default']['balanced_accuracy']:.4f}; range {worst_cg:.3f}-"
                f"{best_cg:.3f}; best {best_cg:.3f} ({bcs[0]['tp']} TP, {bcs[0]['fp']} FP, {bcs[0]['fn']} FN, "
                f"{bcs[0]['tn']} TN) at corridor +-{cxs[0]:.2f} or +-{cxs[1]:.2f}, min height "
                f"{bcs[0]['min_h_frac']:.2f}, min bottom {bcs[0]['min_bottom_frac']:.2f}.", "real chair grid")

    # docs/EXTERNAL_TEST.md section 8
    chk.has(ex, f"| Hosted `coco/40` + rule + chair safety | {a_ci} | {t_ci} | {c_cell} | {unsafe} | **FAIL** |",
            "real headline row")
    chk.has(ex, f"**Chair rule: TP {cc['tp']}, FP {cc['fp']}, FN {cc['fn']}, TN {cc['tn']};** sensitivity "
                f"{cc['sensitivity']:.4f} (95% CI {ci4(cc['sensitivity_ci95'])}), specificity "
                f"{cc['specificity']:.4f} (95% CI {ci4(cc['specificity_ci95'])}), precision "
                f"{cc['precision']:.4f}, balanced accuracy {cc['balanced_accuracy']:.4f}.", "real chair stats")
    chk.has(ex, raw_phrase, "real raw/chair-rule counts")
    chk.has(ex, "**Unsafe `clip_004` (FN):**", "real unsafe frame")
    arm_actions = [json.loads(p.read_text(encoding="utf-8"))["summary"]["action_accuracy"] for p in ARM_RESULTS.values()]
    arm_targets = [json.loads(p.read_text(encoding="utf-8"))["summary"]["target_accuracy"] for p in ARM_RESULTS.values()]
    chk.has(ex, f"0.733 vs {min(arm_actions):.3f}-{max(arm_actions):.3f} action; 1.000 vs "
                f"{min(arm_targets):.3f}-{max(arm_targets):.3f} target", "real vs COCO ranges")
    chk.has(ex, "`clip_001` (corridor includes a chair at `cx` 0.76 on the right behind the seated man; "
                "the hand note is about the close person filling the centre, not a chair)", "real clip_001 FP reason")
    chk.has(ex, f"{act['LEFT']} LEFT and {act_r} RIGHT hand labels, so left/right turning is practically "
                f"untested", "real steering coverage")
    fp_bullet = chk.bullet(ex, "- **False flags (8):**")
    for fid in fps:
        chk.has_in(ex, fp_bullet, f"`{fid}`", f"real FP {fid}")
    chk.has(ex, f"**Person action ({len(mism)} mismatches; {action_k}/{n} = {s['action_accuracy']:.4f}):**",
            "real mismatch heading")
    chk.has(ex, f"agreement is {safe_k}/{n} = {safe_k / n:.4f}", "real safe-action diagnostic")
    chk.has(ex, f"chair grid (64 combos) gives default balanced {cg['default']['balanced_accuracy']:.4f}, range "
                f"{worst_cg:.3f}-{best_cg:.3f}; {cg_phrase.split('; ', 1)[1]}.", "real chair grid")
    chk.has(ex, f"**Person-threshold grid** (81 combos, geometry only, chair block not applied): default "
                f"{pg['default']['action_agreement']:.4f}; range {pg['worst_agreement']:.4f}-{pg['best_agreement']:.4f}; "
                f"best {bc['action_agreement']:.4f} ({bc['n_agree']}/{n}) at x {bc['x_left']:.2f}/{bc['x_right']:.2f}, "
                f"far height {bc['far_h']:.2f}, close height {bc['close_h']:.2f} (unique).", "real person grid")
    chk.has(ex, f"{host_frames}. Estimated {cost_txt} with 1 retry/frame) of the 10 free monthly credits; "
                f"usage was not read back.", "real hosted timing/cost")

    # sim/README.md section 5
    chk.has(sim, f"| Hosted `coco/40` + rule + chair safety | {a_cell}, CI {ci4(s['action_accuracy_wilson95'])} | "
                 f"{t_cell}, CI {ci4(s['target_accuracy_wilson95'])} | {c_cell} | {unsafe} | FAIL |", "real headline row")
    chk.has(sim, f"**Chair rule:** {chair_stats}.", "real chair stats")
    chk.has(sim, f"FP ids: {code_list(fps)}; FN/unsafe: `clip_004`", "real chair FP/FN ids")
    chk.has(sim, f"The rule flagged {s['chair_flagged']} frames, changed FORWARD->HOVER on {s['chair_override_hover']}, "
                 f"and reduced unsafe FORWARD-with-chair from {s['unsafe_without_chair_rule']} (no chair rule) to {unsafe}.",
            "real chair-rule effect")
    chk.has(sim, f"Safe-action diagnostic (hand action, FORWARD->HOVER when hand chair true): {safe_k}/{n} = "
                 f"{safe_k / n:.4f}, still {unsafe} unsafe (`clip_004`).", "real safe-action diagnostic")
    chk.has(sim, f"{host_base}; Free Tier before and after; estimated {cost_txt}), $0; usage was not read back.",
            "real hosted timing/cost")
    chk.has(sim, cg_phrase.replace("min height ", "height >= ").replace("min bottom ", "bottom >= ").replace(", range", ", range") + ".",
            "real chair grid")
    chk.has(sim, f"best {bc['action_agreement']:.4f} in-sample at x {bc['x_left']:.2f}/{bc['x_right']:.2f}, "
                 f"far {bc['far_h']:.2f}, close {bc['close_h']:.2f}.", "real person grid")
    chk.has(sim, f"Hand labels include only {act['LEFT']} LEFT and {act_r} RIGHT frames, so left/right turning "
                 f"is practically untested.", "real steering coverage")

    # README.md
    chk.has(root, f"Hosted `coco/40` + rule + chair safety: action **{s['action_accuracy']:.4f}** ({action_k}/{n}, "
                  f"CI {ci4(s['action_accuracy_wilson95'])}), target **{s['target_accuracy']:.4f}** ({target_k}/{n}, "
                  f"CI {ci4(s['target_accuracy_wilson95'])}), chair flag {c_cell}, unsafe **{unsafe}** -> **FAIL**; "
                  f"chair TP {cc['tp']} FP {cc['fp']} FN {cc['fn']} TN {cc['tn']} (sens "
                  f"{cc['sensitivity']:.4f}, spec {cc['specificity']:.4f}).", "real headline")
    chk.has(root, f"Safe-action diagnostic {safe_k}/{n} = {safe_k / n:.4f}, still unsafe {unsafe}.",
            "real safe-action diagnostic")
    chk.has(root, f"{len(blocked_safe)} action misses are the chair block vs person-only hand action, "
                  f"{len(pick_ids)} person pick/zone misses, {len(cut_ids)} cut-point differences",
            "real mismatch breakdown")
    chk.has(root, "10 segments from 8 CC Wikimedia Commons handheld clips, 60 hand-labelled frames",
            "real dataset sentence")
    chk.has(root, f"Hand labels include {act['LEFT']} LEFT and {act_r} RIGHT frame, so left/right steering is "
                  f"practically untested.", "real steering coverage")
    chk.has(root, "`rule_external_real_clips.json`", "real result file in layout")
    chk.has(root, "`rule_external_real_clips.txt`", "real log file in layout")


def check(docs_override=None):
    """Run all doc-vs-JSON checks; return (number_of_checks, list_of_failure_strings)."""
    F, S = load_facts()
    chk = DocChecker(docs_override=docs_override)
    check_external_test(chk, F, S)
    check_dataset_readme(chk, F, S)
    check_sim_readme(chk, F, S)
    check_root_readme(chk, F, S)
    check_guard_mode(chk, F, S)
    check_deploy_readme(chk, F, S)
    check_real_clips(chk)
    return chk.finish()


def tamper_selftest():
    """Mutate doc text in memory and confirm the checker reports each drift."""
    cases = (
        ("docs/EXTERNAL_TEST.md", "0.7679", "0.7680", "headline action gold"),
        ("dataset_external_eval/README.md", "43,775 bytes", "43,776 bytes", "nano file size"),
        ("sim/README.md", "Nano 14.6 s total", "Nano 14.7 s total", "sim local timing"),
        ("docs/EXTERNAL_TEST.md", "0.7333 (44/60)", "0.7334 (44/60)", "real headline row"),
    )
    problems = []
    for doc, old, new, tag in cases:
        text = DOC_PATHS[doc].read_text(encoding="utf-8")
        if old not in text:
            problems.append(f"tamper case {doc}: base text {old!r} not found")
            continue
        _, failures = check(docs_override={doc: text.replace(old, new, 1)})
        if not any(f" [{tag}]" in f for f in failures):
            problems.append(f"tamper case {doc}: {old!r} -> {new!r} not caught with [{tag}]")
    return problems


def main() -> int:
    missing = missing_inputs()
    if missing:
        print(f"DOC NUMBER CHECK: {len(missing)} input file(s) missing: {', '.join(missing[:5])}")
        return 1
    checks, failures = check()
    if failures:
        print(f"DOC NUMBER CHECK: {len(failures)} of {checks} checks FAILED")
        for failure in failures:
            print("  FAIL:", failure)
        return 1
    print(f"DOC NUMBER CHECK: {checks} checks PASSED (7 docs vs 6 result JSONs + 3 boxes JSONs + real-clip rows/labels/sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
