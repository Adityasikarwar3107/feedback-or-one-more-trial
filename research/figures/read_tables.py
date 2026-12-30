"""Reads the numbers of Fig. 4 of the Article from the tables of the Supplement (Note 24 of the technical report), so that figure and tables cannot differ.
sources() returns the two files with these tables: the sources of the Supplement, or, in the public archive, the extracts tables_first_studies.tex and tables_later_studies.tex."""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__)); M, SLOTS = [1, 3, 5, 9, 15, 25], [4, 8, 16]
LEARNED = ["3", "4", "6", "12", "all", "known"]                                      # systems in the pilot, all learning pairs, laws of the test pairs themselves
SENTENCES = {"real_note.tex": ("At eight slots two more were needed in two cases", "did at least as well in all 142"), "new_studies_note.tex": ("one more slot was enough in 666 of the 667 cases", "one more slot was enough in 372 of them", "One instrument dominated in 927 of these, or 93\\%, and feedback helped in the other 69", "One more slot was enough in all 69, at four, eight and 16 slots", "a learned fixed order that may stop saved 51.2\\% of them (39.3 to 67.6)")}      # the exceptions among the cases with a gain, and three results on the chat models that stand in no table
EXTRACTS = {"real_note.tex": "tables_first_studies.tex", "new_studies_note.tex": "tables_later_studies.tex"}

def sources():
    out = []
    for f, said in SENTENCES.items():
        p = os.path.join(HERE, "..", "..", "paper", "build", f); s = open(p if os.path.exists(p) else os.path.join(HERE, EXTRACTS[f]), encoding="utf-8").read(); out.append(s)
        for t in said: assert s.count(t) == 1, t
    return out

first = lambda s: float(s.split()[0].replace(",", ""))
triple = lambda cell: [float(x) for x in re.findall(r"-?\d+\.\d+", cell)]
largest = lambda cell: 0. if cell == "--" else float(re.search(r"\(([\d.]+)\)", cell).group(1))


def table(tex, *words, tables=1):
    """rows of the tables whose header contains all words, with the group headings"""
    T = [t for t in re.findall(r"\\toprule(.*?)\\bottomrule", tex, re.S) if all(w in t.split(r"\midrule")[0] for w in words)]; assert len(T) == tables, (words, len(T)); out = []
    for t in T:
        group = ""
        for line in t.split(r"\midrule", 1)[1].splitlines():
            line = line.strip().removesuffix(r"\\"); g = re.match(r"\\multicolumn\{\d+\}\{@\{\}l\}\{(.*)\}$", line)
            if g: group = g.group(1)
            elif "&" in line: out.append([group] + [c.strip() for c in line.split("&")])
    return out


def read(tex, new):
    own = table(tex, "Votes", "One in-", "Forced", tables=2) + table(new, "Votes", "One in-", "waiting", tables=2); lm = table(tex, "One instrument", "never helps", "16 slots"); out = {}
    for name, keys in (("Translations", ["Translations"]), ("Later translations", ["Later translations"]), ("Summaries", ["Summaries"]), ("Judges, asked twice", ["Phi-4-mini-instruct, both orders", "Qwen3-4B, both orders"]), ("New models", ["Phi-4-mini-instruct, new models", "Qwen3-4B, new models"])):
        R = [r for r in own if r[0] in keys]; assert [int(r[1]) for r in R] == M * len(keys), name; out[name] = dict(shares=[sum(int(r[3].replace(",", "")) for r in R), 0, sum(first(r[4]) for r in R)], largest=[max(largest(r[6]) for r in R if int(r[1]) == m) for m in M])
    R = [[r for r in lm if int(r[1]) == m] for m in M]; assert all(len(r) == 2 for r in R)
    out["Judges, asked once"] = dict(shares=[sum(int(x[c]) for r in R for x in r) for c in (2, 3, 4)], largest=[max(largest(x[6]) for x in r) for r in R])
    dominated, helped = map(int, re.search(r"One instrument dominated in (\d+) of these, or [\d.]+\\%, and feedback helped in the other (\d+)", new).groups()); out["Chat models"] = dict(shares=[dominated, 0, helped])
    A = table(tex, "Slots", "One more slot", "minus adaptive") + table(new, "Slots", "One more slot", "minus adaptive", tables=3); names = {"Chat models, judges asked in both orders": "Chat models", "Translations, human raters": "Translations", "Later translations, learned from the campaign of 2020": "Later translations", "Summaries, human raters": "Summaries", "Language-model judges asked once": "Judges, asked once", "Language-model judges asked in both orders": "Judges, asked twice", "New models, judges asked in both orders": "New models"}
    for title, name in names.items(): R = [r for r in A if r[0] == title]; assert [int(r[1]) for r in R] == SLOTS, title; out[name].update(equal=[triple(r[5]) for r in R], more={"all": triple(R[SLOTS.index(8)][6])})
    for title, k in (("Later translations, laws of these pairs known (limit for every way of learning)", "known"), ("Later translations, pilots of three systems from the same evaluation", "3"), ("Later translations, pilots of four systems from the same evaluation", "4")): R = [r for r in A if r[0] == title and r[1] in ("8", "8, learned decisions")]; assert len(R) == 1, title; out["Later translations"]["more"][k] = triple(R[0][6])
    names = {"Translations, human raters": "Translations", "Summaries, human raters": "Summaries", "Judges asked in both orders, pilots from the same benchmark": "Judges, asked twice", "New models, pilots from the same benchmark": "New models"}
    for r in table(new, "Every report counts once", "Learned decisions"):
        if r[0] in names: x, lo, hi = triple(r[7]); assert lo <= x <= hi; out[names[r[0]]]["more"][r[1]] = [-x, -hi, -lo]                 # learned decisions; the table has fixed minus adaptive
    names = {"Translations": "Translations", "Summaries": "Summaries", "Judges asked once": "Judges, asked once", "Judges asked in both orders": "Judges, asked twice", "New models": "New models"}; L = table(new, "Test pairs", "One more slot"); assert [r[1] for r in L] == list(names)
    for r in L: out[names[r[1]]]["more"]["known"] = triple(r[6])
    assert all({"3", "4"} | ({"6"} if n != "Later translations" else set()) <= set(out[n]["more"]) for n in out if n not in ("Judges, asked once", "Chat models")) and all(set(LEARNED) >= set(v["more"]) and len(v["equal"]) == 3 and all(len(x) == 3 for x in v["equal"] + list(v["more"].values())) for v in out.values())
    out["live"] = [(r[1], triple(r[2]), float(r[3])) for r in table(new, "Observed", "Calculated")]; assert len(out["live"]) == 3 and all(len(x[1]) == 3 for x in out["live"]); return out
