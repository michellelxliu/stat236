"""E4 coarse next-token categories (rule fixed in out/bridge_robust_prereg.json)."""
from __future__ import annotations

import re

NUMW = set(("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
            "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
            "million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth").split())
CAL = set(("january february march april may june july august september october november december jan feb mar apr "
           "jun jul aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday").split())
LATEX = set(("frac mathbb mathrm mathcal mathbf sqrt cdot cdots ldots times infty partial alpha beta gamma delta "
             "epsilon theta lambda sigma omega mu pi sum prod int lim leq geq neq approx").split())
PRON = set(("i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its "
            "itself we us our ours ourselves they them their theirs themselves 's").split())
SUF = set("ing ed s es er ers est ly tion tions ment ments ness able ible al ally ive ous ful less ity ize ise ized ised".split())
FW = set(("the a an of in on at to for with by from into about and or but nor as that which who whom whose this these "
          "those is are was were be been being am has have had do does did not no if then than so there here will "
          "would can could should may might must").split())


def category(s: str) -> str:
    if s == "<sp>" or (s and re.fullmatch(r"(\\[ntr])+", s)):
        return "whitespace"
    if re.fullmatch(r"[0-9]+([.,][0-9]+)?", s):
        return "digits"
    if s in NUMW:
        return "number words"
    if s in CAL:
        return "calendar"
    if s == "\\" or re.fullmatch(r"\\[a-z]+", s) or s in LATEX:
        return "latex"
    if s and re.fullmatch(r"[$^_{}=+*/<>|&~\\]+", s) and re.search(r"[$^_{}=+*/<>|~]", s):
        return "math symbols"
    if not any(ch.isalnum() for ch in s):
        return "punctuation"
    if s in PRON:
        return "pronouns"
    if s in SUF:
        return "suffix pieces"
    if s in FW:
        return "function words"
    return "other"
