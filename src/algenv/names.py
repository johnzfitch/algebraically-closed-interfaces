"""Invented names: candidate generation and the lexical filters that do not need a tokenizer.

Tokenizer constraints (same token count per tokenizer, context-invariant tokenization, distinct first
sub-tokens) are applied by scripts/build_name_pool.py, which writes the frozen pool data/name_pool.json.
"""
from __future__ import annotations

import itertools
import keyword

CONSONANTS = 'bdfgjklmnprstvwz'   # no c, h, q, x, y: x is the input variable; the others form digraphs/vowels
VOWELS = 'aeiou'

# Fixed syntax and words that must never be a name.
RESERVED = {'x', 'return', 'task', 'program'}

# Short strings that are common identifiers, units, commands, tags or abbreviations in code and markup.
CODE_BLOCKLIST = set('''
abs add all and any arg asm bin bit bom bus def del dev dir div doc dom dup end env err eval exe exp fib fix
fmt fun gen get git gob god gun hex img inc int jar jit jmp job jog jvm key kit lab len let lib lin lit log lua
man map mat max mem mid min mix mod mov mul nan nav neg net new nil nop nor not num nut obj old opt pad pan
pid pip pkg pod pop pos pow pub put pwd rad ram ran raw red ref reg rem rep req res ret rev rgb rid rm rom
rot row rpm rss run sed seg set sim sin sub sum sup svg tab tag tan tar ten tip tmp top tor tun url utf val
var vec vet vim wan war web wet wiz zip zen zig zod jet bat bet bug bun bus but dab dad dam den dig dim din
dip dog don dot dub dug fad fan fed fig fin fit fog fun fur gab gap gas gel gem gig gum gut jab jam jaw jig
jot jug jut keg kid kin lad lag lap led leg lid lip lob lot lug mad mag mob mod mom mop mud mug nab nag nap
nod pad pal pat pen pep pet pig pin pit pot pub pug pun pup rag rap rat rib rig rim rip rob rod rot rub rug
rum sad sag sap sat set sip sit sob sod sun tab tad tan tap tat ten tin tip tog ton tot tub tug vat vow wag
web wig win wit wok won zap
'''.split())


def candidates(patterns=('CVC',)) -> list[str]:
    """All strings over the consonant/vowel alphabet matching any of the patterns, sorted."""
    out = set()
    for pat in patterns:
        pools = [CONSONANTS if ch == 'C' else VOWELS for ch in pat]
        for tup in itertools.product(*pools):
            out.add(''.join(tup))
    return sorted(out)


def lexical_filter(names, max_zipf=1.5, langs=('en', 'de', 'fr', 'es', 'it', 'pt', 'nl')):
    """Drop real words (wordfreq Zipf frequency >= max_zipf in any language), keywords and code tokens.

    Returns (kept, dropped) where dropped maps name -> reason.
    """
    from wordfreq import zipf_frequency

    import builtins

    kept, dropped = [], {}
    py_names = set(keyword.kwlist) | {n.lower() for n in dir(builtins)}
    for n in names:
        if n in RESERVED:
            dropped[n] = 'reserved'
            continue
        if n in CODE_BLOCKLIST or n in py_names:
            dropped[n] = 'code'
            continue
        z = max(zipf_frequency(n, lang) for lang in langs)
        if z >= max_zipf:
            dropped[n] = f'word zipf={z:.2f}'
            continue
        kept.append(n)
    return kept, dropped
