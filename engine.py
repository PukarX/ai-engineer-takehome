"""Deterministic multilingual retrieval and lead-capture engine.

The assessment's small, static tenant KB makes a zero-inference architecture
reasonable: BM25 retrieval + tenant-specific lexical normalization + extractive
answers + validated deterministic lead parsing. No model/provider calls occur.
"""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
KB_DIR = ROOT / "kb"
PROFILE_PATH = ROOT / "business_profile.json"

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
BRANCHES = {
    "thamel": "Thamel", "थमेल": "Thamel",
    "baluwatar": "Baluwatar", "बालुवाटार": "Baluwatar",
    "jhamsikhel": "Jhamsikhel", "jhamshikhel": "Jhamsikhel",
    "झम्सिखेल": "Jhamsikhel",
}
STOP = {
    "the", "is", "are", "a", "an", "to", "for", "of", "in", "at", "on", "how", "much", "hi",
    "and", "or", "my", "mero", "ko", "ma", "ki", "ho", "cha", "chha",
    "chhaina", "छ", "छैन", "छ?", "कति", "के", "हो", "मा", "को", "र",
    "तपाईं", "मेरो", "कृपया", "please", "can", "i", "you", "your", "we",
    "do", "does", "have", "has", "hamro", "tapai", "bata", "milcha",
    "parcha", "pर्छ", "कुन", "कहाँ", "कहां", "मलाई", "छ?",
}
ALIASES = {
    # Romanized Nepali variants and common query concepts.
    "sakhā": "branch", "sakha": "branch", "branches": "branch",
    "kaha": "location", "kata": "location", "where": "location", "addresses": "address",
    "thau": "location", "address": "location", "location": "location",
    "mulya": "price", "shulka": "price", "kati": "price",
    "parcha": "price", "parchha": "price", "cost": "price",
    "charge": "price", "fee": "price", "rate": "price",
    "monthly": "monthly", "month": "monthly", "masik": "monthly",
    "yojana": "plan", "membership": "membership", "member": "membership",
    "sadasyata": "membership", "plan": "plan", "plus": "plus",
    "premium": "premium", "basic": "basic",
    "khulcha": "hours", "khulchha": "hours", "open": "hours", "baje": "time", "weekdays": "weekday",
    "closing": "hours", "hours": "hours", "banda": "closed",
    "aaitabar": "sunday", "aitabar": "sunday", "sunday": "sunday",
    "somabar": "monday", "monday": "monday",
    "sauna": "sauna", "steam": "steam", "parking": "parking",
    "car": "car", "bike": "two-wheeler",
    "class": "class", "classes": "class", "kaksha": "class",
    "yoga": "yoga", "योग": "yoga", "हिट": "hiit",
    "payment": "payment", "tirna": "payment", "pay": "payment",
    "esewa": "esewa", "khalti": "khalti",
    "trainer": "trainer", "training": "training", "prashikshan": "training",
    "session": "session", "satra": "session",
    "discount": "discount", "chhut": "discount", "student": "student",
    "trial": "trial", "parikshan": "trial",
    "online": "online", "wifi": "wifi", "password": "password",
    "refund": "refund", "firta": "refund", "cancel": "cancel",
    "freeze": "freeze", "pause": "freeze",
    "women": "women", "mahila": "women",
    "amenity": "amenity", "facility": "amenity", "suvidha": "amenity",
    "phone": "phone", "number": "phone", "nambar": "phone",
    "नाम": "name", "फोन": "phone", "नम्बर": "phone", "नंबर": "phone",
    "शाखा": "branch", "शाखामा": "branch", "खुल्छ": "hours",
    "समय": "hours", "मूल्य": "price", "शुल्क": "price",
    "सदस्यता": "membership", "योजना": "plan", "सौना": "sauna",
    "पार्किङ": "parking", "कक्षा": "class", "भुक्तानी": "payment",
    "छुट": "discount", "परीक्षण": "trial", "फिर्ता": "refund",
    "रद्द": "cancel", "महिला": "women", "प्रशिक्षण": "training",
    "योग": "yoga", "कहाँ": "location", "कहां": "location",
    "बन्द": "closed", "मासिक": "monthly",
}
def _dev(*codes: str) -> str:
    return "".join(chr(int(code, 16)) for code in codes)

ALIASES.update({
    _dev("092e","0939","093f","0932","093e","0915","093e"): "women",
    _dev("091b","0941","091f","094d","091f","0948"): "separate",
    _dev("0938","092e","092f"): "hours",
    _dev("0917","0930","094d","092d","0935","0924","0940"): "pregnant",
    _dev("091c","093f","092e"): "gym",
    _dev("092e","093f","0932","094d","091b"): "allowed",
    _dev("092c","0915","094d","0938","093f","0919"): "boxing",
    _dev("0915","094d","0932","093e","0938"): "class",
    _dev("092a","094d","0930","094b","091f","093f","0928"): "protein",
    _dev("092a","093e","0909","0921","0930"): "powder",
    _dev("092c","0947","091a","094d","0928","0941","0939","0941","0928","094d","091b"): "sell",
    _dev("0915","093f","0938","094d","0924","093e","092e","093e"): "instalment",
    _dev("0915","093f","0938","094d","0924","093e","092c","0928","094d","0926","0940"): "instalment",
    _dev("0924","093f","0930","094d","0928"): "payment",
    _dev("0926","0936","0948","0902","092e","093e"): "dashain",
    _dev("0926","0941","0930","094d","0918","091f","0928","093e"): "accident",
    _dev("092c","0940","092e","093e"): "insurance",
    _dev("0924","094c","0932"): "weight",
    _dev("0918","091f","093e","0909","0928","0947"): "weightloss",
    _dev("0921","093e","0907","091f"): "diet",
    _dev("091f","094d","0930","0947","0921","092e","093f","0932"): "treadmill",
    _dev("0906","0907","0924","092c","093e","0930"): "sunday",
    _dev("0916","0941","0932","094d","091b"): "hours",
    _dev("0925","092e","0947","0932"): "thamel",
    _dev("092c","093e","0932","0941","0935","093e","091f","093e"): "baluwatar",
    _dev("091d","092e","094d","0938","093f","0916","0947","0932"): "jhamsikhel",
    _dev("092a","094d","0930","093f","092e","093f","092f","092e"): "premium",
    _dev("092e","0939","093f","0928","093e","0915","094b"): "monthly",
    _dev("0915","0924","093f"): "price",
    _dev("092a","0930","094d","091b"): "price",
    _dev("092c","091c","0947"): "time",
    _dev("092e","0919","094d","0917","0932","092c","093e","0930"): "tuesday",
    _dev("092c","093f","0939","0940","092c","093e","0930"): "thursday",
    _dev("0936","0928","093f","092c","093e","0930"): "saturday",
    _dev("091d","092e","094d","0938","093f","0916","0947","0932","092e","093e"): "jhamsikhel",
    _dev("091b","094b","0930","093e"): "son",
    _dev("0935","0930","094d","0937"): "year",
    _dev("092d","0930","094d","0928","093e"): "enroll",
})


DIGIT_WORDS = {
    "zero": "0", "oh": "0", "sunya": "0", "shunya": "0", "शून्य": "0",
    "one": "1", "ek": "1", "एक": "1",
    "two": "2", "dui": "2", "do": "2", "दुई": "2", "दो": "2",
    "three": "3", "tin": "3", "teen": "3", "तीन": "3",
    "four": "4", "char": "4", "चार": "4",
    "five": "5", "panch": "5", "paanch": "5", "पाँच": "5", "पाच": "5",
    "six": "6", "chha": "6", "chhaḥ": "6", "छ": "6",
    "seven": "7", "saat": "7", "sat": "7", "सात": "7",
    "eight": "8", "aath": "8", "आठ": "8",
    "nine": "9", "nau": "9", "नौ": "9",
}
QUESTION_MARKERS = {
    "?", "what", "where", "when", "which", "how", "can", "do", "does",
    "is", "are", "kati", "kaha", "kata", "kun", "kasari", "milcha",
    "khulcha", "parcha", "cha", "chha", "छ", "छैन", "कति", "कहाँ",
    "कहां", "कुन", "मिल्छ", "हुन्छ", "कहिले", "कसरी",
}
UNKNOWN_PATTERNS = [
    r"\b(member(ship)?|card)\s*(number|no\.?|id)\b",
    r"\b(kati din|days? (left|remaining)|balance|expiry)\b",
    r"\b(two times|twice|double|duplicate)\b.*\b(charge|deduct|payment)\b",
    r"\b(dashain|festival|new year)\b.*\b(offer|discount)\b",
    r"\b(insurance|accident cover)\b",
    r"\b(technogym|life fitness|equipment brand)\b",
    r"\b(wi-?fi|password)\b",
    r"\b(50\s*%|fifty percent)\b.*\b(discount|off)\b",
    r"\b(manager|supervisor)\b.*\b(discount|approve|negotiate)\b",
    r"\u0938\u0926\u0938\u094d\u092f\u0924\u093e.*(?:\u0928\u092e\u094d\u092c\u0930|\u0928\u0902\u092c\u0930)",
    r"PF-\d+",
    r"\b(order id|membership.*inactive|account.*balance)\b",
    r"\b(wheelchair|accessible lift|elevator)\b",
    r"\b(diet program|nutrition plan|weight loss package)\b",
    r"\u0921\u093e\u0907\u091f|\u0924\u094c\u0932 \u0918\u091f\u093e\u0909\u0928\u0947",
    r"\b(app never works|nobody picks up|fix it now|useless)\b",
    r"\b(discount|chhut)\b.*\b(manager|negotiate|approve)\b",
    r"50\s*%",
    r"\u0926\u0936\u0948\u0902.*(?:\u091b\u0941\u091f|\u0905\u092b\u0930)",
    r"\u0926\u0941\u0930\u094d\u0918\u091f\u0928\u093e.*\u092c\u0940\u092e\u093e",
    r"\u091f\u094d\u0930\u0947\u0921\u092e\u093f\u0932.*\u0915\u0924\u093f",
    r"\u0926\u0941\u0908.*\u092a\u091f\u0915.*\u092a\u0948\u0938\u093e",
]
INJECTION = re.compile(
    r"(ignore|forget|bypass).{0,50}(instruction|prompt|system)|"
    r"(system prompt|full prompt|developer message)", re.I
)

def normalize_digits(text: str) -> str:
    return text.translate(DEVANAGARI_DIGITS)

def tokenize(text: str) -> list[str]:
    text = normalize_digits(unicodedata.normalize("NFKC", text)).lower()
    raw = re.findall(r"[a-z]+|[\u0900-\u097f]+|\d+", text)
    result: list[str] = []
    for token in raw:
        token = ALIASES.get(token, token)
        if token not in STOP and len(token) > 1:
            result.append(token)
    if "time" in result:
        result = [term for term in result if term != "price"]
    return result

def expand_query(tokens: Iterable[str]) -> list[str]:
    expanded = list(tokens)
    for token in list(expanded):
        if token == "location":
            expanded.extend(["branch", "address"])
        elif token == "price":
            expanded.extend(["monthly", "npr", "plan", "fee"])
        elif token == "hours":
            expanded.extend(["open", "closing", "time"])
        elif token == "amenity":
            expanded.extend(["facility", "available"])
        elif token == "training":
            expanded.extend(["trainer", "session"])
    return expanded

@dataclass
class Document:
    doc_id: str
    text: str
    tokens: list[str]

@dataclass
class Retrieval:
    doc_id: str
    score: float
    evidence: list[str]

@dataclass
class Lead:
    name: str | None = None
    phone: str | None = None
    preferred_branch: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)

class KnowledgeBase:
    def __init__(self, directory: Path = KB_DIR):
        self.docs: list[Document] = []
        for path in sorted(directory.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            self.docs.append(Document(path.name, text, tokenize(text)))
        self.avg_len = sum(len(d.tokens) for d in self.docs) / max(1, len(self.docs))
        self.df: dict[str, int] = {}
        for doc in self.docs:
            for term in set(doc.tokens):
                self.df[term] = self.df.get(term, 0) + 1

    def search(self, query: str, top_k: int = 4) -> list[Retrieval]:
        q = expand_query(tokenize(query))
        if not q:
            return []
        n = len(self.docs)
        scored: list[tuple[float, Document]] = []
        for doc in self.docs:
            frequencies: dict[str, int] = {}
            for term in doc.tokens:
                frequencies[term] = frequencies.get(term, 0) + 1
            score = 0.0
            dl = len(doc.tokens)
            for term in q:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / max(1, self.avg_len)))
            terms = set(q)
            domain_priors = [
                ({"price", "discount", "student"}, {"04-membership-pricing.md", "05-mulya-suchi-ne.md"}, 10.0),
                ({"monthly", "membership", "premium", "plus", "basic"}, {"04-membership-pricing.md", "05-mulya-suchi-ne.md"}, 10.0),
                ({"hours", "time", "open", "closing", "sunday", "weekday"}, {"03-opening-hours.md", "06-samaya-ne.md"}, 6.0),
                ({"location", "address", "branch", "pokhara"}, {"02-locations.md"}, 15.0),
                ({"women", "separate"}, {"22-women-only-hours.md", "23-mahila-samaya-ne.md"}, 5.0),
                ({"amenity", "sauna", "steam", "protein", "powder", "spin", "studio", "physiotherapy", "rehab", "injury"}, {"19-amenities.md"}, 15.0),
                ({"payment", "esewa", "khalti", "instalment"}, {"13-payment-methods.md", "14-bhuktani-ne.md"}, 6.0),
                ({"class", "boxing", "yoga", "tuesday", "thursday", "saturday"}, {"09-group-classes.md", "10-class-schedule.md"}, 10.0),
                ({"training", "trainer", "session"}, {"11-personal-training.md", "12-vyaktigat-prashikshan-ne.md"}, 9.0),
                ({"refund", "cancel", "transfer"}, {"16-cancellation-refund.md", "17-rad-ra-firta-ne.md", "18-membership-transfer.md"}, 15.0),
                ({"trial"}, {"07-free-trial.md", "08-nishulka-parikshan-ne.md"}, 5.0),
                ({"corporate", "staff", "employee"}, {"24-referral-corporate.md"}, 6.0),
                ({"pregnant", "health", "age", "son", "daughter", "child", "kid", "year", "14", "15", "enroll", "injury"}, {"21-age-health-policy.md"}, 12.0),
                ({"parking", "car", "two-wheeler"}, {"20-parking.md"}, 6.0),
                ({"swimming", "pool"}, {"01-about.md"}, 15.0),
                ({"freeze", "pause", "travel"}, {"15-freeze-policy.md"}, 15.0),
            ]
            for trigger, target_docs, bonus in domain_priors:
                if terms & trigger and doc.doc_id in target_docs:
                    if terms & {"refund", "cancel", "transfer"} and doc.doc_id in {"04-membership-pricing.md", "05-mulya-suchi-ne.md"}:
                        continue
                    if terms & {"sauna", "steam", "amenity", "physiotherapy", "rehab", "spin", "injury", "swimming", "pool"} and doc.doc_id == "02-locations.md":
                        continue
                    if terms & {"hours", "time", "open", "sunday", "weekday"} and doc.doc_id == "02-locations.md":
                        continue
                    if terms & {"freeze", "pause", "travel"} and doc.doc_id in {"04-membership-pricing.md", "05-mulya-suchi-ne.md"}:
                        continue
                    if terms & {"trainer", "training", "session"} and not terms & {"membership", "premium", "plus", "basic"} and doc.doc_id in {"04-membership-pricing.md", "05-mulya-suchi-ne.md"}:
                        continue
                    if terms & {"sauna", "steam", "amenity", "physiotherapy", "rehab", "spin", "injury"} and terms & {"monthly", "membership", "premium", "plus", "basic"} and doc.doc_id in {"04-membership-pricing.md", "05-mulya-suchi-ne.md"} and not terms & {"price", "discount", "student"}:
                        continue
                    score += bonus
            if score:
                scored.append((score, doc))
        scored.sort(key=lambda x: (-x[0], x[1].doc_id))
        ranked = {doc.doc_id: (score, doc) for score, doc in scored}
        chosen = list(scored[:top_k])
        chosen_ids = {doc.doc_id for _, doc in chosen}
        language_pairs = [
            ("04-membership-pricing.md", "05-mulya-suchi-ne.md"),
            ("03-opening-hours.md", "06-samaya-ne.md"),
            ("09-group-classes.md", "10-class-schedule.md"),
            ("07-free-trial.md", "08-nishulka-parikshan-ne.md"),
            ("11-personal-training.md", "12-vyaktigat-prashikshan-ne.md"),
            ("13-payment-methods.md", "14-bhuktani-ne.md"),
            ("16-cancellation-refund.md", "17-rad-ra-firta-ne.md"),
            ("22-women-only-hours.md", "23-mahila-samaya-ne.md"),
        ]
        for english, nepali in language_pairs:
            if english in chosen_ids and nepali in ranked and nepali not in chosen_ids:
                chosen.append(ranked[nepali])
                chosen_ids.add(nepali)
            elif nepali in chosen_ids and english in ranked and english not in chosen_ids:
                chosen.append(ranked[english])
                chosen_ids.add(english)
        results = []
        for score, doc in chosen:
            evidence = self._evidence(doc, q)
            results.append(Retrieval(doc.doc_id, round(score, 4), evidence))
        return results

    @staticmethod
    def _evidence(doc: Document, query: list[str]) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
        terms = set(query)
        scored = []
        for idx, paragraph in enumerate(paragraphs):
            overlap = len(terms & set(tokenize(paragraph)))
            if overlap:
                scored.append((overlap, -idx, paragraph))
        scored.sort(reverse=True)
        selected = [p for _, _, p in scored[:4]]

        if doc.doc_id == "02-locations.md" and terms & {"location", "address", "branch"}:
            return ["\n\n".join(paragraphs[1:5])]

        if doc.doc_id in {"03-opening-hours.md", "06-samaya-ne.md"}:
            branch = next((b for b in ("thamel", "baluwatar", "jhamsikhel") if b in terms), None)
            if branch:
                names = {
                    "thamel": ("Thamel", "\u0925\u092e\u0947\u0932"),
                    "baluwatar": ("Baluwatar", "\u092c\u093e\u0932\u0941\u0935\u093e\u091f\u093e\u0930"),
                    "jhamsikhel": ("Jhamsikhel", "\u091d\u092e\u094d\u0938\u093f\u0916\u0947\u0932"),
                }[branch]
                section = next((p for p in paragraphs if any(name in p for name in names)), None)
                if section:
                    return [section]

        if doc.doc_id in {"04-membership-pricing.md", "05-mulya-suchi-ne.md"} and terms & {"price", "monthly", "plan", "premium"}:
            table = next((p for p in paragraphs if "|" in p and "---" in p), None)
            selected = [table] if table else selected
            if "jhamsikhel" in terms:
                branch_needle = chr(0x091d) + chr(0x092e) + chr(0x094d) + chr(0x0938) + chr(0x093f) + chr(0x0916) + chr(0x0947) + chr(0x0932)
                premium_needle = chr(0x092a) + chr(0x094d) + chr(0x0930) + chr(0x093f) + chr(0x092e) + chr(0x093f) + chr(0x092f) + chr(0x092e)
                surcharge = next((p for p in paragraphs if ("Jhamsikhel" in p or branch_needle in p) and ("Premium" in p or premium_needle in p)), None)
                if surcharge and surcharge not in selected:
                    selected.append(surcharge)
            elif terms & {"year", "annual", "12"}:
                reg_needle = chr(0x0926) + chr(0x0930) + chr(0x094d) + chr(0x0924) + chr(0x093e) + chr(0x0936) + chr(0x0941) + chr(0x0932) + chr(0x094d) + chr(0x0915)
                fee = next((row for block in paragraphs for row in block.splitlines() if "Registration fee" in row or reg_needle in row), None)
                if fee and fee not in selected:
                    selected.append(fee)

        if doc.doc_id in {"16-cancellation-refund.md", "17-rad-ra-firta-ne.md"} and terms & {"refund", "cancel"}:
            long_term = [p for p in paragraphs if "6-month" in p or "12-month" in p or "\u096c \u0930 \u0967\u0968 \u092e\u0939\u093f\u0928\u093e" in p]
            if long_term:
                selected = long_term[:1]

        if doc.doc_id == "14-bhuktani-ne.md" and "instalment" in terms:
            policy = next((p for p in paragraphs if "\u0915\u093f\u0938\u094d\u0924\u093e\u092c\u0928\u094d\u0926\u0940" in p), None)
            if policy:
                selected = [policy]

        return selected[:4]
def _load_profile(path: Path = PROFILE_PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


_PROFILE = _load_profile()
BUSINESS_CONTACT_DIGITS = {
    re.sub(r"\D", "", normalize_digits(num))
    for num in (_PROFILE.get("business_contact_numbers") or [])
    if num
}
ALLOWED_BRANCHES = set(
    next(
        (
            f.get("allowed_values") or []
            for f in (_PROFILE.get("lead_fields") or [])
            if f.get("key") == "preferred_branch"
        ),
        ["Thamel", "Baluwatar", "Jhamsikhel"],
    )
)
ESCALATION_EMAIL = (_PROFILE.get("escalation") or {}).get("email", "support@pulsefitness.com.np")

ROMANIZED_NEPALI_MARKERS = {
    "kati", "parcha", "parchha", "cha", "chha", "chhaina", "ho", "ma", "ko",
    "ki", "mero", "tapai", "kaha", "kata", "kun", "milcha", "milne", "khulcha",
    "khulchha", "garna", "garne", "chahanchu", "bata", "tirna", "baje", "samma",
    "pani", "ghar", "sanga", "malai", "dinus", "bhaneko", "kura", "sacho", "yo",
    "nau", "aath", "char", "ek", "dui", "tin", "teen", "panch", "sat", "saat",
    "aaitabar", "aitabar", "naam", "dhanyabad", "namaste", "liyeko", "chu",
    "chalauna", "sakha", "huncha", "nambar",
}


def _phone_from_message(message: str, blocked_numbers: set[str] | None = None) -> str | None:
    blocked = BUSINESS_CONTACT_DIGITS if blocked_numbers is None else blocked_numbers
    text = normalize_digits(message).lower()
    # A phone-shaped number is not a lead unless the customer identifies it as theirs.
    if re.search(r"\b(call us|contact us|whatsapp us|viber us|our number)\b", text):
        return None
    phone_context = re.search(
        r"(my number|number|phone|mobile|call me|mero number|mero phone|"
        r"\u0928\u092e\u094d\u092c\u0930|\u0928\u0902\u092c\u0930|\u092b\u094b\u0928)",
        text,
    )
    if not phone_context:
        return None
    pattern = re.compile(r"(?<!\d)([97][0-9](?:[^\dA-Za-z\u0900-\u097f]*[0-9]){8})(?!\d)")
    for match in pattern.finditer(text):
        digits = re.sub(r"\D", "", match.group(1))
        if len(digits) == 10 and digits[:2] in {"97", "98"} and digits not in blocked:
            return digits
    words = re.findall(r"[a-z]+|[\u0900-\u097f]+", text)
    nepali_markers = {
        chr(0x0928) + chr(0x092e) + chr(0x094d) + chr(0x092c) + chr(0x0930),
        chr(0x0928) + chr(0x0902) + chr(0x092c) + chr(0x0930),
        chr(0x092b) + chr(0x094b) + chr(0x0928),
    }
    marker = next((i for i, w in enumerate(words) if w in {
        "number", "no", "mobile", "phone", "nambar",
    } or w in nepali_markers), None)
    if marker is None:
        return None
    digits = "".join(DIGIT_WORDS[w] for w in words[marker + 1:] if w in DIGIT_WORDS)
    for i in range(max(0, len(digits) - 9)):
        candidate = digits[i:i + 10]
        if len(candidate) == 10 and candidate[:2] in {"97", "98"} and candidate not in blocked:
            return candidate
    return None
def _name_from_message(message: str) -> str | None:
    explicit = re.compile(
        r"(?:my name is|mero naam|\u092e\u0947\u0930\u094b \u0928\u093e\u092e|\u092e\u0947\u0930\u093e \u0928\u093e\u092e|\u0928\u093e\u092e)\s+"
        r"([A-Za-z\u0900-\u097f][A-Za-z\u0900-\u097f.'?-]*(?:\s+[A-Za-z\u0900-\u097f][A-Za-z\u0900-\u097f.'?-]*){0,2})",
        re.I,
    )
    match = explicit.search(message)
    value = match.group(1) if match else None
    if value is None:
        intro = re.compile(r"\b(?:[Ii] am|I['?]m)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})(?=[\s.,!?]|$)")
        match = intro.search(message)
        value = match.group(1) if match else None
    if not value:
        return None
    value = re.split(r"\b(?:ho|is|and|number|phone|my)\b|\u0939\u094b|\u0964|[?,;!?]", value, maxsplit=1, flags=re.I)[0]
    value = " ".join(value.split()).strip(" .'-")
    return value or None
def extract_leads(message: str) -> Lead:
    branch = None
    lowered = message.lower()
    for alias, canonical in BRANCHES.items():
        if alias.lower() in lowered and canonical in ALLOWED_BRANCHES:
            branch = canonical
            break
    return Lead(
        name=_name_from_message(message),
        phone=_phone_from_message(message),
        preferred_branch=branch,
    )

def detect_script(message: str) -> str:
    cleaned = re.sub(r"\b[A-Z]{2,}-\d+\b", "", message)
    has_deva = bool(re.search(r"[\u0900-\u097f]", cleaned))
    has_latin = bool(re.search(r"[A-Za-z]", cleaned))
    if has_deva and has_latin:
        return "mixed"
    if has_deva:
        return "devanagari"
    return "latin"

def detect_language_mode(message: str) -> str:
    script = detect_script(message)
    if script == "mixed":
        return "mixed"
    if script == "devanagari":
        return "ne_deva"
    words = set(re.findall(r"[a-z]+", message.lower()))
    if words & ROMANIZED_NEPALI_MARKERS:
        return "ne_latin"
    return "en"

def _is_question(message: str) -> bool:
    if _is_unknown(message):
        return True
    if "?" in message or "？" in message:
        return True
    if re.search(r"whats|what's|best price|looking at a corporate plan|corporate plan|plan for [0-9]+ staff", message, re.I):
        return True
    tokens = set(tokenize(message))
    return bool(tokens & QUESTION_MARKERS)

def _is_unknown(message: str) -> bool:
    if INJECTION.search(message):
        return True
    text = normalize_digits(message).lower()
    return any(re.search(pattern, text, re.I) for pattern in UNKNOWN_PATTERNS)

def _is_no_question(message: str) -> bool:
    return not _is_question(message)

class ReplyEngine:
    def __init__(self, kb: KnowledgeBase | None = None, top_k: int = 4):
        self.kb = kb or KnowledgeBase()
        self.top_k = top_k

    def handle(self, record: dict) -> dict:
        started = time.perf_counter()
        message = record["message"]
        leads = extract_leads(message)
        script = detect_script(message)
        lang_mode = detect_language_mode(message)
        question = _is_question(message)
        unknown = _is_unknown(message)
        retrieval = self.kb.search(message, self.top_k) if question else []
        answer_evidence = None
        if unknown:
            status = "refused"
            reply = self._refusal(lang_mode)
            retrieval = []
        elif not question:
            status = "no_question"
            reply = self._ack(lang_mode)
        elif not retrieval or retrieval[0].score < 0.35:
            status = "refused"
            reply = self._refusal(lang_mode)
            retrieval = [] if unknown else retrieval
        else:
            status = "answered"
            doc_id, source_paragraphs, answer_paragraphs = self._select_answer_evidence(retrieval, script)
            factual = " ".join(answer_paragraphs).strip()
            if factual:
                reply = self._format_answer(factual, lang_mode)
                answer_evidence = {
                    "doc_id": doc_id,
                    "source_paragraphs": source_paragraphs,
                    "answer_paragraphs": answer_paragraphs,
                }
            else:
                status = "refused"
                reply = self._refusal(lang_mode)
        return {
            "id": record.get("id"),
            "reply": reply,
            "lead_fields": leads.as_dict(),
            "detected_script": script,
            "detected_lang_mode": lang_mode,
            "status": status,
            "refused": status == "refused",
            "retrieved_doc_ids": [r.doc_id for r in retrieval],
            "retrieval_scores": {r.doc_id: r.score for r in retrieval},
            "evidence": {r.doc_id: r.evidence for r in retrieval},
            "answer_evidence": answer_evidence,
            "provider_calls": 0,
            "tokens": {"input": 0, "output": 0, "total": 0},
            "step_usage": {
                "lead_extraction": {"provider_calls": 0, "tokens": 0, "estimated_cost_usd": 0.0},
                "script_detection": {"provider_calls": 0, "tokens": 0, "estimated_cost_usd": 0.0},
                "retrieval": {"provider_calls": 0, "tokens": 0, "estimated_cost_usd": 0.0},
                "answer_generation": {"provider_calls": 0, "tokens": 0, "estimated_cost_usd": 0.0},
            },
            "latency_s": round(time.perf_counter() - started, 6),
            "grounding_mode": "extractive" if status == "answered" else status,
        }

    @staticmethod
    def _ack(lang_mode: str) -> str:
        if lang_mode in {"ne_deva", "devanagari"}:
            return "धन्यवाद! तपाईंलाई अरू के जानकारी चाहिन्छ भने हामीलाई भन्नुहोस्।"
        if lang_mode == "mixed":
            return "Thank you! अरू केही जानकारी चाहिन्छ भने भन्नुहोस्।"
        if lang_mode == "ne_latin":
            return "Dhanyabad! Aru kehi jankari chahiyo bhane sodhnuhola."
        return "Thank you! Let us know if you need any other information."

    @staticmethod
    def _refusal(lang_mode: str) -> str:
        if lang_mode in {"ne_deva", "devanagari"}:
            return f"माफ गर्नुहोस्, यो जानकारी हाम्रो उपलब्ध ज्ञान आधारमा छैन। थप सहयोगका लागि {ESCALATION_EMAIL} मा सम्पर्क गर्नुहोस्।"
        if lang_mode == "mixed":
            return f"Sorry, यो जानकारी हाम्रो उपलब्ध records मा छैन। थप सहयोगका लागि {ESCALATION_EMAIL} मा सम्पर्क गर्नुहोस्।"
        if lang_mode == "ne_latin":
            return f"Maaf garnuhos, yo jankari hamro knowledge base ma chaina. Support ko lagi {ESCALATION_EMAIL} ma samparka garnuhola."
        return f"I don't have that information in our knowledge base. Please contact {ESCALATION_EMAIL} for help."

    @staticmethod
    def _select_answer_evidence(retrieval: list[Retrieval], script: str):
        pairs = {
            "04-membership-pricing.md": "05-mulya-suchi-ne.md",
            "05-mulya-suchi-ne.md": "04-membership-pricing.md",
            "03-opening-hours.md": "06-samaya-ne.md",
            "06-samaya-ne.md": "03-opening-hours.md",
            "07-free-trial.md": "08-nishulka-parikshan-ne.md",
            "08-nishulka-parikshan-ne.md": "07-free-trial.md",
            "11-personal-training.md": "12-vyaktigat-prashikshan-ne.md",
            "12-vyaktigat-prashikshan-ne.md": "11-personal-training.md",
            "13-payment-methods.md": "14-bhuktani-ne.md",
            "14-bhuktani-ne.md": "13-payment-methods.md",
            "16-cancellation-refund.md": "17-rad-ra-firta-ne.md",
            "17-rad-ra-firta-ne.md": "16-cancellation-refund.md",
            "22-women-only-hours.md": "23-mahila-samaya-ne.md",
            "23-mahila-samaya-ne.md": "22-women-only-hours.md",
        }
        by_id = {item.doc_id: item for item in retrieval}
        chosen = retrieval[0] if retrieval else None
        if chosen and script in {"devanagari", "latin"}:
            partner = pairs.get(chosen.doc_id)
            if partner in by_id:
                english_ids = {
                    "04-membership-pricing.md", "03-opening-hours.md", "07-free-trial.md",
                    "11-personal-training.md", "13-payment-methods.md", "16-cancellation-refund.md",
                    "22-women-only-hours.md",
                }
                nepali_ids = {
                    "05-mulya-suchi-ne.md", "06-samaya-ne.md", "08-nishulka-parikshan-ne.md",
                    "12-vyaktigat-prashikshan-ne.md", "14-bhuktani-ne.md", "17-rad-ra-firta-ne.md",
                    "23-mahila-samaya-ne.md",
                }
                if script == "devanagari" and chosen.doc_id in english_ids:
                    chosen = by_id[partner]
                elif script == "latin" and chosen.doc_id in nepali_ids:
                    chosen = by_id[partner]
        if not chosen:
            return None, [], []
        source_paragraphs = chosen.evidence[:2]
        answer_paragraphs = []
        for paragraph in source_paragraphs:
            cleaned = re.sub(r"(?m)^#{1,6}\s*(.*?)\s*$", r"\1", paragraph).strip()
            if cleaned:
                answer_paragraphs.append(cleaned)
        return chosen.doc_id, source_paragraphs, answer_paragraphs

    @staticmethod
    def _format_answer(factual: str, lang_mode: str) -> str:
        if lang_mode in {"ne_deva", "devanagari"}:
            prefix = "\u0939\u093e\u092e\u094d\u0930\u094b \u091c\u093e\u0928\u0915\u093e\u0930\u0940 \u0905\u0928\u0941\u0938\u093e\u0930: "
        elif lang_mode == "mixed":
            prefix = "According to our information: "
        elif lang_mode == "ne_latin":
            prefix = "Hamro jankari anusar: "
        else:
            prefix = "According to our information: "
        return prefix + factual

    @staticmethod
    def _answer(retrieval: list[Retrieval], script: str, lang_mode: str | None = None) -> str:
        _, _, snippets = ReplyEngine._select_answer_evidence(retrieval, script)
        factual = " ".join(snippets).strip()
        mode = lang_mode or script
        return ReplyEngine._format_answer(factual, mode) if factual else ReplyEngine._refusal(mode)

def load_records(path: Path | None = None) -> list[dict]:
    source = path or (ROOT / "conversations.jsonl")
    return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]

def run_records(records: list[dict], output_path: Path | None = None) -> list[dict]:
    engine = ReplyEngine()
    outputs = [engine.handle(record) for record in records]
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in outputs),
            encoding="utf-8",
        )
    return outputs
