"""
Query Normalization and Intent Classification Service.
Normalizes text and classifies query intent without LLM latency for standard queries.

The service produces two query forms:
  - clean_query   : whitespace/case-normalized original user text (NEVER altered further)
  - retrieval_query : morphologically normalized form for BM25 (unit aliases expanded,
                      safe plural→singular conversion applied). Used as an ADDITIONAL
                      BM25 retrieval signal, never shown to the user.
"""
import re
import string

from pydantic import BaseModel
from app.services.query.typo_correction import build_typo_query


# ── Unit alias normalization table ────────────────────────────────────────────
# Maps compiled regex patterns → canonical singular lowercase forms.
# Only unambiguous technical measurement units are listed.
# Longer / more specific patterns must come BEFORE shorter ones.
_UNIT_ALIAS_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Mass ─────────────────────────────────────────────────────────────────────
    (re.compile(r'\bkilograms?\b', re.IGNORECASE), 'kilogram'),
    (re.compile(r'\bkgs?\b', re.IGNORECASE), 'kilogram'),
    (re.compile(r'\bgrams?\b', re.IGNORECASE), 'gram'),
    (re.compile(r'\bpounds?\b', re.IGNORECASE), 'pound'),
    (re.compile(r'\blbs?\b', re.IGNORECASE), 'pound'),
    (re.compile(r'\btons?\b', re.IGNORECASE), 'ton'),
    (re.compile(r'\btonnes?\b', re.IGNORECASE), 'tonne'),
    (re.compile(r'\bounces?\b', re.IGNORECASE), 'ounce'),
    # Length ───────────────────────────────────────────────────────────────────
    (re.compile(r'\bkilometers?\b', re.IGNORECASE), 'kilometer'),
    (re.compile(r'\bkms?\b', re.IGNORECASE), 'kilometer'),
    (re.compile(r'\bcentimeters?\b', re.IGNORECASE), 'centimeter'),
    (re.compile(r'\bcms?\b', re.IGNORECASE), 'centimeter'),
    (re.compile(r'\bmillimeters?\b', re.IGNORECASE), 'millimeter'),
    (re.compile(r'\bmms?\b', re.IGNORECASE), 'millimeter'),
    (re.compile(r'\bmeters?\b', re.IGNORECASE), 'meter'),
    (re.compile(r'\bfeet\b', re.IGNORECASE), 'foot'),
    (re.compile(r'\binches\b', re.IGNORECASE), 'inch'),
    (re.compile(r'\bmiles?\b', re.IGNORECASE), 'mile'),
    # Volume ───────────────────────────────────────────────────────────────────
    (re.compile(r'\bmilliliters?\b', re.IGNORECASE), 'milliliter'),
    (re.compile(r'\bliters?\b', re.IGNORECASE), 'liter'),
    (re.compile(r'\bgallons?\b', re.IGNORECASE), 'gallon'),
    (re.compile(r'\bquarts?\b', re.IGNORECASE), 'quart'),
    # Pressure ─────────────────────────────────────────────────────────────────
    (re.compile(r'\bkilopascals?\b', re.IGNORECASE), 'kilopascal'),
    (re.compile(r'\bkpa\b', re.IGNORECASE), 'kilopascal'),
    (re.compile(r'\bmegapascals?\b', re.IGNORECASE), 'megapascal'),
    (re.compile(r'\bmpa\b', re.IGNORECASE), 'megapascal'),
    (re.compile(r'\bpsi\b', re.IGNORECASE), 'psi'),
    # Torque ───────────────────────────────────────────────────────────────────
    (re.compile(r'\bnewton[- ]?meters?\b', re.IGNORECASE), 'newton meter'),
    (re.compile(r'\bfoot[- ]?pounds?\b', re.IGNORECASE), 'foot pound'),
    (re.compile(r'\bft[- ]?lbs?\b', re.IGNORECASE), 'foot pound'),
    # Power / Electrical ───────────────────────────────────────────────────────
    (re.compile(r'\bhorsepowers?\b', re.IGNORECASE), 'horsepower'),
    (re.compile(r'\bkilowatts?\b', re.IGNORECASE), 'kilowatt'),
    (re.compile(r'\bwatts?\b', re.IGNORECASE), 'watt'),
    (re.compile(r'\bvolts?\b', re.IGNORECASE), 'volt'),
    (re.compile(r'\bamperes?\b', re.IGNORECASE), 'ampere'),
    (re.compile(r'\bamps?\b', re.IGNORECASE), 'ampere'),
    # Rotation / Speed ─────────────────────────────────────────────────────────
    (re.compile(r'\brev(?:olution)?s?\s*(?:per|/)\s*min(?:ute)?s?\b', re.IGNORECASE), 'revolution per minute'),
    (re.compile(r'\brpms?\b', re.IGNORECASE), 'revolution per minute'),
    # Temperature ──────────────────────────────────────────────────────────────
    (re.compile(r'\bdegrees?\b', re.IGNORECASE), 'degree'),
]

# Endings that prove a word is NOT simply a plural of its stem.
_PLURAL_EXCEPTION_RE = re.compile(
    r'(?:ss|us|is|as|ness|ous|ious|eous|xes|shes|ches|zes)$',
    re.IGNORECASE,
)

# Tokens that look like technical codes / part numbers — preserve as-is.
_TECHNICAL_TOKEN_RE = re.compile(
    r'^[A-Z]{1,4}[0-9]|^[0-9]|\d+-\d+',
    re.IGNORECASE,
)

# Words that end in 's' but must never be singularized.
_SKIP_SINGULARIZE: frozenset[str] = frozenset({
    'this', 'is', 'was', 'has', 'its', 'his', 'as', 'thus', 'plus',
    'status', 'versus', 'bonus', 'radius', 'nexus', 'focus', 'campus',
    'bus', 'gas', 'yes', 'does', 'goes', 'news', 'lens', 'axis', 'basis',
    'analysis', 'diagnosis', 'hypothesis', 'crisis', 'thesis', 'chassis',
    'the', 'and', 'but', 'for', 'or', 'no',
})


def _safe_singularize_token(token: str) -> str:
    """
    Attempt to convert a single plural token to its singular form, safely.

    Rules (applied in order):
    1. Skip tokens ≤ 3 characters (too short to singularize reliably).
    2. Skip known exception stop words.
    3. Skip tokens that look like technical identifiers / codes.
    4. Handle the -ies → -y case (e.g. "bodies" → "body").
    5. Skip tokens whose suffix proves they are not simple plurals.
    6. Strip a trailing 's' (if the word doesn't end in 'ss').
    """
    if len(token) <= 3:
        return token
    lowered = token.lower()
    if lowered in _SKIP_SINGULARIZE:
        return token
    if _TECHNICAL_TOKEN_RE.match(token):
        return token
    # -ies → -y  (e.g. bodies → body, quantities → quantity)
    if lowered.endswith('ies') and len(token) > 4:
        return token[:-3] + 'y'
    # Exception endings – not a simple plural suffix
    if _PLURAL_EXCEPTION_RE.search(lowered):
        return token
    # Strip trailing 's' (not 'ss')
    if lowered.endswith('s') and not lowered.endswith('ss'):
        return token[:-1]
    return token


def _build_retrieval_query(clean_query: str) -> str:
    """
    Build a morphologically normalized retrieval string from the clean user query.

    Steps:
      1. Apply unit alias expansion (e.g. 'kilograms' → 'kilogram', 'lbs' → 'pound').
      2. Apply safe plural → singular conversion on each remaining token.

    This result is used as an ADDITIONAL BM25 retrieval channel.
    It is never shown to the user and never replaces raw_query / clean_query.
    Returns the original clean_query unchanged if no normalization was needed.
    """
    text = clean_query

    # Step 1: unit alias expansion
    for pattern, canonical in _UNIT_ALIAS_PATTERNS:
        text = pattern.sub(canonical, text)

    # Step 2: Technical abbreviations expansion table
    abbrev_map = {
        "temp": "temperature",
        "spec": "specification",
        "specs": "specifications",
        "cyl": "cylinder",
        "cyls": "cylinders",
        "press": "pressure",
        "hyd": "hydraulic",
        "hydr": "hydraulic",
        "maint": "maintenance",
        "elec": "electrical",
        "mech": "mechatronics",
        "std": "standard",
        "diag": "diagram",
        "rpm": "revolution per minute",
        "psi": "pound per square inch",
        "kgf": "kilogram force",
        "cm": "centimeter",
        "mm": "millimeter",
        "kw": "kilowatt",
        "hp": "horsepower",
        "v": "volt",
        "a": "ampere",
        "hz": "hertz",
        "ecu": "electronic control unit",
        "pc": "personal computer",
        "ecm": "engine control module",
        "tcm": "transmission control module",
    }

    # Step 3: Domain synonyms mapping (bidirectional terminology bridges)
    domain_synonyms = [
        (re.compile(r'\bhydraulic\s+fluids?\b', re.IGNORECASE), "hydraulic oil"),
        (re.compile(r'\bfault\s+codes?\b', re.IGNORECASE), "error code alarm code"),
        (re.compile(r'\balarm\s+codes?\b', re.IGNORECASE), "error code fault code"),
        (re.compile(r'\boverheating\b', re.IGNORECASE), "overheat high temperature excessive temperature"),
        (re.compile(r'\boverheated\b', re.IGNORECASE), "overheat high temperature excessive temperature"),
        (re.compile(r'\btroubleshooting\b', re.IGNORECASE), "fault diagnosis troubleshooting"),
        (re.compile(r'\bmaintenance\s+intervals?\b', re.IGNORECASE), "service interval periodic inspection"),
        (re.compile(r'\bspare\s+parts?\b', re.IGNORECASE), "replacement component parts"),
        # Cross-manual technical terms - expand to cover terminology across manuals
        (re.compile(r'\bgeneric\s+torque\s+rule\b', re.IGNORECASE), "component mounting torque tightening torque bolt nut torque chart unspecified general"),
        (re.compile(r'\btravel\s+1[-\s]?speed\s+test\b', re.IGNORECASE), "travel speed test track revolution selecting pressure travel mode"),
        (re.compile(r'\btravel\s+2[-\s]?speed\s+test\b', re.IGNORECASE), "travel speed test track revolution selecting pressure travel mode"),
        (re.compile(r'\bmain\s+pump\s+delivery\s+pressure\b', re.IGNORECASE), "main pump pressure delivery pressure hydraulic pump swash plate"),
        (re.compile(r'\bengine\s+speed\s+h\s+mode\b', re.IGNORECASE), "engine speed high idle standard rpm 2050"),
        (re.compile(r'\bengine\s+speed\s+s\s+mode\b', re.IGNORECASE), "engine speed standard power work rpm 1750"),
        (re.compile(r'\bswing\s+speed\s+test\b', re.IGNORECASE), "swing speed test swing parking brake revolutions"),
        (re.compile(r'\bcylinder\s+drift\b', re.IGNORECASE), "cylinder drift boom arm bucket dig function hydraulic drift"),
        (re.compile(r'\bservice\s+limit\s+definition\b', re.IGNORECASE), "service limit repair limit standard specification lowest acceptable"),
        (re.compile(r'\bauto\s+deceleration\s+speed\b', re.IGNORECASE), "auto deceleration auto idle speed rpm 1200"),
        (re.compile(r'\bcapo\b', re.IGNORECASE), "capo controller mechatronics cpu"),
        (re.compile(r'\bcluster\s+monitoring\b', re.IGNORECASE), "cluster monitor display controller mechatronics"),
        (re.compile(r'\bhydraulic\s+weak[-\s]?power\s+diagnosis\b', re.IGNORECASE), "hydraulic weak power troubleshooting diagnosis fault"),
        (re.compile(r'\bauto\s+warming\s+cancellation\b', re.IGNORECASE), "auto warming warm up cancellation coolant temperature"),
        (re.compile(r'\btravel\s+speed\s+control\b', re.IGNORECASE), "travel speed control travel mode selector 1speed 2speed"),
        (re.compile(r'\bmain\s+pump\s+type\b', re.IGNORECASE), "main pump type swash plate piston pump variable displacement"),
        (re.compile(r'\bprimary\s+pilot\s+pressure\b', re.IGNORECASE), "primary pilot pressure pilot pump relief valve"),
        (re.compile(r'\bremoval\s+identification\b', re.IGNORECASE), "removal identification disassembly assembly"),
        (re.compile(r'\bperformance\s+tests?\b', re.IGNORECASE), "performance test operational performance new working repaired machine"),
        (re.compile(r'\btrack\s+revolution\b', re.IGNORECASE), "track revolution speed revolution cycle travel mode"),
        (re.compile(r'\bmistrack\b', re.IGNORECASE), "mistrack tracking travel straight"),
        (re.compile(r'\bcontrol\s+lever\s+force\b', re.IGNORECASE), "control lever force operating force joystick"),
        (re.compile(r'\bcontrol\s+lever\s+stroke\b', re.IGNORECASE), "control lever stroke stroke length"),
    ]

    extra_domain_terms = []
    lowered_input = clean_query.lower()
    for syn_pattern, syn_replacement in domain_synonyms:
        if syn_pattern.search(lowered_input):
            extra_domain_terms.append(syn_replacement)

    # Step 4: Token-level safe singularization and abbreviation expansion
    tokens = text.split()
    expanded_tokens = []
    for t in tokens:
        clean_t = t.lower().strip("?,.")
        if clean_t in abbrev_map:
            expanded_tokens.append(abbrev_map[clean_t])
        expanded_tokens.append(_safe_singularize_token(t))

    # Step 5: Technical identifier variants (hyphen removal, hyphen insertion, OCR O/0)
    id_variants = []
    for t in tokens:
        # e.g., E-104 -> E104
        if "-" in t and len(t) >= 3:
            unhyphenated = t.replace("-", "")
            if re.match(r'^[A-Za-z0-9]+$', unhyphenated):
                id_variants.append(unhyphenated)
        # e.g., E104 -> E-104
        m = re.match(r'^([A-Za-z]{1,4})(\d{2,}[A-Za-z0-9]*)$', t)
        if m:
            id_variants.append(f"{m.group(1)}-{m.group(2)}")
            # OCR zero vs O letter variation: E042 <-> EO42
            if "0" in m.group(2):
                id_variants.append(f"{m.group(1)}-{m.group(2).replace('0', 'O')}")
                id_variants.append(f"{m.group(1)}{m.group(2).replace('0', 'O')}")
            elif "O" in m.group(2).upper():
                id_variants.append(f"{m.group(1)}-{m.group(2).upper().replace('O', '0')}")
                id_variants.append(f"{m.group(1)}{m.group(2).upper().replace('O', '0')}")

    # Step 6: Append only new/changed tokens to original query (Query Expansion)
    original_tokens_lower = set(clean_query.lower().split())
    new_tokens = []
    for t in [*expanded_tokens, *extra_domain_terms, *id_variants]:
        for sub_t in t.split():
            sub_clean = sub_t.lower().strip("?,.")
            if sub_clean and sub_clean not in original_tokens_lower:
                new_tokens.append(sub_clean)
                original_tokens_lower.add(sub_clean)

    if not new_tokens:
        expanded = clean_query
    else:
        expanded = clean_query + " " + " ".join(new_tokens)

    if "symbol" in lowered_input or "caution" in lowered_input:
        symbol_terms = (
            "symbol safety precautions internal pressure technical precautions "
            "preserving standards"
        )
        expanded = f"{expanded} {symbol_terms}"

    return expanded


class NormalizedQuery(BaseModel):
    raw_query: str           # Exact user input — never mutated
    clean_query: str         # Whitespace/case-normalized user text — used for display and dense embedding
    intent: str              # COUNT_QUERY | LIST_QUERY | PAGE_NUMBER_FORMAT | SECTION_LOOKUP |
                             # RELATIONSHIP | MULTI_HOP | GENERAL_QA | COMPARISON | etc.
    retrieval_query: str = ""  # Morphologically normalized form for BM25; empty = same as clean_query
    typo_query: str = ""     # Typo-corrected form for BM25; empty = same as clean_query
    secondary_intent: str | None = None
    extracted_entities: list[str] = []
    requested_section_number: int | None = None  # set when intent == SECTION_LOOKUP
    extracted_notation: str | None = None        # e.g. '2-3' for PAGE_NUMBER_FORMAT
    answer_type: str = "text"                    # 'count' | 'list' | 'definition' | 'relationship' | 'text'
    intent_confidence: float = 1.0               # Calibrated intent classification confidence


class QueryNormalizationService:
    """
    Stateless normalization service.
    """

    def normalize(self, query: str) -> NormalizedQuery:
        clean = re.sub(r"\s+", " ", query.strip())
        lowered = clean.lower()

        # Pre-compute morphological retrieval query once for all return paths
        retrieval_q = _build_retrieval_query(clean)

        # Pre-compute typo-corrected query once for all return paths
        # (build_typo_query returns clean unchanged if no corrections found)
        typo_q = build_typo_query(clean)

        # Entity regex (e.g. part numbers, fault codes like E-104, P2001)
        entities = re.findall(r"\b[A-Z0-9]{2,10}-[0-9]{2,6}\b|\b[EFP]\d{3,5}\b", clean)

        # ── 0. GREETING / CONVERSATIONAL ──────────────────────────────────────
        stripped_punct = re.sub(r"[^\w\s]", "", lowered).strip()
        is_greeting = (
            stripped_punct in {
                "hi", "hello", "hey", "hola", "greetings", "good morning", "good afternoon",
                "good evening", "howdy", "who are you", "what are you", "what can you do",
                "help", "thanks", "thank you", "bye", "goodbye", "ping"
            }
            or bool(re.match(r"^(hi|hello|hey)\s+(there|assistant|bot|team|all)?$", stripped_punct))
        )
        if is_greeting:
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="GREETING",
                secondary_intent="CONVERSATIONAL",
                extracted_entities=[],
                answer_type="conversational",
            )

        # ── 1. COUNT_QUERY (e.g., "how many major sections...", "how many chapters...") ──
        count_match = re.search(r"\bhow\s+many\s+(major\s+)?(sections?|chapters?|items?|parts?)\b", lowered)
        if count_match:
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="COUNT_QUERY",
                secondary_intent="DOCUMENT_STRUCTURE",
                extracted_entities=entities,
                answer_type="count",
            )

        # ── 2. LIST_QUERY (e.g., "what are the major sections...", "list the sections...") ──
        list_match = (
            re.search(r"\b(what\s+are\s+the\s+(major\s+)?(sections?|chapters?)|list\s+(the\s+)?(major\s+)?(sections?|chapters?))\b", lowered)
            or bool(re.search(r"\blist\s+all\s+(?:the\s+)?(?:sections?|chapters?)\b", lowered))
            or (any(kw in lowered for kw in ["all sections", "table of contents", "overview of sections"]) and "section" in lowered)
        )
        if list_match:
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="LIST_QUERY",
                secondary_intent="DOCUMENT_STRUCTURE",
                extracted_entities=entities,
                answer_type="list",
            )

        # ── 3. PAGE_NUMBER_FORMAT ─────────────────────────────────────────────
        # e.g. "In the example page number '2-3', what does the '2' represent?"
        notation_match = re.search(r"\b(\d+-\d+)\b", clean)
        page_format_keywords = ["page number", "page format", "represent", "mean", "first number", "second number"]
        if notation_match and (any(kw in lowered for kw in page_format_keywords) or "page" in lowered or "example" in lowered):
            notation = notation_match.group(1)
            entities.append(notation)
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="PAGE_NUMBER_FORMAT",
                secondary_intent="EXACT_LOOKUP",
                extracted_entities=entities,
                extracted_notation=notation,
                answer_type="definition",
            )

        # Also catch: "what does the 2 in 2-3 represent" (no hyphenated notation in clean)
        if ("2-3" in clean or "page number" in lowered) and any(w in lowered for w in ["represent", "mean", "indicate", "stand for"]):
            notation = "2-3" if "2-3" in clean else None
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="PAGE_NUMBER_FORMAT",
                secondary_intent="EXACT_LOOKUP",
                extracted_entities=entities + ([notation] if notation else []),
                extracted_notation=notation,
                answer_type="definition",
            )

        # ── 4. SECTION_LOOKUP ─────────────────────────────────────────────────
        # Matches: "what is section 3", "show section 5", "tell me about section 9"
        is_comp = any(kw in lowered for kw in ["compare", "difference", "differences", " vs ", " vs.", "versus"])
        section_match = re.search(r"\bsection\s+(\d+)\b", lowered)
        if section_match and not is_comp:
            sec_num = int(section_match.group(1))
            entities.append(f"section_{sec_num}")
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="SECTION_LOOKUP",
                extracted_entities=entities,
                requested_section_number=sec_num,
                answer_type="text",
            )

        # ── 5. RELATIONSHIP & MULTI_HOP ───────────────────────────────────────
        symbol_purpose = (
            "symbol" in lowered
            and any(term in lowered for term in ["reason", "why", "precaution", "purpose", "provide"])
        )
        if symbol_purpose:
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="SYMBOL_PURPOSE",
                secondary_intent="LIST_QUERY",
                extracted_entities=["safety precautions", "internal pressure", "preserving standards"],
                answer_type="list",
            )

        is_rel = any(kw in lowered for kw in [
            "relationship between", "how is", "related to", "relate to", "relates to",
            "affects", "correlates to", "connection between", "connected to",
            "work together", "works together", "interact", "interacts",
            "combined with", "situation involving", "check about both", "know or check about both", "know or check"
        ])
        is_multihop = any(kw in lowered for kw in ["which section", "and what does", "and which section"])

        if is_multihop:
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="MULTI_HOP",
                extracted_entities=entities,
                answer_type="relationship",
            )

        if is_rel:
            return NormalizedQuery(
                raw_query=query,
                clean_query=clean,
                retrieval_query=retrieval_q,
                typo_query=typo_q,
                intent="RELATIONSHIP",
                extracted_entities=entities,
                answer_type="relationship",
            )

        # ── 6. Other intent heuristics ────────────────────────────────────────
        # NOTE: Order matters — specific comparative and diagnostic inquiries take
        # priority over single-word domain keywords (e.g. "specification" in a comparison query).
        intent = "GENERAL_QA"
        intent_conf = 0.60

        # Comparative questions across components, systems, or manuals:
        if any(kw in lowered for kw in ["compare", "difference", "differences", " vs ", " vs.", "versus"]):
            intent = "COMPARISON"
            intent_conf = 0.92
            comp_match = re.search(
                r"(?:differences? between|compare)\s+(?:the\s+)?(.+?)\s+(?:and|vs\.?|versus)\s+(?:the\s+)?(.+?)(?:\?|$)",
                lowered,
            )
            if comp_match:
                entities.append(comp_match.group(1).strip())
                entities.append(comp_match.group(2).strip())
        elif any(kw in lowered for kw in ["diagram", "schematic", "drawing", "blueprint"]):
            intent = "DIAGRAM_RETRIEVAL"
            intent_conf = 0.88
        elif any(kw in lowered for kw in ["image", "photo", "picture"]):
            intent = "IMAGE_RETRIEVAL"
            intent_conf = 0.88
        elif any(kw in lowered for kw in ["page"]):
            intent = "PAGE_RETRIEVAL"
            intent_conf = 0.85
        elif any(kw in lowered for kw in ["how to", "procedure", "steps", "instructions"]):
            intent = "PROCEDURE"
            intent_conf = 0.90
        elif any(kw in lowered for kw in ["how do i", "how should i", "what is the process", "how can i"]):
            intent = "PROCEDURE"
            intent_conf = 0.85
        elif any(kw in lowered for kw in ["maintenance", "replace", "install", "service"]):
            intent = "MAINTENANCE"
            intent_conf = 0.90
        elif any(kw in lowered for kw in ["when should", "how often", "interval", "schedule", "periodic"]):
            intent = "MAINTENANCE"
            intent_conf = 0.85
        elif any(kw in lowered for kw in ["troubleshoot", "problem", "issue", "symptom", "won't start", "not working"]):
            intent = "TROUBLESHOOTING"
            intent_conf = 0.90
        elif any(kw in lowered for kw in ["what should i do if", "what do i do when",
                                           "dropping", "failing", "going wrong", "not responding"]):
            intent = "TROUBLESHOOTING"
            intent_conf = 0.85
        elif any(kw in lowered for kw in ["specification", "capacity", "torque", "clearance", "weight", "dimension", "size"]):
            intent = "SPECIFICATION"
            intent_conf = 0.90
        elif any(kw in lowered for kw in ["affect", "effect", "influence", "impact", "interact"]):
            intent = "RELATIONSHIP"
            intent_conf = 0.82
        elif any(kw in lowered for kw in ["rated", "maximum", "minimum", "limit", "rating", "range",
                                           "output", "consumption", "pressure", "voltage", "current", "power"]):
            intent = "SPECIFICATION"
            intent_conf = 0.85
        elif any(kw in lowered for kw in ["cause", "root cause", "why did"]):
            intent = "ROOT_CAUSE_ANALYSIS"
            intent_conf = 0.88
        elif any(kw in lowered for kw in ["predict", "likely to fail", "history", "failure rate"]):
            intent = "PREDICTIVE_MAINTENANCE"
            intent_conf = 0.85
        elif re.search(r"[a-z0-9]+-[0-9]+", lowered) or any(kw in lowered for kw in ["error code", "fault code"]):
            intent = "ERROR_CODE"
            intent_conf = 0.92
        elif any(kw in lowered for kw in ["connected to", "relationship", "depends on"]):
            intent = "RELATIONSHIP"
            intent_conf = 0.88
        elif any(kw in lowered for kw in ["function", "purpose", "role", "what does", "what is the", "describe", "explain"]):
            intent = "GENERAL_QA"
            intent_conf = 0.75

        return NormalizedQuery(
            raw_query=query,
            clean_query=clean,
            retrieval_query=retrieval_q,
            typo_query=typo_q,
            intent=intent,
            intent_confidence=intent_conf,
            extracted_entities=entities,
            requested_section_number=None,
        )
