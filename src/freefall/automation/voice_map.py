"""Structured EN/TE/Tenglish voice-command mapping with bounded target context (M2.7).

Reuses `intent_router.detect_language()` — does NOT create a second language
detector. Returns clarification proposals whenever target identity or parameters
are ambiguous, missing, or stale rather than guessing.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from ..intent_router import LanguageTag, detect_language

_KNOWN_APP_NAMES: dict[str, str] = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "క్రోమ్": "Google Chrome",
    "safari": "Safari",
    "సఫారీ": "Safari",
    "finder": "Finder",
    "ఫైండర్": "Finder",
    "mail": "Mail",
    "notes": "Notes",
    "నోట్స్": "Notes",
    "calendar": "Calendar",
    "terminal": "Terminal",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "whatsapp": "WhatsApp",
    "వాట్సాప్": "WhatsApp",
}

_KNOWN_FOLDERS: dict[str, str] = {
    "downloads": "Downloads",
    "download": "Downloads",
    "documents": "Documents",
    "document": "Documents",
    "desktop": "Desktop",
    "డౌన్‌లోడ్స్": "Downloads",
    "డౌన్లోడ్స్": "Downloads",
    "డాక్యుమెంట్స్‌": "Documents",
    "డాక్యుమెంట్స్": "Documents",
    "డెస్క్‌టాప్": "Desktop",
}

_CREATE_FOLDER_EN_RE = re.compile(
    r"\b(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder\s+(?:called|named)\s+['\"]?(?P<name>[^'\".,?!]+?)['\"]?"
    r"(?=\s+(?:in|inside|under)\s+(?:my\s+)?(?:downloads|documents|desktop)\b|[.,?!]|$)",
    re.I,
)
_CREATE_FOLDER_TE_RE = re.compile(
    r"(?:(?:downloads|documents|desktop|డౌన్‌లోడ్స్|డౌన్లోడ్స్|డాక్యుమెంట్స్‌?|డెస్క్‌టాప్)\s+(?:folder\s+|ఫోల్డర్\s+)?(?:lo|లో)\s+)?"
    r"['\"]?(?P<name>[A-Za-z0-9 _\u0C00-\u0C7F\u200c\u200d-]{1,60}?)['\"]?\s+(?:ani|అనే|పేరుతో)\s+(?:folder|ఫోల్డర్)\s+"
    r"(?:create|క్రియేట్|తయారు)\s*(?:cheyyi|cheyi|చేయి|చేయండి)?",
    re.I,
)
_OPEN_APP_EN_RE = re.compile(r"^(?:hey\s+drop,?\s*)?(?:open|launch)\s+(?P<target>[A-Za-z ]{2,40})[.!?]*$", re.I)
_SWITCH_APP_EN_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?:switch\s+to|focus|bring\s+up|bring)\s+(?P<target>[A-Za-z ]{2,40}?)(?:\s+to\s+the\s+front)?[.!?]*$",
    re.I,
)
_SWITCH_APP_TE_TENGLISH_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?P<target>Google Chrome|Chrome|Safari|Finder|Notes|WhatsApp|క్రోమ్|సఫారీ|ఫైండర్|నోట్స్|వాట్సాప్)"
    r"[\u200c\u200d]*(?:\s*(?:కి|కు|ki|ni|ను)\s*)"
    r"(?:switch\s*(?:avvu|cheyyi|cheyi)?|మారి|మారు|front\s+ki\s+teesukura|ముందుకు\s*తీసుకురా)[.!?]*$",
    re.I,
)
_OPEN_APP_TE_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?P<target>Google Chrome|Chrome|Safari|Finder|Notes|WhatsApp|క్రోమ్|సఫారీ|ఫైండర్|నోట్స్|వాట్సాప్)\s+"
    r"(?:open|ఓపెన్|తెరువు)\s*(?:cheyyi|cheyi|చేయి|చేయండి)?[.!?]*$",
    re.I,
)

# Window targeting & geometry voice patterns (EN / TE / Tenglish)
_PREV_WINDOW_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?:(?:focus|open|switch\s+(?:back\s+)?to)\s+(?:my\s+|the\s+)?previous\s+(?:(?P<app>[A-Za-z ]{2,30}?)\s+)?window|"
    r"switch\s+back\s+to\s+the\s+window\s+i\s+was\s+using|"
    r"previous\s+(?:(?P<app_te>[A-Za-z ]{2,30}?)\s+)?window\s+(?:ki|కి)\s+(?:switch\s*(?:avvu|cheyyi)?|వెళ్లు|మారు))[.!?]*$",
    re.I,
)
_MINIMIZE_WINDOW_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?:minimize\s+(?:this\s+window|that\s+window|it|that)|"
    r"(?:ee|this|ఆ|ఈ)\s*(?:window|విండో)(?:ను)?\s*(?:minimize|మినిమైజ్)\s*(?:cheyyi|cheyi|చేయి|చేయండి)?)[.!?]*$",
    re.I,
)
_RESTORE_WINDOW_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?:restore\s+(?:this\s+window|that\s+window|it|that)|"
    r"(?:(?:ee|this|ఆ|ఈ)\s+)?(?:window|విండో)(?:ను)?\s*(?:మళ్లీ\s*తెరువు|restore\s*(?:cheyyi|cheyi)?|రీస్టోర్\s*(?:చేయి|చేయండి)?))[.!?]*$",
    re.I,
)
_MOVE_WINDOW_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?(?:move\s+(?:this\s+window|that\s+window|it|that)\s+(?:to\s+the\s+)?(?P<dir>left|right|center|centre)|"
    r"(?P<verb>center|centre|maximize)\s+(?:this\s+window|that\s+window|it|that)|"
    r"(?:ee|this)\s+window\s+(?:ni\s+)?(?P<dir_te>left|right|center)\s+(?:ki\s+)?move\s*(?:cheyyi|cheyi)?)[.!?]*$",
    re.I,
)
_RESIZE_WINDOW_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?resize\s+(?:this\s+window|that\s+window|it|that)"
    r"(?:\s+to\s+(?P<w>-?\d+)\s*(?:x|by|×)\s*(?P<h>-?\d+))?[.!?]*$",
    re.I,
)

_SHOW_FOLDER_RE = re.compile(
    r"\b(?:show|reveal|open)\s+(?:my\s+)?(?P<folder>downloads|documents|desktop)(?:\s+folder)?\b|"
    r"(?P<folder_te>downloads|documents|desktop|డౌన్‌లోడ్స్|డౌన్లోడ్స్|డాక్యుమెంట్స్‌?|డెస్క్‌టాప్)\s*(?:folder|ఫోల్డర్)?\s*(?:chupinchu|చూపించు)",
    re.I,
)
_FIND_PDF_RE = re.compile(
    r"\b(?:find|search|locate)\b.*\b(?P<ext>pdf|docx?|xlsx?|png|jpg)\b.*\b(?P<where>download(?:ed|s)?|documents?|desktop)?",
    re.I,
)
_ORGANIZE_RE = re.compile(
    r"(?:organize|sort|clean up)\s+(?:my\s+)?(?P<folder>downloads|documents|desktop)\s*(?:folder)?|"
    r"(?P<folder_te>downloads|documents|desktop|డౌన్‌లోడ్స్|డౌన్లోడ్స్|డాక్యుమెంట్స్‌?|డెస్క్‌టాప్)\s*(?:folder|ఫోల్డర్)\s*(?:organize|ఆర్గనైజ్)\s*(?:cheyyi|cheyi|చేయి|చేయండి)?",
    re.I,
)
_AMBIGUOUS_RENAME_RE = re.compile(
    r"\b(?:rename\s+(?:this|that|it|the)\s+(?:document|file|folder)|(?:ee|ఈ)\s*(?:file|document|ఫైల్)\s*(?:rename|పేరు\s*మార్చు))",
    re.I,
)
_AMBIGUOUS_MOVE_RE = re.compile(
    r"\b(?:move\s+(?:these|those|this|that|the\s+selected)\s+(?:files?|documents?|items?)|(?:ee|ఈ)\s*(?:files|ఫైల్స్)\s*(?:move|మార్చు))",
    re.I,
)

# Context-aware follow-up patterns
_FOLLOWUP_MOVE_RE = re.compile(r"^(?:hey\s+drop,?\s*)?move\s+(?:it|that|this)\s+there[.!?]*$", re.I)
_FOLLOWUP_OPEN_FOLDER_RE = re.compile(r"^(?:hey\s+drop,?\s*)?(?:open|show)\s+(?:that|this)\s+folder[.!?]*$", re.I)
_FOLLOWUP_RENAME_RE = re.compile(
    r"^(?:hey\s+drop,?\s*)?rename\s+(?:it|that|this)\s+to\s+['\"]?(?P<new_name>[^'\".,?!]{1,80})['\"]?[.!?]*$",
    re.I,
)
_FOLLOWUP_OTHER_PDF_RE = re.compile(r"^(?:hey\s+drop,?\s*)?(?:show|open)\s+(?:me\s+)?the\s+other\s+pdf[.!?]*$", re.I)
_KNOWN_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "యూట్యూబ్": "https://www.youtube.com",
    "google": "https://www.google.com",
    "గూగుల్": "https://www.google.com",
    "github": "https://github.com",
    "wikipedia": "https://www.wikipedia.org",
}
_OPEN_SITE_SEARCH_EN_RE = re.compile(
    r"^(?:hey\s+drop,?\s*|drop,?\s*)?(?:open|go\s+to)\s+(?P<site>youtube|google|github|wikipedia)\s+"
    r"(?:and|then)\s+(?:search\s+(?:for\s+)?|find\s+)(?P<query>[^.!?]{1,120})[.!?]*$",
    re.I,
)
_TE_AUX_ALT = (
    r"(?:cheyyi|cheyi|cheyandi|cheyyandi|cheyu|chesey|cheseyyi|chesei|cheya|chey|"
    r"pettu|pettandi|chupinchu|chupinchandi|kottu|kottandi|"
    r"చేయి|చెయ్యి|చేయండి|చెయ్యండి|చేయు|చేయ్|చేయ|చెయ్యా|చెయ్య|చేసి|చేయవా|చేయాలా|చెయ్|"
    r"పెట్టు|పెట్టండి|చూపించు|చూపించండి|కొట్టు|కొట్టండి)"
)
_TE_SEARCH_VERB_ALT = r"(?:వెతుకు|వెతకండి|వెతుకండి|శోధించు|శోధించండి|సోధించు|సోధించండి|ఫైండ్)"
_TE_SITE_ALT = r"(?:youtube|you\s+tube|యూట్యూబ్|యుట్యూబ్|యూట్యుబ్|యూట్యూబు|యుట్యూబు)"
_TE_SITE_SUFFIX_ALT = r"(?:లోనే|లోకి|లోకీ|లో|లొ|పై|మీద|నుండి|నుంచి|ని|ను|lo)"
_OPEN_SITE_SEARCH_TE_RE = re.compile(
    r"^(?:hey\s+drop,?\s*|drop,?\s*)?(?P<site>youtube|you\s+tube|google|github|wikipedia|"
    r"యూట్యూబ్|యుట్యూబ్|యూట్యుబ్|యూట్యూబు|యుట్యూబు|గూగుల్)"
    rf"[\u200b\u200c\u200d\ufeff]*(?:\s*(?:{_TE_SITE_SUFFIX_ALT}|ఓపెన్\s*చేసి|open\s*chesi),?\s+)"
    rf"(?P<query>.{{1,120}}?)\s*(?:కోసం\s*(?:(?:{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s*{_TE_AUX_ALT})?)|"
    rf"(?:గురించి|కోసం|gurinchi|kosam)?\s*(?:వీడియోలు|వీడియోస్|videos)\s*(?:చూపించు|చూపించండి|chupinchu|chupinchandi)|"
    rf"(?:(?:{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s*{_TE_AUX_ALT})?)|"
    rf"(?:gurinchi|kosam)\s+(?:search|vethuku|vetuku|find)(?:\s*{_TE_AUX_ALT})?|"
    rf"(?:search|vethuku|vetuku|find)(?:\s*{_TE_AUX_ALT})?)(?:\s+please)?[.!।;]*$",
    re.I,
)

# Canonical browser-hint map aligned with `automation.tools.browser.SUPPORTED_BROWSERS`.
_SUPPORTED_BROWSER_HINTS: dict[str, str] = {
    "brave": "com.brave.browser",
    "brave browser": "com.brave.browser",
    "బ్రేవ్": "com.brave.browser",
    "chrome": "com.google.chrome",
    "google chrome": "com.google.chrome",
    "క్రోమ్": "com.google.chrome",
    "safari": "com.apple.safari",
    "సఫారీ": "com.apple.safari",
    "arc": "company.thebrowser.browser",
    "ఆర్క్": "company.thebrowser.browser",
    "firefox": "org.mozilla.firefox",
    "ఫైర్‌ఫాక్స్": "org.mozilla.firefox",
    "ఫైర్ఫాక్స్": "org.mozilla.firefox",
    "edge": "com.microsoft.edgemac",
    "microsoft edge": "com.microsoft.edgemac",
    "ఎడ్జ్": "com.microsoft.edgemac",
}
_UNSUPPORTED_BROWSER_HINTS: frozenset[str] = frozenset({"opera", "vivaldi", "zen", "chromium", "tor", "duckduckgo"})
_ALL_BROWSER_HINT_ALT = "|".join(
    sorted(
        (re.escape(k) for k in (*_SUPPORTED_BROWSER_HINTS.keys(), *_UNSUPPORTED_BROWSER_HINTS)),
        key=len,
        reverse=True,
    )
)
_YT_SITE_RE = re.compile(r"(?:you\s*tube|యూట్యూబ్|యుట్యూబ్|యూట్యుబ్|యూట్యూబు|యుట్యూబు)", re.I)
_YT_GREETING_RE = re.compile(r"^\s*(?:(?:hey|hi|hello)\s+)?(?:drop|డ్రాప్)[, ]+", re.I)
_YT_POLITE_RE = re.compile(r"^\s*(?:please|pls|kindly|దయచేసి)\s+", re.I)
_DISCOURSE_PREFIX_RE = re.compile(
    r"^\s*(?:now|then|also|next|okay|ok|actually|so|ippudu|ipudu|tarvata|taruvatha|ఇప్పుడు|తర్వాత)[, ]+\s*",
    re.I,
)
_POLITE_REQUEST_RE = re.compile(
    r"^\s*(?:can|could|would|will)\s+you\s+(?:please\s+|pls\s+|kindly\s+)?",
    re.I,
)


def _strip_search_framing(raw: str) -> tuple[str, bool]:
    """Strip greeting, discourse lead-ins, and polite prefixes; allow trailing `?` only for polite requests."""
    work = _YT_GREETING_RE.sub("", raw or "").strip()
    work = _YT_POLITE_RE.sub("", work).strip()
    work = _DISCOURSE_PREFIX_RE.sub("", work).strip()
    allow_q = False
    m = _POLITE_REQUEST_RE.match(work)
    if m:
        rem = work[m.end() :].strip()
        if rem and not _YT_INFO_QUESTION_RE.search(rem):
            work = rem
            allow_q = True
    work = _YT_POLITE_RE.sub("", work).strip()
    return work, allow_q
_YT_LEADING_BROWSER_RE = re.compile(
    rf"^(?:(?:open|launch|use|in|on)\s+(?P<en>{_ALL_BROWSER_HINT_ALT})(?:\s+(?:and|open\s+chesi))?|"
    rf"(?P<te>{_ALL_BROWSER_HINT_ALT})[\u200c\u200d]*\s*(?:లో|lo|open\s*chesi|ఓపెన్\s*చేసి)(?:\s+open\s*chesi|\s+ఓపెన్\s*చేసి)?)\s+",
    re.I,
)
_YT_TRAILING_BROWSER_RE = re.compile(
    rf"\s+(?:in|using)\s+(?P<browser>{_ALL_BROWSER_HINT_ALT})[.!।;]*$",
    re.I,
)
_YT_INFO_QUESTION_RE = re.compile(
    r"(?:^\s*(?:what(?:'s|\s+is|\s+are)|why|how(?:\s+(?:do|does|can|to|is))?|when|where|who|which|"
    r"explain|describe|tell\s+me\s+(?:about|how|what)|does|is|are|can\s+you\s+(?:explain|tell)|"
    r"should\s+i)\b|"
    r"(?:ante\s+enti|ante\s+emiti|gurinchi\s+(?:cheppu|cheppandi|explain)|"
    r"ela\s+(?:work|pani)|అంటే\s*(?:ఏంటి|ఏమిటి)|గురించి\s*(?:చెప్పు|చెప్పండి|వివరించు)|ఎలా\s*పనిచేస్తుంది)|"
    r"\b(?:search|వెతుకు|వెతకడం|సెర్చ్)\s+(?:ela|ఎలా)\s+(?:cheyyali|cheyali|చేయాలి)|"
    r"\b(?:ela|ఎలా)\s+(?:search|వెతుకు|వెతకాలి|సెర్చ్\s*చేయాలి))",
    re.I,
)
_YT_STATUS_OR_CONTROL_RE = re.compile(
    r"(?:\b(?:status|progress|cancel|stop|pause|resume|abort|kill|continue|history|settings)\b|"
    r"ప్రోగ్రెస్|స్థితి|స్టేటస్|పురోగతి|ఆపు|రద్దు|క్యాన్సిల్|పాజ్|కొనసాగించు)",
    re.I,
)
_YT_SEARCH_EN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Search YouTube for <query>", "Search on YouTube for <query>", "Search in YouTube for <query>"
    re.compile(r"^(?:search|look\s+up)\s+(?:(?:on|in|using)\s+)?youtube\s+(?:for|about)\s+(?P<query>.+)$", re.I),
    # "Search for <query> on/in/using YouTube", "Find <query> on YouTube", "Look up <query> on YouTube"
    re.compile(r"^(?:search(?:\s+for|\s+about)?|find|look\s+up)\s+(?P<query>.+?)\s+(?:on|in|using)\s+youtube[.!।;?]*$", re.I),
    # "Find/Show me (some) YouTube videos about/on/for <query>"
    re.compile(
        r"^(?:find|show(?:\s+me)?|look\s+up)\s+(?:some\s+|any\s+)?youtube\s+videos?\s+(?:about|on|for)\s+(?P<query>.+)$",
        re.I,
    ),
    # "Open/Go to YouTube and search for <query>"
    re.compile(
        r"^(?:open|go\s+to|visit)\s+youtube\s+(?:and|then)\s+(?:search(?:\s+for|\s+about)?|find|look\s+up)\s+(?P<query>.+)$",
        re.I,
    ),
    # "Search YouTubeలో/lo <query>" (mixed EN+TE verb-first site-suffix phrasing)
    re.compile(rf"^(?:search|find|look\s+up)\s+youtube\s+(?:{_TE_SITE_SUFFIX_ALT})\s+(?P<query>.+)$", re.I),
    # "YouTube search (for)? <query>"
    re.compile(r"^youtube\s+search(?:\s+for|\s+about)?\s+(?P<query>.+)$", re.I),
)
_YT_SEARCH_TE_QUERY_FIRST_RE = re.compile(
    r"^(?P<query>.{1,160}?)\s*(?:గురించి|కోసం|అని|ని|ను|gurinchi|kosam|ani|ni)?\s*"
    rf"{_TE_SITE_ALT}[\u200b\u200c\u200d\ufeff]*\s*(?:{_TE_SITE_SUFFIX_ALT})?,?\s*"
    rf"(?:కోసం\s*|గురించి\s*)?(?:(?:వీడియోలు|వీడియోస్|videos)\s*(?:చూపించు|చూపించండి|chupinchu|chupinchandi)|"
    rf"(?:{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s*{_TE_AUX_ALT})?|"
    rf"(?:search|vethuku|vetuku|find)(?:\s*{_TE_AUX_ALT})?)(?:\s+please)?[.!।;?]*$",
    re.I,
)
_YT_AMBIGUOUS_EXPLICIT_EN_RE = re.compile(
    r"^(?:(?:open|go\s+to|visit)\s+you\s*tube\s+(?:and|then)\s+(?:search|find)(?:\s+(?:for|about))?|"
    r"(?:search|look\s+up)\s+(?:(?:on|in|using)\s+)?you\s*tube(?:\s+(?:for|about))?|"
    r"you\s*tube\s+search(?:\s+for)?|"
    r"(?:search|find|look\s+up)(?:\s+for)?\s+(?:on|in|using)\s+you\s*tube)(?:\s+please)?[.!।;]*$",
    re.I,
)
_YT_AMBIGUOUS_TE_RE = re.compile(
    rf"^{_TE_SITE_ALT}[\u200b\u200c\u200d\ufeff]*\s*(?:{_TE_SITE_SUFFIX_ALT}|ఓపెన్\s*చేసి|open\s*chesi)?,?\s*"
    rf"(?:కోసం\s*)?(?:(?:{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s*{_TE_AUX_ALT})?|"
    rf"(?:search|vethuku|vetuku|find)(?:\s*{_TE_AUX_ALT})?)(?:\s+please)?[.!।;]*$",
    re.I,
)
_YT_SITE_TOKENS: frozenset[str] = frozenset(
    {"youtube", "యూట్యూబ్", "యుట్యూబ్", "యూట్యుబ్", "యూట్యూబు", "యుట్యూబు"}
)
_YT_SEARCH_VERB_TOKENS: frozenset[str] = frozenset(
    {
        "search",
        "find",
        "look",
        "lookup",
        "vethuku",
        "vetuku",
        "వెతుకు",
        "వెతకండి",
        "వెతుకండి",
        "శోధించు",
        "శోధించండి",
        "సోధించు",
        "సోధించండి",
        "సెర్చ్",
        "ఫైండ్",
    }
)
_YT_AUX_TOKENS: frozenset[str] = frozenset(
    {
        "cheyyi",
        "cheyi",
        "cheyandi",
        "cheyyandi",
        "cheyu",
        "chesey",
        "cheseyyi",
        "chesei",
        "cheya",
        "chey",
        "chesi",
        "cheyava",
        "చేయి",
        "చెయ్యి",
        "చేయండి",
        "చెయ్యండి",
        "చేయు",
        "చేయ్",
        "చేయ",
        "చెయ్యా",
        "చెయ్య",
        "చెయ్",
        "చేసి",
        "చేయవా",
        "చేయాలా",
        "కొట్టు",
        "కొట్టండి",
        "kottu",
        "kottandi",
        "పెట్టు",
        "పెట్టండి",
        "pettu",
        "pettandi",
        "చూపించు",
        "చూపించండి",
        "chupinchu",
        "chupinchandi",
    }
)
_YT_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "lo",
        "లో",
        "లొ",
        "లోనే",
        "లోకి",
        "లోకీ",
        "పై",
        "మీద",
        "నుండి",
        "నుంచి",
        "on",
        "in",
        "at",
        "using",
        "for",
        "about",
        "up",
        "and",
        "then",
        "to",
        "go",
        "open",
        "launch",
        "visit",
        "ఓపెన్",
        "తెరువు",
        "తెరవండి",
        "కోసం",
        "గురించి",
        "kosam",
        "gurinchi",
        "ani",
        "అని",
        "ni",
        "ని",
        "ను",
        "please",
        "pls",
        "kindly",
        "plz",
        "దయచేసి",
        "me",
        "can",
        "could",
        "you",
        "ok",
        "okay",
        "sare",
        "సరే",
        "hey",
        "hi",
        "drop",
        "డ్రాప్",
        "bro",
        "anna",
        "boss",
    }
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_ZERO_WIDTH_INVISIBLE_RE = re.compile(r"[\u200b\ufeff]")
# Use Unicode-safe delimiter lookahead instead of `\b`: Telugu vowel signs such as `ో` (U+0C4B, Mc)
# are non-word characters in Python `re`, so `\b` fails to match at end-of-word or before spaces.
_GLUED_YT_LO_RE = re.compile(
    rf"({_TE_SITE_ALT})[\u200b\u200c\u200d\ufeff]*({_TE_SITE_SUFFIX_ALT})(?=\s|$|[.!।,;:?!…])",
    re.I,
)
# Conservatively split only known search-verb + Telugu-auxiliary compounds joined via ZWNJ/ZWJ or no space.
_TE_COMPOUND_VERB_RE = re.compile(
    rf"(సెర్చ్|{_TE_SEARCH_VERB_ALT}|search|vethuku|vetuku|find)"
    rf"[\u200b\u200c\u200d\ufeff]*"
    rf"({_TE_AUX_ALT})(?=\s|$|[.!।,;:?!…])",
    re.I,
)
_PUNCT_SPLIT_RE = re.compile(r"[,.;:!।…\-—/()\[\]'\"“”‘’]+")


def _normalize_yt_compounds(text: str) -> str:
    """Split glued YouTube site suffixes and search+auxiliary compounds without altering query ZWNJ/ZWJ."""
    out = unicodedata.normalize("NFC", text or "")
    out = _ZERO_WIDTH_INVISIBLE_RE.sub("", out)
    out = _GLUED_YT_LO_RE.sub(r"\1 \2", out)
    out = _TE_COMPOUND_VERB_RE.sub(r"\1 \2", out)
    return out
_YT_VAGUE_QUERIES: frozenset[str] = frozenset(
    {
        # English
        "it",
        "that",
        "this",
        "something",
        "anything",
        "stuff",
        "video",
        "videos",
        "things",
        "any",
        "some",
        "random",
        "whatever",
        "one",
        "a",
        "an",
        # Telugu script
        "ఏదో",
        "ఏదైనా",
        "ఏదైన",
        "ఒక",
        "ఒకటి",
        "అది",
        "ఇది",
        "వీడియో",
        "వీడియోలు",
        # Tenglish & common phonetic ASR variants (closed list; no fuzzy discard)
        "adi",
        "idi",
        "edo",
        "edho",
        "edaina",
        "edina",
        "edainaa",
        "ediya",
        "ediyna",
        "edhi",
        "edi",
        "oka",
        "okati",
    }
)
_YT_VAGUE_CONNECTORS: frozenset[str] = frozenset({"about", "on", "for", "of", "gurinchi", "kosam", "గురించి", "కోసం"})
_LEADING_VAGUE_TOPIC_RE = re.compile(
    r"^(?:(?:any|some|random|one|a|oka|okati|edaina|edina|edainaa|ediya|ediyna|edho|edo|ఏదైనా|ఏదైన|ఏదో|ఒక)\s+)?"
    r"(?:video|videos|వీడియో|వీడియోలు)\s+"
    r"(?:about|on|for|of|gurinchi|kosam|గురించి|కోసం)\s+(?P<topic>.+)$",
    re.I,
)
_YT_SEARCH_TRAILING_SITE_RE = re.compile(
    rf"^(?P<query>.{{1,160}}?)\s+(?:search|find|vethuku|vetuku|{_TE_SEARCH_VERB_ALT}|సెర్చ్)"
    rf"(?:\s+{_TE_AUX_ALT})?(?:\s+please)?\s+"
    rf"{_TE_SITE_ALT}[\u200b\u200c\u200d\ufeff]*\s*(?:{_TE_SITE_SUFFIX_ALT})?(?:\s+please)?[.!।;?]*$",
    re.I,
)
_OPEN_URL_EN_RE = re.compile(
    r"^(?:hey\s+drop,?\s*|drop,?\s*)?(?:open|go\s+to|navigate\s+to|visit)\s+"
    r"(?P<target>(?:https?|javascript|data|file|mailto)://\S+|(?:javascript|data|file|mailto):\S+|youtube|google|github|wikipedia)"
    r"(?:\s+in\s+(?P<browser>chrome|google chrome|safari|brave|arc|firefox|edge))?[.!?]*$",
    re.I,
)
_INSPECT_PAGE_RE = re.compile(
    r"^(?:hey\s+drop,?\s*|drop,?\s*)?(?:inspect\s+(?:this|the)\s+(?:web\s*)?page|read\s+(?:this|the)\s+page|"
    r"(?:ee|ఈ)\s*(?:page|పేజీ)(?:ను)?\s*(?:inspect|ఇన్‌స్పెక్ట్)\s*(?:cheyyi|cheyi|చేయి|చేయండి)?)[.!?]*$",
    re.I,
)
_DISCOVER_BROWSERS_RE = re.compile(
    r"^(?:hey\s+drop,?\s*|drop,?\s*)?(?:list|show|what)\s+(?:open\s+)?browsers?(?:\s+are\s+open)?|"
    r"(?:open\s+browsers|బ్రౌజర్లు)\s*(?:list\s*cheyyi|చూపించు)[.!?]*$",
    re.I,
)
_COMPOUND_AND_RE = re.compile(r"\s+\band\s+(?:then\s+)?", re.I)


@dataclass(frozen=True)
class WindowRef:
    """Bounded, non-sensitive window reference for follow-up context (no AX handles or titles)."""

    window_id: str
    bundle_id: str = ""
    app_name: str = ""
    process_key: str = ""
    surface_category: str = "unknown"
    recorded_at: float = 0.0


@dataclass
class VoiceContext:
    """In-memory bounded per-session target memory for unambiguous follow-up resolution."""

    last_app: str = ""
    last_folder: str = ""
    last_created_folder: str = ""
    last_file: str = ""
    last_search_results: tuple[str, ...] = ()
    current_window: WindowRef | None = None
    previous_window: WindowRef | None = None
    recent_windows: list[WindowRef] = field(default_factory=list)
    max_history: int = 8
    ttl_s: float = 600.0
    clock: Callable[[], float] = time.monotonic

    def _purge_expired(self, now: float | None = None) -> float:
        ts = self.clock() if now is None else now
        cutoff = ts - self.ttl_s
        self.recent_windows = [w for w in self.recent_windows if w.recorded_at >= cutoff][-self.max_history :]
        if self.current_window is not None and self.current_window.recorded_at < cutoff:
            self.current_window = None
        if self.previous_window is not None and self.previous_window.recorded_at < cutoff:
            self.previous_window = None
        return ts

    def record_window_ref(
        self,
        window_id: str,
        *,
        bundle_id: str = "",
        app_name: str = "",
        process_key: str = "",
        surface_category: str = "standard_window",
        now: float | None = None,
    ) -> None:
        if not window_id.strip():
            return
        ts = self._purge_expired(now)
        ref = WindowRef(
            window_id=window_id.strip(),
            bundle_id=bundle_id.strip(),
            app_name=app_name.strip(),
            process_key=process_key.strip(),
            surface_category=surface_category,
            recorded_at=ts,
        )
        if self.current_window is not None and self.current_window.window_id != ref.window_id:
            self.previous_window = self.current_window
        self.current_window = ref
        if app_name:
            self.last_app = app_name
        self.recent_windows = [w for w in self.recent_windows if w.window_id != ref.window_id]
        self.recent_windows.append(ref)
        if len(self.recent_windows) > self.max_history:
            self.recent_windows = self.recent_windows[-self.max_history :]

    def resolve_current_window(self, *, now: float | None = None) -> tuple[WindowRef | None, str]:
        self._purge_expired(now)
        if self.current_window is None:
            return None, "missing_window_context"
        return self.current_window, ""

    def resolve_previous_window(
        self,
        *,
        app_name: str = "",
        now: float | None = None,
    ) -> tuple[WindowRef | None, str]:
        self._purge_expired(now)
        if not app_name:
            if self.previous_window is not None:
                return self.previous_window, ""
            return None, "missing_previous_window_context"
        want = app_name.strip().lower()
        cur_id = self.current_window.window_id if self.current_window else ""
        matches = [
            w for w in reversed(self.recent_windows) if w.window_id != cur_id and w.app_name.strip().lower() == want
        ]
        if not matches:
            return None, "missing_previous_window_context"
        return matches[0], ""

    def record_proposal(self, proposal: VoiceCommandProposal) -> None:
        if not proposal.matched or proposal.clarification_needed:
            return
        args = proposal.arguments
        if proposal.tool_id in ("app.launch", "app.activate"):
            self.last_app = str(args.get("display_name") or args.get("bundle_id") or "")
        elif proposal.tool_id in ("window.focus", "window.minimize", "window.restore", "window.move", "window.resize"):
            wid = str(args.get("window_id") or "")
            if wid:
                self.record_window_ref(
                    wid,
                    bundle_id=str(args.get("bundle_id") or ""),
                    app_name=str(args.get("display_name") or self.last_app),
                )
        elif proposal.tool_id == "fs.reveal":
            self.last_folder = str(args.get("path") or "")
        elif proposal.tool_id == "fs.create_folder":
            parent = str(args.get("parent") or "")
            name = str(args.get("name") or "")
            if parent and name:
                self.last_created_folder = str(Path(parent) / name)
                self.last_folder = self.last_created_folder
        elif proposal.tool_id == "fs.organize":
            self.last_folder = str(args.get("source_dir") or "")


@dataclass(frozen=True)
class VoiceCommandProposal:
    matched: bool
    language: LanguageTag
    tool_id: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    clarification_needed: bool = False
    clarification_question: str = ""
    ambiguous_reason: str = ""
    steps: tuple[VoiceCommandProposal, ...] = ()
    target: dict[str, Any] | None = None
    geometry_op: str = ""
    lifecycle_stage: str = "proposal"


def _clarify(lang: LanguageTag, reason: str, en: str, te: str, mixed: str) -> VoiceCommandProposal:
    q = te if lang == "te" else mixed if lang == "mixed" else en
    return VoiceCommandProposal(
        matched=True,
        language=lang,
        clarification_needed=True,
        clarification_question=q,
        ambiguous_reason=reason,
        lifecycle_stage="clarification_required",
    )


def _find_parent_folder(text: str) -> str:
    low = text.lower()
    for key, canonical in _KNOWN_FOLDERS.items():
        if key in low:
            return canonical
    return ""


def _app_target_dict(app_name: str) -> dict[str, Any]:
    return {
        "target_kind": "window",
        "window_id": "",
        "app": {"bundle_id": "", "display_name": app_name, "pid": None, "process_key": ""},
        "ax_role": "AXWindow",
        "ax_subrole": "AXStandardWindow",
        "surface_category": "standard_window",
        "surface_subtype": "",
        "prefer_focused": False,
    }


def _window_ref_target_dict(ref: WindowRef) -> dict[str, Any]:
    return {
        "target_kind": "window",
        "window_id": ref.window_id,
        "app": {
            "bundle_id": ref.bundle_id,
            "display_name": ref.app_name,
            "pid": None,
            "process_key": ref.process_key,
        },
        "ax_role": "",
        "ax_subrole": "",
        "surface_category": ref.surface_category,
        "surface_subtype": "",
        "prefer_focused": False,
    }


def _map_single(
    clean: str,
    *,
    lang: LanguageTag,
    dirs: dict[str, Path],
    context: VoiceContext | None,
) -> VoiceCommandProposal:
    # 0. Window targeting & geometry follow-ups (never guess missing/stale targets!).
    m = _PREV_WINDOW_RE.match(clean)
    if m:
        raw_app = (m.group("app") or m.group("app_te") or "").strip().lower()
        canonical_app = _KNOWN_APP_NAMES.get(raw_app, "") if raw_app else ""
        if raw_app and not canonical_app:
            return _clarify(
                lang,
                "unknown_application",
                f"Which application window do you mean by '{raw_app}'?",
                f"'{raw_app}' అంటే ఏ యాప్ విండో గురించి అడుగుతున్నారు?",
                f"'{raw_app}' ante ae app window gurinchi adugutunnaru?",
            )
        ref, err = (
            context.resolve_previous_window(app_name=canonical_app)
            if context
            else (None, "missing_previous_window_context")
        )
        if ref is None:
            label = f"previous {canonical_app} window" if canonical_app else "previous window"
            return _clarify(
                lang,
                err,
                f"I don't have a recent {label} in context. Which window do you mean?",
                f"నా దగ్గర ఇటీవలి {label} లేదు. మీరు ఏ విండోను సూచిస్తున్నారు?",
                f"Naa daggara recent {label} ledu. Meeru ae window gurinchi cheptunnaru?",
            )
        args: dict[str, Any] = {"window_id": ref.window_id}
        if ref.bundle_id:
            args["bundle_id"] = ref.bundle_id
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="window.focus",
            arguments=args,
            target=_window_ref_target_dict(ref),
        )

    if _MINIMIZE_WINDOW_RE.match(clean):
        ref, err = context.resolve_current_window() if context else (None, "missing_window_context")
        if ref is None:
            return _clarify(
                lang,
                err,
                "Which window should I minimize?",
                "ఏ విండోను మినిమైజ్ చేయాలి?",
                "Ae window minimize cheyyali?",
            )
        args = {"window_id": ref.window_id}
        if ref.bundle_id:
            args["bundle_id"] = ref.bundle_id
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="window.minimize",
            arguments=args,
            target=_window_ref_target_dict(ref),
        )

    if _RESTORE_WINDOW_RE.match(clean):
        ref, err = context.resolve_current_window() if context else (None, "missing_window_context")
        if ref is None:
            return _clarify(
                lang,
                err,
                "Which minimized window should I restore?",
                "ఏ విండోను మళ్లీ తెరవాలి?",
                "Ae window restore cheyyali?",
            )
        args = {"window_id": ref.window_id}
        if ref.bundle_id:
            args["bundle_id"] = ref.bundle_id
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="window.restore",
            arguments=args,
            target=_window_ref_target_dict(ref),
        )

    m = _MOVE_WINDOW_RE.match(clean)
    if m:
        raw_dir = (m.group("dir") or m.group("verb") or m.group("dir_te") or "").lower()
        gop = (
            "move_left"
            if raw_dir == "left"
            else "move_right"
            if raw_dir == "right"
            else "maximize"
            if raw_dir == "maximize"
            else "center"
        )
        ref, err = context.resolve_current_window() if context else (None, "missing_window_context")
        if ref is None:
            return _clarify(
                lang,
                err,
                "Which window should I move?",
                "ఏ విండోను move చేయాలి?",
                "Ae window move cheyyali?",
            )
        args = {"window_id": ref.window_id}
        if ref.bundle_id:
            args["bundle_id"] = ref.bundle_id
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="window.move",
            arguments=args,
            target=_window_ref_target_dict(ref),
            geometry_op=gop,
        )

    m = _RESIZE_WINDOW_RE.match(clean)
    if m:
        rw, rh = m.group("w"), m.group("h")
        if rw is None or rh is None:
            return _clarify(
                lang,
                "missing_dimensions",
                "What width and height would you like for that window?",
                "ఆ విండోకు ఎంత width మరియు height కావాలి?",
                "Aa window ki entha width mariyu height kavali?",
            )
        ref, err = context.resolve_current_window() if context else (None, "missing_window_context")
        if ref is None:
            return _clarify(
                lang,
                err,
                "Which window should I resize?",
                "ఏ విండో size మార్చాలి?",
                "Ae window resize cheyyali?",
            )
        args = {"window_id": ref.window_id, "width": int(rw), "height": int(rh)}
        if ref.bundle_id:
            args["bundle_id"] = ref.bundle_id
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="window.resize",
            arguments=args,
            target=_window_ref_target_dict(ref),
            geometry_op="resize",
        )

    # 1. Context-aware file/folder follow-ups (resolve ONLY when unambiguous!).
    if _FOLLOWUP_MOVE_RE.match(clean):
        if context and context.last_file and context.last_folder:
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="fs.move",
                arguments={"source": context.last_file, "destination_dir": context.last_folder},
            )
        return _clarify(
            lang,
            "missing_move_context",
            "Which exact file and destination folder do you mean?",
            "ఏ exact ఫైల్ మరియు ఏ ఫోల్డర్‌ని సూచిస్తున్నారు?",
            "Ae exact file mariyu ae folder gurinchi cheptunnaru?",
        )
    if _FOLLOWUP_OPEN_FOLDER_RE.match(clean):
        folder = (context.last_created_folder or context.last_folder) if context else ""
        if folder:
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="fs.reveal",
                arguments={"path": folder},
            )
        return _clarify(
            lang,
            "missing_folder_context",
            "Which folder would you like me to open?",
            "ఏ ఫోల్డర్ ఓపెన్ చేయాలి?",
            "Ae folder open cheyyali?",
        )
    m = _FOLLOWUP_RENAME_RE.match(clean)
    if m:
        raw_new = m.group("new_name").strip(" .!?")
        if context and context.last_file:
            src = Path(context.last_file)
            new_name = raw_new if Path(raw_new).suffix or not src.suffix else raw_new + src.suffix
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="fs.rename",
                arguments={"path": context.last_file, "new_name": new_name},
            )
        return _clarify(
            lang,
            "missing_rename_context",
            f"Which file should I rename to '{raw_new}'?",
            f"ఏ ఫైల్ పేరు '{raw_new}' గా మార్చాలి?",
            f"Ae file ni '{raw_new}' ani rename cheyyali?",
        )
    if _FOLLOWUP_OTHER_PDF_RE.match(clean):
        results = context.last_search_results if context else ()
        if len(results) == 2 and context and context.last_file in results:
            other = results[1] if results[0] == context.last_file else results[0]
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="fs.reveal",
                arguments={"path": other},
            )
        if len(results) > 2:
            return _clarify(
                lang,
                "ambiguous_pdf_selection",
                f"I found {len(results)} PDF files. Which one do you mean?",
                f"నాకు {len(results)} PDF ఫైల్స్ కనిపించాయి. వాటిలో ఏది కావాలి?",
                f"Naaku {len(results)} PDF files kanipinchayi. Vatilo edi kavali?",
            )
        return _clarify(
            lang,
            "missing_pdf_context",
            "Which PDF file do you mean?",
            "మీరు ఏ PDF ఫైల్ గురించి అడుగుతున్నారు?",
            "Meeru ae PDF file gurinchi adugutunnaru?",
        )

    # 2. Ambiguous file commands must ask for clarification rather than guessing.
    if _AMBIGUOUS_RENAME_RE.search(clean):
        return _clarify(
            lang,
            "ambiguous_rename_target_and_name",
            "Which exact file should I rename, and what should its new name be?",
            "ఏ exact ఫైల్ పేరు మార్చాలి, మరియు కొత్త పేరు ఏమి పెట్టాలి?",
            "Ae exact file rename cheyyali, mariyu kotta peru em pettali?",
        )
    if _AMBIGUOUS_MOVE_RE.search(clean):
        return _clarify(
            lang,
            "ambiguous_move_source_and_destination",
            "Which exact files should I move, and which folder path should I move them into?",
            "ఏ exact ఫైల్స్‌ని ఏ ఫోల్డర్‌లోకి move చేయాలి?",
            "Ae exact files ni ae folder loki move cheyyali?",
        )

    # 3. Create folder (EN / TE / Tenglish)
    m = _CREATE_FOLDER_EN_RE.search(clean) or _CREATE_FOLDER_TE_RE.search(clean)
    if m:
        name = m.group("name").strip(" .!?")
        parent_hint = _find_parent_folder(clean)
        if not parent_hint:
            return _clarify(
                lang,
                "missing_parent_folder",
                f"Where should I create the folder '{name}' (for example, Downloads, Documents, or Desktop)?",
                f"'{name}' ఫోల్డర్‌ని ఎక్కడ తయారు చేయాలి (Downloads, Documents, లేదా Desktop)?",
                f"'{name}' folder ni ekkada create cheyyali (Downloads, Documents, leda Desktop)?",
            )
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="fs.create_folder",
            arguments={"parent": str(dirs[parent_hint]), "name": name},
        )

    # 4. Organize folder
    m = _ORGANIZE_RE.search(clean)
    if m:
        raw_f = (m.group("folder") or m.group("folder_te") or "").lower()
        folder = _KNOWN_FOLDERS.get(raw_f, "")
        if folder in dirs:
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="fs.organize",
                arguments={"source_dir": str(dirs[folder])},
            )

    # 5. Find downloaded PDF / doc
    m = _FIND_PDF_RE.search(clean)
    if m:
        ext_raw = m.group("ext").lower()
        if ext_raw.startswith("doc"):
            ext = ".docx" if "x" in ext_raw else ".doc"
        elif ext_raw.startswith("xls"):
            ext = ".xlsx" if "x" in ext_raw else ".xls"
        else:
            ext = "." + ext_raw
        where = (m.group("where") or "").lower()
        root_key = "Documents" if "doc" in where else "Desktop" if "desk" in where else "Downloads"
        return VoiceCommandProposal(
            matched=True,
            language=lang,
            tool_id="fs.search",
            arguments={"root": str(dirs[root_key]), "extension": ext},
        )

    # 6. Show / reveal folder
    m = _SHOW_FOLDER_RE.search(clean)
    if m:
        raw_f = (m.group("folder") or m.group("folder_te") or "").lower()
        folder = _KNOWN_FOLDERS.get(raw_f, "")
        if folder in dirs:
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="fs.reveal",
                arguments={"path": str(dirs[folder])},
            )

    # 7. Switch / bring to front (EN / TE / Tenglish)
    m = _SWITCH_APP_EN_RE.match(clean) or _SWITCH_APP_TE_TENGLISH_RE.match(clean)
    if m:
        app_name = _KNOWN_APP_NAMES.get(m.group("target").strip().lower())
        if app_name:
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="app.activate",
                arguments={"display_name": app_name},
                target=_app_target_dict(app_name),
            )

    # 8. Browser URL / site / inspect / discover (EN / TE / Tenglish)
    m = _OPEN_SITE_SEARCH_EN_RE.match(clean) or _OPEN_SITE_SEARCH_TE_RE.match(clean)
    if m:
        site_key = m.group("site").strip().lower()
        site_url = _KNOWN_SITES.get(site_key, "")
        query = m.group("query").strip(" '\"")
        if site_url and query:
            step_disc = VoiceCommandProposal(matched=True, language=lang, tool_id="browser.discover", arguments={})
            step_nav = VoiceCommandProposal(
                matched=True, language=lang, tool_id="browser.navigate", arguments={"url": site_url}
            )
            step_insp = VoiceCommandProposal(matched=True, language=lang, tool_id="browser.inspect_page", arguments={})
            step_cmd = VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="browser.command",
                arguments={"command_line": f'type #search "{query}"', "query": query, "url": site_url},
            )
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="browser.navigate",
                arguments={"url": site_url, "query": query},
                steps=(step_disc, step_nav, step_insp, step_cmd),
            )
    m = _OPEN_URL_EN_RE.match(clean)
    if m:
        raw_t = m.group("target").strip()
        url = _KNOWN_SITES.get(raw_t.lower(), raw_t)
        args = {"url": url}
        if m.group("browser"):
            args["browser_name"] = _KNOWN_APP_NAMES.get(m.group("browser").lower(), m.group("browser"))
        return VoiceCommandProposal(matched=True, language=lang, tool_id="browser.navigate", arguments=args)
    if _INSPECT_PAGE_RE.match(clean):
        return VoiceCommandProposal(matched=True, language=lang, tool_id="browser.inspect_page", arguments={})
    if _DISCOVER_BROWSERS_RE.match(clean):
        return VoiceCommandProposal(matched=True, language=lang, tool_id="browser.discover", arguments={})

    # 9. Launch/open app
    m = _OPEN_APP_EN_RE.match(clean) or _OPEN_APP_TE_RE.match(clean)
    if m:
        app_name = _KNOWN_APP_NAMES.get(m.group("target").strip().lower())
        if app_name:
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id="app.launch",
                arguments={"display_name": app_name, "activate": True},
                target=_app_target_dict(app_name),
            )

    return VoiceCommandProposal(matched=False, language=lang)


def map_voice_command(
    text: str,
    *,
    root_dirs: dict[str, Path] | None = None,
    context: VoiceContext | None = None,
) -> VoiceCommandProposal:
    """Map an EN/TE/Tenglish instruction (or simple 2-step `and` sequence) to tool proposals."""
    clean = (text or "").strip()
    lang = detect_language(clean)
    if not clean:
        return VoiceCommandProposal(matched=False, language=lang)

    dirs = root_dirs or {
        "Downloads": Path.home() / "Downloads",
        "Documents": Path.home() / "Documents",
        "Desktop": Path.home() / "Desktop",
    }

    # Check multi-step browser site+search intents BEFORE generic `and` splitting.
    m_bs = _OPEN_SITE_SEARCH_EN_RE.match(clean) or _OPEN_SITE_SEARCH_TE_RE.match(clean)
    if m_bs:
        return _map_single(clean, lang=lang, dirs=dirs, context=context)

    parts = [p.strip(" ,.") for p in _COMPOUND_AND_RE.split(clean) if p.strip(" ,.")]
    if 2 <= len(parts) <= 4:
        mapped = [_map_single(p, lang=lang, dirs=dirs, context=context) for p in parts]
        if all(item.matched for item in mapped):
            first = mapped[0]
            return VoiceCommandProposal(
                matched=True,
                language=lang,
                tool_id=first.tool_id,
                arguments=first.arguments,
                clarification_needed=any(m.clarification_needed for m in mapped),
                clarification_question=next((m.clarification_question for m in mapped if m.clarification_needed), ""),
                ambiguous_reason=next((m.ambiguous_reason for m in mapped if m.ambiguous_reason), ""),
                steps=tuple(mapped),
                target=first.target,
                geometry_op=first.geometry_op,
                lifecycle_stage="clarification_required" if any(m.clarification_needed for m in mapped) else "proposal",
            )

    return _map_single(clean, lang=lang, dirs=dirs, context=context)


@dataclass(frozen=True)
class YouTubeSearchIntent:
    """Parsed explicit YouTube search request (never matches ordinary questions)."""

    status: Literal["search", "ambiguous"]
    query: str = ""
    browser_hint: str = ""
    ambiguous_reason: str = ""
    language: LanguageTag = "en"


def _normalize_browser_hint(raw: str) -> str:
    key = " ".join((raw or "").strip().lower().split())
    if not key:
        return ""
    if key in _SUPPORTED_BROWSER_HINTS:
        return _SUPPORTED_BROWSER_HINTS[key]
    if key in _UNSUPPORTED_BROWSER_HINTS:
        return f"unsupported:{key}"
    return ""


def _clean_youtube_query(raw: str) -> str:
    """Preserve technical terms, punctuation, and code-switching; trim only outer sentence framing."""
    q = (raw or "").strip()
    q = re.sub(r"[.!।;]+$", "", q).strip()
    if len(q) >= 2 and ((q[0] == q[-1] == '"') or (q[0] == q[-1] == "'")):
        q = q[1:-1].strip()
    q = re.sub(r"\s+(?:కోసం|గురించి|kosam|gurinchi)$", "", q, flags=re.I).strip()
    return q


def _is_vague_youtube_query(query: str) -> bool:
    tokens = _normalize_yt_tokens(query)
    if not tokens:
        return True
    vague_tokens = _YT_VAGUE_QUERIES | _YT_VAGUE_CONNECTORS
    return all(tok in vague_tokens for tok in tokens)


def _strip_leading_vague_topic_prefix(query: str) -> str:
    """Turn `'any video about Python'` into `'Python'` without touching real topics."""
    m = _LEADING_VAGUE_TOPIC_RE.match((query or "").strip())
    if not m:
        return query
    topic = m.group("topic").strip()
    return topic if topic and not _is_vague_youtube_query(topic) else query


def _normalize_yt_tokens(text: str) -> list[str]:
    """Normalize punctuation, spacing, site suffixes, and Telugu search+aux compounds into tokens.

    Used strictly for deterministic intent classification; query slicing preserves
    original casing, Unicode, ZWNJ/ZWJ inside unrelated words, and punctuation.
    """
    norm = _normalize_yt_compounds(text)
    norm = _ZERO_WIDTH_RE.sub("", norm)
    norm = re.sub(r"\s+", " ", norm).strip().lower()
    norm = re.sub(r"\byou\s+tube\b", "youtube", norm)
    norm = _PUNCT_SPLIT_RE.sub(" ", norm)
    return [tok for tok in norm.split() if tok]


def _classify_incomplete_youtube_search(text: str) -> str:
    """Return `'missing_query'`, `'vague_query'`, or `''` for slot-based YouTube search detection."""
    tokens = _normalize_yt_tokens(text)
    if not tokens:
        return ""
    has_site = any(tok in _YT_SITE_TOKENS for tok in tokens)
    has_verb = any(tok in _YT_SEARCH_VERB_TOKENS for tok in tokens)
    if not (has_site and has_verb):
        return ""
    known = _YT_SITE_TOKENS | _YT_SEARCH_VERB_TOKENS | _YT_AUX_TOKENS | _YT_FILLER_TOKENS
    leftovers = [tok for tok in tokens if tok not in known]
    if not leftovers:
        return "missing_query"
    vague_tokens = _YT_VAGUE_QUERIES | _YT_VAGUE_CONNECTORS
    if all(tok in vague_tokens for tok in leftovers):
        return "vague_query"
    return ""


def summarize_youtube_utterance_structure(text: str) -> str:
    """Privacy-safe structural metadata (zero words, zero characters, zero transcript text)."""
    raw = (text or "").strip()
    tokens = _normalize_yt_tokens(raw)
    has_te = 1 if any(0x0C00 <= ord(ch) <= 0x0C7F for ch in raw) else 0
    has_en = 1 if any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in raw) else 0
    ends_q = 1 if raw.endswith("?") else 0
    has_yt = 1 if any(tok in _YT_SITE_TOKENS for tok in tokens) else 0
    has_sv = 1 if any(tok in _YT_SEARCH_VERB_TOKENS for tok in tokens) else 0
    has_aux = 1 if any(tok in _YT_AUX_TOKENS for tok in tokens) else 0
    return f"tok={len(tokens)} te={has_te} en={has_en} q={ends_q} has_yt={has_yt} has_sv={has_sv} has_aux={has_aux}"


def parse_youtube_search_request(text: str) -> YouTubeSearchIntent | None:
    """Deterministically parse an explicit EN/TE/Tenglish YouTube search request.

    Zero-LLM, zero-network. Reuses `intent_router.detect_language()` and
    `_OPEN_SITE_SEARCH_TE_RE`, then falls back to order-independent token-slot
    classification so incomplete code-switched YouTube search commands return
    `missing_query` clarification instead of silently falling through to an LLM.
    Returns `None` for informational questions, status/control requests,
    non-YouTube requests, and bare mentions.
    """
    raw = re.sub(r"\s+", " ", (text or "")).strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    lang = detect_language(raw)

    # Never convert questions or status/control commands into browser actions.
    work, allow_q = _strip_search_framing(raw)
    if raw.endswith("?") and not allow_q:
        return None
    if allow_q and work.endswith("?"):
        work = work[:-1].strip()
    work = _normalize_yt_compounds(work)
    if not work or not _YT_SITE_RE.search(_ZERO_WIDTH_RE.sub("", work)):
        return None
    if _YT_INFO_QUESTION_RE.search(work):
        return None

    browser_hint = ""
    m_lead = _YT_LEADING_BROWSER_RE.match(work)
    if m_lead:
        raw_b = m_lead.group("en") or m_lead.group("te") or ""
        cand_hint = _normalize_browser_hint(raw_b)
        if cand_hint:
            browser_hint = cand_hint
            work = work[m_lead.end() :].strip()

    # Check status/control on the command itself when no explicit search phrase is present.
    if _YT_STATUS_OR_CONTROL_RE.search(work) and not re.search(
        r"\b(?:search|find|look\s+up)\s+(?:for|about)\b|search\s+you\s*tube\s+for\b|"
        rf"(?:కోసం\s*)?(?:(?:{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s*{_TE_AUX_ALT})?)|"
        rf"(?:search|vethuku|vetuku|find)\s*{_TE_AUX_ALT}",
        work,
        re.I,
    ):
        return None

    # 1. Explicit missing-query YouTube search intents (ask clarification instead of guessing).
    #    Run slot-based classification before implicit query extractors so filler words like
    #    "Open" or "Please" can never be captured as a fake search query.
    if _YT_AMBIGUOUS_EXPLICIT_EN_RE.match(work) or _YT_AMBIGUOUS_TE_RE.match(work):
        return YouTubeSearchIntent(
            status="ambiguous",
            browser_hint=browser_hint,
            ambiguous_reason="missing_query",
            language=lang,
        )
    if not re.search(r"\b(?:for|about)\s+\S", work, re.I):
        slot_reason = _classify_incomplete_youtube_search(work)
        if slot_reason:
            return YouTubeSearchIntent(
                status="ambiguous",
                browser_hint=browser_hint,
                ambiguous_reason=slot_reason,
                language=lang,
            )

    def _finish(raw_query: str) -> YouTubeSearchIntent | None:
        nonlocal browser_hint
        q_work = raw_query.strip()
        if not browser_hint:
            m_tail = _YT_TRAILING_BROWSER_RE.search(q_work)
            if m_tail:
                cand_hint = _normalize_browser_hint(m_tail.group("browser"))
                if cand_hint:
                    browser_hint = cand_hint
                    q_work = q_work[: m_tail.start()].strip()
        q = _clean_youtube_query(q_work)
        if not q:
            return YouTubeSearchIntent(
                status="ambiguous",
                browser_hint=browser_hint,
                ambiguous_reason="missing_query",
                language=lang,
            )
        if _is_vague_youtube_query(q):
            return YouTubeSearchIntent(
                status="ambiguous",
                browser_hint=browser_hint,
                ambiguous_reason="vague_query",
                language=lang,
            )
        q = _strip_leading_vague_topic_prefix(q)
        # Guard against trailing status phrasing misparsed as a search query.
        if _YT_STATUS_OR_CONTROL_RE.search(q) and not re.search(
            r"\b(?:tutorial|tutorials|course|guide|video|videos|how\s+to|explain|python|rust|node|ai|ml)\b",
            q,
            re.I,
        ):
            return None
        return YouTubeSearchIntent(status="search", query=q, browser_hint=browser_hint, language=lang)

    # 2. Reuse `_OPEN_SITE_SEARCH_TE_RE` for Telugu-script & Tenglish "YouTube lo <q> search cheyyi".
    m_te = _OPEN_SITE_SEARCH_TE_RE.match(work)
    if m_te and re.sub(r"\s+", "", m_te.group("site").strip().lower()) in (
        "youtube",
        "యూట్యూబ్",
        "యుట్యూబ్",
        "యూట్యుబ్",
        "యూట్యూబు",
        "యుట్యూబు",
    ):
        cand = _finish(m_te.group("query"))
        if cand is not None:
            return cand

    # 3. Query-first Telugu / Tenglish: "<q> గురించి యూట్యూబ్‌లో వెతుకు."
    m_te_q = _YT_SEARCH_TE_QUERY_FIRST_RE.match(work)
    if m_te_q:
        cand = _finish(m_te_q.group("query"))
        if cand is not None:
            return cand

    # 3b. Trailing-site word order: "<q> search chey YouTube lo." / "ఏదైనా video search chey YouTube lo."
    m_trail_site = _YT_SEARCH_TRAILING_SITE_RE.match(work)
    if m_trail_site:
        cand = _finish(m_trail_site.group("query"))
        if cand is not None:
            return cand

    # 4. English patterns (note: preserve internal punctuation like Node.js, Python 3.12, C++, AI/ML).
    for pat in _YT_SEARCH_EN_PATTERNS:
        m = pat.match(work)
        if m:
            cand = _finish(m.group("query"))
            if cand is not None:
                return cand

    # 5. General order-independent slot-based fallback for incomplete YouTube search commands
    #    (handles optional lo/లో, verb-first Tenglish, hybrid EN+TE auxiliaries, extra polite/filler tokens).
    slot_reason = _classify_incomplete_youtube_search(work)
    if slot_reason:
        return YouTubeSearchIntent(
            status="ambiguous",
            browser_hint=browser_hint,
            ambiguous_reason=slot_reason,
            language=lang,
        )

    return None


_PENDING_SEARCH_ALLOWED_FIELDS: frozenset[str] = frozenset({"query", "browser", "website"})
_BROWSER_DISPLAY_BY_BUNDLE: dict[str, str] = {
    "com.brave.browser": "Brave Browser",
    "com.google.chrome": "Google Chrome",
    "com.apple.safari": "Safari",
    "company.thebrowser.browser": "Arc",
    "org.mozilla.firefox": "Firefox",
    "com.microsoft.edgemac": "Microsoft Edge",
}
_BROWSER_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "brave",
        "బ్రేవ్",
        "chrome",
        "క్రోమ్",
        "safari",
        "సఫారీ",
        "arc",
        "ఆర్క్",
        "firefox",
        "ఫైర్ఫాక్స్",
        "edge",
        "ఎడ్జ్",
        "google",
        "microsoft",
        "opera",
        "vivaldi",
        "zen",
        "chromium",
        "tor",
        "duckduckgo",
        "browser",
        "బ్రౌజర్",
        "chesi",
        "చేసి",
        "use",
        "వాడు",
        "వాడండి",
        "instead",
        "badulu",
        "బదులు",
        "with",
        "same",
        "ade",
        "అదే",
        "the",
    }
)


@dataclass(frozen=True)
class PendingClarification:
    """Bounded per-session structured task slot state for continuing clarified requests."""

    kind: Literal["youtube_search_query", "youtube_search_browser", "search_destination"]
    session_id: str
    reply_lang: LanguageTag
    original_text: str
    query: str = ""
    browser_hint: str = ""
    created_at: float = 0.0
    expires_at: float = 0.0
    attempts: int = 1
    action: str = "search"
    intent: str = "youtube_search"
    browser_app: str = ""
    website: str = ""
    site_host: str = ""
    destination_source: str = "unresolved"
    missing_fields: tuple[str, ...] = ()

    def to_memory_dict(
        self,
        *,
        wall_now: float,
        mono_now: float,
        max_ttl_s: float = 60.0,
    ) -> dict[str, Any]:
        """Serialize only non-transcript structured fields with wall-clock TTL."""
        age_s = max(0.0, float(mono_now) - float(self.created_at))
        rem_s = max(0.0, min(float(max_ttl_s), float(self.expires_at) - float(mono_now)))
        wall_created = float(wall_now) - age_s
        wall_expires = float(wall_now) + rem_s
        if wall_expires <= wall_created:
            wall_expires = wall_created + 0.001
        missing = [f for f in self.missing_fields if f in _PENDING_SEARCH_ALLOWED_FIELDS]
        dest_src = self.destination_source if self.destination_source in ("explicit", "memory", "unresolved") else "unresolved"
        return {
            "kind": self.kind,
            "intent_id": "youtube_search",
            "action": (self.action or "search").strip()[:32],
            "intent": (self.intent or "youtube_search").strip()[:48],
            "query": (self.query or "").strip()[:160],
            "browser_hint": (self.browser_hint or "").strip()[:64],
            "browser_app": (self.browser_app or "").strip()[:64],
            "website": (self.website or "").strip()[:64],
            "site_host": (self.site_host or "").strip()[:64],
            "destination_source": dest_src,
            "missing_fields": missing,
            "reply_lang": self.reply_lang if self.reply_lang in ("en", "te", "mixed") else "en",
            "attempts": max(1, min(2, int(self.attempts))),
            "created_at": round(wall_created, 3),
            "expires_at": round(wall_expires, 3),
        }

    @classmethod
    def from_memory_dict(
        cls,
        raw: Any,
        *,
        session_id: str,
        wall_now: float,
        mono_now: float,
        max_ttl_s: float = 60.0,
        max_attempts: int = 2,
    ) -> PendingClarification | None:
        """Restore a still-valid clarification without reconstructing raw utterances."""
        if not isinstance(raw, dict):
            return None
        kind = raw.get("kind")
        if kind not in ("youtube_search_query", "youtube_search_browser", "search_destination"):
            return None
        attempts = raw.get("attempts", 1)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or not (1 <= attempts <= max_attempts):
            return None
        expires_at = raw.get("expires_at")
        created_at = raw.get("created_at")
        if (
            isinstance(expires_at, bool)
            or not isinstance(expires_at, (int, float))
            or isinstance(created_at, bool)
            or not isinstance(created_at, (int, float))
        ):
            return None
        rem_s = float(expires_at) - float(wall_now)
        if rem_s <= 0:
            return None
        rem_clamped = min(float(max_ttl_s), rem_s)
        age_s = max(0.0, float(wall_now) - float(created_at))
        lang_raw = raw.get("reply_lang", "en")
        lang: LanguageTag = lang_raw if lang_raw in ("en", "te", "mixed") else "en"
        query = raw.get("query", "")
        browser_hint = raw.get("browser_hint", "")
        action = raw.get("action", "search")
        intent = raw.get("intent", "youtube_search")
        browser_app = raw.get("browser_app", "")
        website = raw.get("website", "")
        site_host = raw.get("site_host", "")
        dest_src = raw.get("destination_source", "unresolved")
        raw_missing = raw.get("missing_fields", ())
        if not all(isinstance(v, str) for v in (query, browser_hint, action, intent, browser_app, website, site_host)):
            return None
        if not isinstance(dest_src, str) or dest_src not in ("explicit", "memory", "unresolved"):
            dest_src = "unresolved"
        if isinstance(raw_missing, (list, tuple)):
            missing = tuple(m for m in raw_missing if isinstance(m, str) and m in _PENDING_SEARCH_ALLOWED_FIELDS)
        else:
            return None
        # Reject corrupt persisted state that claims search_destination with an empty query.
        if kind in ("youtube_search_browser", "search_destination") and not query.strip():
            return None
        return cls(
            kind=kind,
            session_id=session_id,
            reply_lang=lang,
            original_text="",
            query=query.strip()[:160],
            browser_hint=browser_hint.strip()[:64],
            created_at=float(mono_now) - min(age_s, float(max_ttl_s)),
            expires_at=float(mono_now) + rem_clamped,
            attempts=attempts,
            action=(action or "search").strip()[:32],
            intent=(intent or "youtube_search").strip()[:48],
            browser_app=browser_app.strip()[:64],
            website=website.strip()[:64],
            site_host=site_host.strip()[:64],
            destination_source=dest_src,
            missing_fields=missing,
        )


@dataclass(frozen=True)
class VoiceConfirmationIntent:
    """Parsed explicit EN/TE/Tenglish confirmation response (never fuzzy-matches chatter)."""

    decision: Literal["approve", "deny", "ambiguous"]
    reason: str
    language: LanguageTag


_VOICE_CONFIRM_APPROVE_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|sure|ok|okay)(?:[,\s]+(?:please|proceed|go\s+ahead|continue|allow|approve|confirm|do\s+it))?|"
    r"proceed|go\s+ahead|confirm|approve|allow(?:\s+(?:it|this))?|"
    r"(?:avunu|sare)(?:[,\s]+(?:continue|proceed|allow|approve|confirm)\s*(?:cheyyi|cheyi|cheyandi|chey)?|"
    r"[,\s]+(?:cheyyi|cheyi|cheyandi|chey))?|"
    r"(?:continue|proceed|allow)\s*(?:cheyyi|cheyi|cheyandi|chey)|"
    r"(?:అవును|సరే)(?:[,\s]+(?:కొనసాగించు|కొనసాగించండి|చేయి|చేయండి|అనుమతించు|అనుమతించండి))?|"
    r"కొనసాగించు|కొనసాగించండి|అనుమతించు|అనుమతించండి)[.!।;]*$",
    re.I,
)
_VOICE_CONFIRM_DENY_RE = re.compile(
    r"^(?:(?:no|nope|nah)(?:[,\s]+(?:please|cancel|stop|deny|reject|abort|don'?t|do\s+not|never\s+mind))?|"
    r"cancel(?:\s+(?:it|this|that))?|stop(?:\s+(?:it|this|that))?|don'?t|do\s+not|deny|reject|abort|never\s+mind|"
    r"(?:vaddu|kadu|kaadu)(?:[,\s]+(?:cancel|stop|reject)\s*(?:cheyyi|cheyi|cheyandi|chey)?|"
    r"[,\s]+(?:aapu|aapey|aapandi|cheyyaku|cheyaku))?|"
    r"cancel\s*(?:cheyyi|cheyi|cheyandi|chey)|aapu|aapey|aapandi|"
    r"(?:లేదు|వద్దు|కాదు)(?:[,\s]+(?:ఆపు|ఆపేయి|ఆపేయ్|ఆపండి|రద్దు\s*(?:చేయి|చేయండి|చెయ్)?|క్యాన్సిల్\s*(?:చేయి|చేయండి|చెయ్)?))?|"
    r"ఆపు|ఆపేయి|ఆపేయ్|ఆపండి|రద్దు(?:\s*(?:చేయి|చేయండి|చెయ్))?|క్యాన్సిల్(?:\s*(?:చేయి|చేయండి|చెయ్))?)[.!।;]*$",
    re.I,
)


@dataclass(frozen=True)
class SearchClarificationSlots:
    """Independent action/browser/website/query slots parsed from a clarification reply."""

    action: str = "search"
    browser_hint: str = ""
    browser_display: str = ""
    use_same_browser: bool = False
    browser_rejected: bool = False
    website: str = ""
    site_host: str = ""
    query: str = ""
    query_is_correction: bool = False
    declined: bool = False
    language: LanguageTag = "en"


_SAME_BROWSER_RE = re.compile(
    r"(?:\b(?:use\s+)?(?:the\s+)?same\s+browser\b|"
    r"\b(?:ade|adhe)\s+browser(?:\s+use\s+(?:cheyyi|cheyi|chey|cheyandi|cheyyandi))?\b|"
    r"అదే\s*బ్రౌజర్(?:\s*(?:వాడు|వాడండి|యూజ్\s*(?:చేయి|చెయ్యి|చేయండి|చెయ్)))?)",
    re.I,
)
_EXPLICIT_QUERY_CORRECTION_RE = re.compile(
    r"^(?:(?:no|nope|nah|actually|instead|kaadu|kadu|కాదు)[,\s]+)+"
    r"(?:(?:search|find|look\s+up)(?:\s+(?:for|about|on\s+youtube\s+for|youtube\s+for))?\s+(?P<en_q>.{2,160})|"
    r"change\s+(?:the\s+)?query\s+to\s+(?P<chg_q>.{2,160})|"
    rf"(?P<te_q>.{{2,160}}?)\s+(?:search|vethuku|vetuku|{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s+{_TE_AUX_ALT})?)[.!।;]*$",
    re.I,
)
_BROWSER_EXTRACT_RE = re.compile(
    rf"(?<![A-Za-z0-9\u0C00-\u0C7F])"
    rf"(?:(?:not\s+|don'?t\s+use\s+)(?P<neg_b>{_ALL_BROWSER_HINT_ALT})|"
    rf"(?P<neg_te_b>{_ALL_BROWSER_HINT_ALT})[\u200b\u200c\u200d\ufeff]*\s*(?:vaddu|vaddhu|oddu|kadu|kaadu|వద్దు|కాదు)|"
    rf"(?P<b>{_ALL_BROWSER_HINT_ALT}))"
    rf"(?![A-Za-z0-9\u0C00-\u0C7F])",
    re.I,
)
_NON_YT_CLAR_SITE_RE = re.compile(
    r"\b(google|github|wikipedia|reddit|bing|duckduckgo|stackoverflow|amazon|flipkart|netflix|spotify)\b|"
    r"(గూగుల్|గిట్‌హబ్|గిట్హబ్|వికీపీడియా)",
    re.I,
)


def _looks_like_browser_or_site_only_command(text: str) -> bool:
    """True when every meaningful token is a browser name, site name, search verb, aux, or filler."""
    tokens = _normalize_yt_tokens(text)
    if not tokens:
        return False
    has_browser_or_site = any(tok in _YT_SITE_TOKENS or tok in _BROWSER_SINGLE_TOKENS for tok in tokens)
    if not has_browser_or_site:
        return False
    known = _YT_SITE_TOKENS | _BROWSER_SINGLE_TOKENS | _YT_SEARCH_VERB_TOKENS | _YT_AUX_TOKENS | _YT_FILLER_TOKENS
    return all(tok in known for tok in tokens)


def parse_search_clarification_answer(text: str) -> SearchClarificationSlots:
    """Extract browser, website, and deliberate query-correction slots separately.

    Never treats browser names (`chrome`, `brave`) or site names (`youtube`) as search keywords.
    """
    raw = unicodedata.normalize("NFC", text or "")
    raw = re.sub(r"\s+", " ", raw).strip()
    lang = detect_language(raw)
    if not raw or not any(ch.isalnum() for ch in raw):
        return SearchClarificationSlots(language=lang)
    work = _YT_GREETING_RE.sub("", raw).strip()
    work = _YT_POLITE_RE.sub("", work).strip()
    work = _normalize_yt_compounds(work)
    work = _ZERO_WIDTH_RE.sub("", work)
    work_clean = re.sub(r"[.!।;]+$", "", work).strip()

    # 1. Explicit query correction ("Actually search for X", "No, search for X", "Change query to X").
    m_corr = _EXPLICIT_QUERY_CORRECTION_RE.match(work_clean)
    if m_corr:
        cand_q = (m_corr.group("en_q") or m_corr.group("chg_q") or m_corr.group("te_q") or "").strip()
        if cand_q and not _looks_like_browser_or_site_only_command(cand_q) and not _is_vague_youtube_query(cand_q):
            return SearchClarificationSlots(
                query=_clean_youtube_query(cand_q),
                query_is_correction=True,
                language=lang,
            )

    # 2. Browser extraction (respect rejections like "Chrome vaddu, Brave use chey" or "not Chrome, use Brave").
    browser_hint = ""
    browser_display = ""
    browser_rejected = False
    accepted_browsers: list[str] = []
    for m in _BROWSER_EXTRACT_RE.finditer(work_clean):
        if m.group("neg_b") or m.group("neg_te_b"):
            browser_rejected = True
            continue
        raw_b = (m.group("b") or "").strip()
        # Avoid mistaking "Google" inside "search Google" for Google Chrome unless "chrome" is present.
        if raw_b.lower() == "google":
            continue
        norm_b = _normalize_browser_hint(raw_b)
        if norm_b and norm_b not in accepted_browsers:
            accepted_browsers.append(norm_b)
    if len(accepted_browsers) == 1:
        browser_hint = accepted_browsers[0]
        browser_display = _BROWSER_DISPLAY_BY_BUNDLE.get(browser_hint, browser_hint)
    elif len(accepted_browsers) > 1:
        # Handle "No, Chrome instead of Brave" / "X badulu Y" -> pick the last explicitly chosen browser.
        if re.search(r"\b(?:instead|not|badulu|vaddu|బదులు|వద్దు)\b", work_clean, re.I):
            browser_hint = accepted_browsers[-1]
            browser_display = _BROWSER_DISPLAY_BY_BUNDLE.get(browser_hint, browser_hint)
            browser_rejected = True

    use_same = bool(_SAME_BROWSER_RE.search(work_clean)) and not browser_hint

    # 3. Website extraction (kept strictly independent from browser application!).
    website = ""
    site_host = ""
    if _YT_SITE_RE.search(work_clean):
        website = "youtube"
        site_host = "www.youtube.com"
    else:
        m_site = _NON_YT_CLAR_SITE_RE.search(work_clean)
        if m_site:
            raw_s = (m_site.group(1) or m_site.group(2) or "").strip()
            label = _TE_DEST_LABEL_MAP.get(raw_s, raw_s.capitalize())
            website = f"unsupported:{label}"

    # 4. Pure decline/cancel ONLY when no replacement browser/website/same-browser was provided.
    declined = False
    if not (browser_hint or use_same or website):
        vc = parse_voice_confirmation(raw)
        if vc is not None and vc.decision == "deny":
            declined = True

    return SearchClarificationSlots(
        browser_hint=browser_hint,
        browser_display=browser_display,
        use_same_browser=use_same,
        browser_rejected=browser_rejected,
        website=website,
        site_host=site_host,
        declined=declined,
        language=lang,
    )


def parse_browser_choice(text: str) -> str:
    """Extract an explicit browser choice from a short clarification reply."""
    raw = (text or "").strip()
    if not raw or raw.endswith("?"):
        return ""
    slots = parse_search_clarification_answer(raw)
    if slots.browser_hint:
        return slots.browser_hint
    work = _YT_GREETING_RE.sub("", raw).strip()
    work = _YT_POLITE_RE.sub("", work).strip()
    work = re.sub(r"[.!।;]+$", "", work).strip()
    work = re.sub(r"^(?:use|in|on|open|with)\s+", "", work, flags=re.I).strip()
    work = re.sub(r"[\u200c\u200d]*\s*(?:లో|lo|browser|బ్రౌజర్)$", "", work, flags=re.I).strip()
    return _normalize_browser_hint(work)


def parse_voice_confirmation(text: str) -> VoiceConfirmationIntent | None:
    """Strictly parse explicit EN/TE/Tenglish approve/deny confirmation phrases.

    Rejects unrelated chatter, questions, and hedged/mixed statements by
    returning `decision="ambiguous"` or `None` — never authorizes from speech
    presence or substring matches.
    """
    raw = (text or "").strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    lang = detect_language(raw)
    if raw.endswith("?"):
        return VoiceConfirmationIntent(decision="ambiguous", reason="question_not_confirmation", language=lang)
    work = _YT_GREETING_RE.sub("", raw).strip()
    work = re.sub(r"\s+", " ", work).strip()
    # Mixed affirmative+negative or hedged terms are always ambiguous.
    has_yes = bool(_VOICE_CONFIRM_APPROVE_RE.match(work))
    has_no = bool(_VOICE_CONFIRM_DENY_RE.match(work))
    if has_yes and has_no:
        return VoiceConfirmationIntent(decision="ambiguous", reason="conflicting_confirmation", language=lang)
    if has_no:
        return VoiceConfirmationIntent(decision="deny", reason="explicit_deny", language=lang)
    if has_yes:
        return VoiceConfirmationIntent(decision="approve", reason="explicit_approve", language=lang)
    return VoiceConfirmationIntent(decision="ambiguous", reason="ambiguous_confirmation", language=lang)


@dataclass(frozen=True)
class FollowUpIntent:
    """Typed deterministic follow-up intent parsed from EN/TE/Tenglish speech."""

    kind: Literal[
        "continue",
        "open_previous",
        "search_again",
        "search_new_topic",
        "another",
        "memory_delete_request",
    ]
    language: LanguageTag
    reason: str = ""
    query: str = ""


@dataclass(frozen=True)
class FollowUpResolution:
    """Deterministic resolution against structured conversation/task memory (never bypasses safety)."""

    status: Literal["execute_search", "report_state", "clarify", "refuse_confirm_required"]
    intent_kind: str
    query: str = ""
    browser_hint: str = ""
    target: str = ""
    task_id: int | None = None
    message: str = ""
    reason: str = ""
    requires_fresh_check: bool = False


_FOLLOWUP_CONTINUE_RE = re.compile(
    r"^(?:continue(?:\s+(?:(?:the|my|this|that)\s+)?(?:previous\s+|last\s+)?task)?|"
    r"proceed|keep\s+going|resume(?:\s+(?:(?:the|my|this|that)\s+)?(?:previous\s+|last\s+)?task)?|"
    r"continue\s+(?:cheyyi|cheyi|chey|cheyandi|cheyyandi)|"
    r"కొనసాగించు|కొనసాగిద్దాం|కొనసాగించండి)$",
    re.I,
)
_FOLLOWUP_OPEN_PREV_RE = re.compile(
    r"^(?:open\s+(?:it|that|the\s+previous(?:\s+(?:one|result|link|page|video|search))?)|"
    r"(?:daanni|danni|daani|adi|adhi)\s+open\s+(?:cheyyi|cheyi|chey|cheyandi|cheyyandi)|"
    r"(?:దాన్ని|అది)\s*(?:తెరువు|ఓపెన్\s*(?:చేయి|చెయ్యి|చేయండి|చెయ్)))$",
    re.I,
)
_FOLLOWUP_SEARCH_AGAIN_RE = re.compile(
    r"^(?:search\s+(?:it\s+|that\s+|the\s+same(?:\s+(?:topic|query|thing))?\s+)?again|"
    r"repeat\s+(?:the\s+|that\s+|my\s+)?search|"
    r"(?:malli|mallee|మళ్లీ|మళ్ళీ)\s+(?:search|vethuku|vetuku|సెర్చ్|వెతుకు)"
    rf"(?:\s+{_TE_AUX_ALT})?)$",
    re.I,
)
_FOLLOWUP_ANOTHER_RE = re.compile(
    r"^(?:another(?:\s+one)?|search\s+another(?:\s+one)?|"
    r"show\s+another(?:\s+(?:one|video|result))?|"
    r"inko\s+(?:one|video|result)(?:\s+(?:chupinchu|chupinchandi|pettu))?|"
    r"(?:inkokati|inkoti)(?:\s+(?:chupinchu|chupinchandi))?|"
    r"(?:ఇంకొకటి|ఇంకో\s*వీడియో|ఇంకోటి)(?:\s*(?:చూపించు|చూపించండి))?)$",
    re.I,
)
_FOLLOWUP_MEMORY_DELETE_RE = re.compile(
    r"^(?:(?:clear|delete|erase|wipe|reset)\s+(?:all\s+)?(?:my\s+)?(?:memory|conversation\s+history|history)|"
    r"forget\s+everything|"
    r"(?:all\s+)?memory\s+(?:clear|delete)\s+(?:cheyyi|cheyi|chey|cheyandi|cheyyandi)|"
    r"మెమరీ\s*(?:క్లియర్|డిలీట్)\s*(?:చేయి|చెయ్యి|చేయండి|చెయ్)|"
    r"అన్నీ\s*మర్చిపో)$",
    re.I,
)


_EXPLICIT_NON_YT_SITE_RE = re.compile(
    r"(?:\b(?:search|find|look\s+up)\s+(?:on|in|at)\s+\S+|"
    r"https?://\S+|"
    r"\b(?:search|find|look\s+up)\s+(?:github|google|wikipedia|reddit|bing|duckduckgo|stackoverflow|"
    r"stack\s+overflow|twitter|linkedin|amazon|flipkart|netflix|spotify|gitlab|bitbucket|"
    r"coursera|udemy|mdn|pypi|npm|arxiv|notion|slack|discord|jira|linear|confluence|twitch|"
    r"instagram|facebook|tiktok|pinterest|kaggle|huggingface|vimeo|dailymotion|yahoo|ecosia|"
    r"substack|hacker\s*news|imdb|fandom|goodreads|ebay|etsy|shopify|quora|medium|"
    r"(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|in|uk|de|app|site|xyz|me|tv|fm|gg|news|info|tech|cloud|wiki))\b|"
    r"\b(?:on|in|at|from)\s+(?:github|google|wikipedia|reddit|bing|duckduckgo|stackoverflow|"
    r"stack\s+overflow|twitter|linkedin|amazon|flipkart|netflix|spotify|gitlab|bitbucket|"
    r"coursera|udemy|mdn|pypi|npm|arxiv|notion|slack|discord|jira|linear|confluence|twitch|"
    r"instagram|facebook|tiktok|pinterest|kaggle|huggingface|vimeo|dailymotion|yahoo|ecosia|"
    r"substack|hacker\s*news|imdb|fandom|goodreads|ebay|etsy|shopify|quora|medium|"
    r"(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|in|uk|de|app|site|xyz|me|tv|fm|gg|news|info|tech|cloud|wiki))\b|"
    r"(?:github|google|wikipedia|reddit|గూగుల్|గిట్‌హబ్|వికీపీడియా|"
    r"(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|in|app|site|wiki))[\u200b\u200c\u200d\ufeff]*\s*(?:లో|lo))",
    re.I,
)
_LOCAL_SEARCH_EXCLUSION_RE = re.compile(
    r"(?:\b(?:downloads?|documents?|desktop|folders?|files?|pdfs?|docx?|xlsx?|notes?|"
    r"browser\s+history|history|settings?|preferences?|tasks?|windows?|tabs?|apps?|applications?|"
    r"emails?|mail|calendar|reminders?|contacts?|photos?|disk|storage|memory|clipboard)\b|"
    r"(?:ఫైల్|ఫైల్స్|ఫోల్డర్|డౌన్‌లోడ్స్|డౌన్లోడ్స్|డాక్యుమెంట్స్|డెస్క్‌టాప్|నోట్స్|సెట్టింగ్స్|"
    r"టాస్క్|టాస్కులు|హిస్టరీ|మెమరీ|విండో|యాప్))",
    re.I,
)
_FOLLOWUP_NEW_TOPIC_EN_RE = re.compile(
    r"^(?:(?:now|then|also|next|okay|ok),?\s+)?"
    r"(?:(?:search|look\s+up)\s+(?:for|about)|"
    r"(?:find|show(?:\s+me)?)\s+(?:some\s+|any\s+)?videos?\s+(?:about|on|for)|"
    r"search|find|look\s+up)\s+(?P<query>.{2,120})$",
    re.I,
)
_FOLLOWUP_NEW_TOPIC_TE_RE = re.compile(
    r"^(?:(?:ippudu|ipudu|tarvata|taruvatha|ఇప్పుడు|తర్వాత),?\s+)?"
    rf"(?P<query>.{{2,120}}?)\s*(?:(?:కోసం|గురించి)\s*(?:(?:{_TE_SEARCH_VERB_ALT}|సెర్చ్)(?:\s*{_TE_AUX_ALT})?)|"
    rf"(?:కోసం|గురించి|gurinchi|kosam)?\s*(?:వీడియోలు|వీడియోస్|videos)\s*(?:చూపించు|చూపించండి|chupinchu|chupinchandi)|"
    rf"(?:gurinchi|kosam)\s+(?:search|vethuku|vetuku|find)(?:\s+{_TE_AUX_ALT})?|"
    rf"(?:{_TE_SEARCH_VERB_ALT})(?:\s*{_TE_AUX_ALT})?|(?:search|vethuku|vetuku|సెర్చ్)\s+{_TE_AUX_ALT})$",
    re.I,
)
_NEW_TOPIC_BAD_PREFIX_RE = re.compile(r"^(?:out|if|whether|how|what|why|where|when|who)\b", re.I)
_SUPPORTED_SITE_HOSTS: frozenset[str] = frozenset({"www.youtube.com", "youtube.com"})
_UNSUPPORTED_DEST_EN_VERB_RE = re.compile(
    r"^(?:(?:now|then|also|next|okay|ok),?\s+)?(?:search|find|look\s+up)\b",
    re.I,
)
_UNSUPPORTED_DEST_TE_VERB_RE = re.compile(
    rf"(?:(?:{_TE_SEARCH_VERB_ALT}|search|vethuku|vetuku|find|సెర్చ్)(?:\s*{_TE_AUX_ALT})?)$",
    re.I,
)
_NON_YT_DEST_EXTRACT_RE = re.compile(
    r"(?:\b(?:search|find|look\s+up)\s+(?:on|in|at)\s+(?P<prep>[^\s,.;!?]+)|"
    r"https?://(?P<urlhost>[a-z0-9.-]+)(?:[:/]\S*)?|"
    r"\b(?:search|find|look\s+up)\s+(?P<direct>(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|in|uk|de|app|site|xyz|me|tv|fm|gg|news|info|tech|cloud|wiki)|"
    r"github|google|wikipedia|reddit|bing|duckduckgo|stackoverflow|"
    r"stack\s+overflow|twitter|linkedin|amazon|flipkart|netflix|spotify|gitlab|bitbucket|"
    r"coursera|udemy|mdn|pypi|npm|arxiv|notion|slack|discord|jira|linear|confluence|twitch|"
    r"instagram|facebook|tiktok|pinterest|kaggle|huggingface|vimeo|dailymotion|yahoo|ecosia|"
    r"substack|hacker\s*news|imdb|fandom|goodreads|ebay|etsy|shopify|quora|medium)\b|"
    r"\b(?:on|in|at|from)\s+(?P<onhost>(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|in|uk|de|app|site|xyz|me|tv|fm|gg|news|info|tech|cloud|wiki)|"
    r"github|google|wikipedia|reddit|bing|duckduckgo|stackoverflow|"
    r"stack\s+overflow|twitter|linkedin|amazon|flipkart|netflix|spotify|gitlab|bitbucket|"
    r"coursera|udemy|mdn|pypi|npm|arxiv|notion|slack|discord|jira|linear|confluence|twitch|"
    r"instagram|facebook|tiktok|pinterest|kaggle|huggingface|vimeo|dailymotion|yahoo|ecosia|"
    r"substack|hacker\s*news|imdb|fandom|goodreads|ebay|etsy|shopify|quora|medium)\b|"
    r"(?P<te>(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|in|app|site|wiki)|"
    r"github|google|wikipedia|reddit|గూగుల్|గిట్‌హబ్|వికీపీడియా)[\u200b\u200c\u200d\ufeff]*\s*(?:లో|lo))",
    re.I,
)
_TE_DEST_LABEL_MAP: dict[str, str] = {
    "గూగుల్": "Google",
    "గిట్‌హబ్": "GitHub",
    "గిట్హబ్": "GitHub",
    "వికీపీడియా": "Wikipedia",
}


def match_unsupported_search_destination(text: str) -> str | None:
    """Return a sanitized site label when an explicit non-YouTube search names an unsupported destination.

    Reuses `_EXPLICIT_NON_YT_SITE_RE`, `_LOCAL_SEARCH_EXCLUSION_RE`, and `parse_youtube_search_request()`
    so explicit YouTube requests, local file/app/settings commands, and questions always return `None`.
    """
    raw = unicodedata.normalize("NFC", text or "")
    raw = _ZERO_WIDTH_RE.sub("", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    if raw.endswith("?") or _YT_INFO_QUESTION_RE.search(raw):
        return None
    if parse_youtube_search_request(raw) is not None:
        return None
    work = _YT_GREETING_RE.sub("", raw).strip()
    work = _YT_POLITE_RE.sub("", work).strip()
    work = re.sub(r"[.!।;]+$", "", work).strip()
    work = re.sub(r"\s+(?:please|pls|kindly|దయచేసి)$", "", work, flags=re.I).strip()
    work = re.sub(r"[.!।;]+$", "", work).strip()
    if not work or _LOCAL_SEARCH_EXCLUSION_RE.search(work):
        return None
    if not (_UNSUPPORTED_DEST_EN_VERB_RE.match(work) or _UNSUPPORTED_DEST_TE_VERB_RE.search(work)):
        return None
    if not _EXPLICIT_NON_YT_SITE_RE.search(work):
        return None
    m = _NON_YT_DEST_EXTRACT_RE.search(work)
    if not m:
        return "that site"
    cand = (m.group("urlhost") or m.group("direct") or m.group("onhost") or m.group("prep") or m.group("te") or "").strip()
    if cand in _TE_DEST_LABEL_MAP:
        return _TE_DEST_LABEL_MAP[cand]
    cand = re.sub(r"^https?://", "", cand, flags=re.I).split("/", 1)[0].split("?", 1)[0].strip(".,;:()[]\"'")
    if cand and len(cand) <= 40 and re.fullmatch(r"[A-Za-z0-9._-]+", cand):
        return cand
    return "that site"


def _validate_siteless_query(raw_query: str) -> str:
    q = _clean_youtube_query(raw_query)
    q = _strip_leading_vague_topic_prefix(q)
    if not q or not any(ch.isalnum() for ch in q):
        return ""
    if _NEW_TOPIC_BAD_PREFIX_RE.match(q):
        return ""
    if _LOCAL_SEARCH_EXCLUSION_RE.search(q):
        return ""
    if _YT_STATUS_OR_CONTROL_RE.search(q):
        return ""
    if _is_vague_youtube_query(q):
        return ""
    if re.search(r"\b(?:again|same)\b", q, re.I) and len(_normalize_yt_tokens(q)) <= 3:
        return ""
    return q


def parse_followup_intent(text: str) -> FollowUpIntent | None:
    """Conservatively parse EN/TE/Tenglish follow-up intents without fuzzy-matching topics.

    Explicit-site commands, local file/app/settings commands, and pure questions return `None`.
    """
    raw = unicodedata.normalize("NFC", text or "")
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    if _YT_INFO_QUESTION_RE.search(_ZERO_WIDTH_RE.sub("", raw)):
        return None
    work, allow_q = _strip_search_framing(raw)
    if raw.endswith("?") and not allow_q:
        return None
    if allow_q and work.endswith("?"):
        work = work[:-1].strip()
    work = _normalize_yt_compounds(work)
    work = _ZERO_WIDTH_RE.sub("", work)
    work = re.sub(r"[.!।;]+$", "", work).strip()
    work = re.sub(r"\s+(?:please|pls|kindly|దయచేసి)$", "", work, flags=re.I).strip()
    work = re.sub(r"[.!।;]+$", "", work).strip()
    if not work:
        return None
    lang = detect_language(raw)
    if _FOLLOWUP_MEMORY_DELETE_RE.match(work):
        return FollowUpIntent(kind="memory_delete_request", language=lang, reason="explicit_memory_delete_phrase")
    if _FOLLOWUP_CONTINUE_RE.match(work):
        return FollowUpIntent(kind="continue", language=lang, reason="continue_task_followup")
    if _FOLLOWUP_OPEN_PREV_RE.match(work):
        return FollowUpIntent(kind="open_previous", language=lang, reason="open_previous_target")
    if _FOLLOWUP_SEARCH_AGAIN_RE.match(work):
        return FollowUpIntent(kind="search_again", language=lang, reason="repeat_verified_search")
    if _FOLLOWUP_ANOTHER_RE.match(work):
        return FollowUpIntent(kind="another", language=lang, reason="another_followup")
    # Explicit YouTube, non-YouTube, unsupported sites, or browser+site-only commands
    # must NEVER leak browser/site names into a remembered-context search query.
    if parse_youtube_search_request(raw) is not None or _EXPLICIT_NON_YT_SITE_RE.search(work):
        return None
    if _looks_like_browser_or_site_only_command(work):
        return None
    if _LOCAL_SEARCH_EXCLUSION_RE.search(work):
        return None
    m_en = _FOLLOWUP_NEW_TOPIC_EN_RE.match(work)
    if m_en:
        q = _validate_siteless_query(m_en.group("query"))
        if q:
            return FollowUpIntent(kind="search_new_topic", language=lang, reason="contextual_new_topic", query=q)
    m_te = _FOLLOWUP_NEW_TOPIC_TE_RE.match(work)
    if m_te:
        q = _validate_siteless_query(m_te.group("query"))
        if q:
            return FollowUpIntent(kind="search_new_topic", language=lang, reason="contextual_new_topic", query=q)
    return None


def _localized_followup_msg(lang: LanguageTag, *, en: str, te: str, mixed: str) -> str:
    if lang == "te":
        return te
    if lang == "mixed":
        return mixed
    return en


def resolve_followup_intent(
    intent: FollowUpIntent,
    *,
    reply_lang: LanguageTag,
    memory_state: dict[str, Any] | None = None,
    task_checkpoint: dict[str, Any] | None = None,
    task: Any = None,
    memory_expired: bool = False,
) -> FollowUpResolution:
    """Resolve a `FollowUpIntent` strictly from validated memory & checkpoints (no guessing)."""
    mem = memory_state if isinstance(memory_state, dict) else {}
    ckpt = task_checkpoint if isinstance(task_checkpoint, dict) else {}
    lvr = mem.get("last_verified_result")
    has_verified_lvr = isinstance(lvr, dict) and lvr.get("verified") is True and lvr.get("ok") is True

    if intent.kind == "memory_delete_request":
        return FollowUpResolution(
            status="refuse_confirm_required",
            intent_kind=intent.kind,
            reason="explicit_ui_confirmation_required",
            message=_localized_followup_msg(
                reply_lang,
                en=(
                    "Deleting conversation memory requires explicit confirmation through the memory controls. "
                    "Nothing was deleted."
                ),
                te="మెమరీని తొలగించడానికి memory controls ద్వారా స్పష్టమైన నిర్ధారణ అవసరం. ఏమీ తొలగించలేదు.",
                mixed=(
                    "Memory delete cheyyadaniki memory controls dwara explicit confirmation kavali. "
                    "Em delete cheyyaledu."
                ),
            ),
        )

    if intent.kind == "continue":
        status_val = str(getattr(task, "status", "") or "").lower()
        if task is None or status_val not in ("active", "partial", "paused", "queued"):
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                reason="no_active_or_partial_task",
                message=_localized_followup_msg(
                    reply_lang,
                    en="There is no active or paused task to continue. What would you like me to do?",
                    te="కొనసాగించడానికి ప్రస్తుతం active లేదా paused టాస్క్ లేదు. ఏమి చేయాలో చెప్పండి.",
                    mixed="Continue cheyyadaniki ippati varaku active leda paused task ledu. Em cheyyalo cheppandi.",
                ),
            )
        tid = int(getattr(task, "id", 0))
        stage = str(ckpt.get("current_stage") or status_val)
        completed = ckpt.get("completed_actions") if isinstance(ckpt.get("completed_actions"), list) else []
        pending = ckpt.get("pending_actions") if isinstance(ckpt.get("pending_actions"), list) else []
        next_step = str(ckpt.get("next_safe_step") or "verify_state_before_continuing")
        done_n = sum(1 for a in completed if isinstance(a, dict) and a.get("verified") is True)
        mutating_pending = any(isinstance(a, dict) and a.get("mutating") is True for a in pending)
        suffix_en = (
            " I will not replay interrupted actions automatically; please verify the current app state first."
            if (status_val == "partial" or mutating_pending)
            else " Please confirm the target state before I proceed."
        )
        suffix_te = (
            " మధ్యలో ఆగిన చర్యలను నేను ఆటోమేటిక్‌గా మళ్ళీ రన్ చేయను; ముందుగా ప్రస్తుత యాప్ స్థితిని నిర్ధారించండి."
            if (status_val == "partial" or mutating_pending)
            else " కొనసాగించడానికి ముందు ప్రస్తుత స్థితిని నిర్ధారించండి."
        )
        suffix_mixed = (
            " Interrupted actions nenu automatic ga malli run cheyyanu; mundu current app state verify cheyyandi."
            if (status_val == "partial" or mutating_pending)
            else " Continue cheyyadaniki mundu current state confirm cheyyandi."
        )
        return FollowUpResolution(
            status="report_state",
            intent_kind=intent.kind,
            task_id=tid,
            reason=f"task_{status_val}",
            requires_fresh_check=True,
            message=_localized_followup_msg(
                reply_lang,
                en=(
                    f"Task #{tid} is currently {status_val} (stage: {stage}, verified steps: {done_n}, "
                    f"next safe step: {next_step}).{suffix_en}"
                ),
                te=(
                    f"టాస్క్ #{tid} ప్రస్తుతం {status_val} స్థితిలో ఉంది "
                    f"(దశ: {stage}, నిర్ధారించిన స్టెప్స్: {done_n}, తదుపరి సురక్షిత దశ: {next_step}).{suffix_te}"
                ),
                mixed=(
                    f"Task #{tid} ippudu {status_val} state lo undi "
                    f"(stage: {stage}, verified steps: {done_n}, next safe step: {next_step}).{suffix_mixed}"
                ),
            ),
        )

    if memory_expired and not has_verified_lvr:
        return FollowUpResolution(
            status="clarify",
            intent_kind=intent.kind,
            reason="expired_memory",
            message=_localized_followup_msg(
                reply_lang,
                en="My previous context expired, so please tell me which topic or target you mean.",
                te="ముందు సెషన్ సందర్భం గడువు ముగిసింది. ఏ విషయం లేదా టార్గెట్ కావాలో మళ్ళీ చెప్పండి.",
                mixed="Previous context expire ayindi, kabatti ae topic leda target kavalo malli cheppandi.",
            ),
        )

    if intent.kind == "open_previous":
        if not has_verified_lvr:
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                reason="missing_verified_target",
                message=_localized_followup_msg(
                    reply_lang,
                    en="I don't have a freshly verified previous target to open. Which item should I open?",
                    te="తెరవడానికి నిర్ధారించిన మునుపటి టార్గెట్ లేదు. ఏది తెరవాలో చెప్పండి.",
                    mixed="Open cheyyadaniki verified previous target ledu. Edi open cheyyalo cheppandi.",
                ),
            )
        kind = str(lvr.get("kind") or "")
        q = str(lvr.get("query") or "").strip()
        target_app = str(lvr.get("target_app") or "").strip()
        if kind == "youtube_results" and q:
            return FollowUpResolution(
                status="execute_search",
                intent_kind=intent.kind,
                query=q,
                browser_hint=target_app,
                target=str(lvr.get("site") or "www.youtube.com"),
                reason="reopen_verified_youtube_results",
                requires_fresh_check=True,
            )
        return FollowUpResolution(
            status="clarify",
            intent_kind=intent.kind,
            reason="ambiguous_or_unsupported_target",
            message=_localized_followup_msg(
                reply_lang,
                en="I can't safely reopen that previous target automatically. Which exact item or page do you mean?",
                te="ఆ మునుపటి టార్గెట్‌ను ఆటోమేటిక్‌గా సురక్షితంగా తెరవలేను. ఖచ్చితంగా ఏ పేజీ కావాలో చెప్పండి.",
                mixed="Aa previous target ni automatic ga safely open cheyyalenu. Exact ga ae page kavalo cheppandi.",
            ),
        )

    if intent.kind == "search_again":
        if not has_verified_lvr or str(lvr.get("kind") or "") != "youtube_results":
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                reason="no_previous_verified_query",
                message=_localized_followup_msg(
                    reply_lang,
                    en="I don't have a previous verified search to repeat. What would you like me to search for on YouTube?",
                    te="మళ్లీ వెతకడానికి మునుపటి నిర్ధారించిన సెర్చ్ లేదు. యూట్యూబ్‌లో ఏమి వెతకాలో చెప్పండి.",
                    mixed="Malli search cheyyadaniki verified previous query ledu. YouTube lo em search cheyyalo cheppandi.",
                ),
            )
        q = str(lvr.get("query") or "").strip()
        if not q:
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                reason="no_previous_verified_query",
                message=_localized_followup_msg(
                    reply_lang,
                    en="I don't have a previous verified query. What topic should I search for?",
                    te="మునుపటి నిర్ధారించిన సెర్చ్ విషయం లేదు. ఏ విషయం వెతకాలో చెప్పండి.",
                    mixed="Verified previous query ledu. Ae topic search cheyyalo cheppandi.",
                ),
            )
        return FollowUpResolution(
            status="execute_search",
            intent_kind=intent.kind,
            query=q,
            browser_hint=str(lvr.get("target_app") or "").strip(),
            target=str(lvr.get("site") or "www.youtube.com"),
            reason="repeat_verified_youtube_search",
            requires_fresh_check=True,
        )

    if intent.kind == "search_new_topic":
        new_q = (intent.query or "").strip()
        if not new_q:
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                reason="missing_new_query",
                message=_localized_followup_msg(
                    reply_lang,
                    en="What would you like me to search for, and on which site?",
                    te="ఏ విషయం వెతకాలో మరియు ఏ సైట్‌లో వెతకాలో చెప్పండి.",
                    mixed="Em topic search cheyyalo, ae site lo search cheyyalo cheppandi.",
                ),
            )
        if memory_expired:
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                query=new_q,
                reason="expired_memory",
                message=_localized_followup_msg(
                    reply_lang,
                    en="My previous context expired, so please tell me which topic or target you mean.",
                    te="ముందు సెషన్ సందర్భం గడువు ముగిసింది. ఏ విషయం లేదా టార్గెట్ కావాలో మళ్ళీ చెప్పండి.",
                    mixed="Previous context expire ayindi, kabatti ae topic leda target kavalo malli cheppandi.",
                ),
            )
        from .tools.browser import SUPPORTED_BROWSERS

        site = str(lvr.get("site") or "").strip().lower() if isinstance(lvr, dict) else ""
        target_app = str(lvr.get("target_app") or "").strip() if isinstance(lvr, dict) else ""
        kind = str(lvr.get("kind") or "") if isinstance(lvr, dict) else ""
        target_low = target_app.lower()
        target_supported = target_low in SUPPORTED_BROWSERS
        if (
            not has_verified_lvr
            or kind != "youtube_results"
            or site not in _SUPPORTED_SITE_HOSTS
            or not target_app
            or not target_supported
        ):
            reason = (
                "missing_verified_destination"
                if not has_verified_lvr
                else "missing_site_or_target"
                if (not site or not target_app)
                else "unsupported_or_ambiguous_destination"
            )
            return FollowUpResolution(
                status="clarify",
                intent_kind=intent.kind,
                query=new_q,
                reason=reason,
                message=_localized_followup_msg(
                    reply_lang,
                    en=f'Which site or browser should I search for "{new_q}"? For example, say "Search YouTube for {new_q}".',
                    te=f'"{new_q}" కోసం ఏ సైట్ లేదా బ్రౌజర్‌లో వెతకాలి? ఉదాహరణకు "యూట్యూబ్‌లో {new_q} వెతుకు" అని చెప్పండి.',
                    mixed=f'"{new_q}" kosam ae site leda browser lo search cheyyali? Example: "YouTube lo {new_q} search cheyyi".',
                ),
            )
        return FollowUpResolution(
            status="execute_search",
            intent_kind=intent.kind,
            query=new_q,
            browser_hint=target_app,
            target=site,
            reason="contextual_youtube_new_topic",
            requires_fresh_check=True,
        )

    # kind == "another": never invent a topic or pick an arbitrary result.
    if has_verified_lvr and str(lvr.get("kind") or "") == "youtube_results" and str(lvr.get("query") or "").strip():
        prev_q = str(lvr["query"]).strip()
        return FollowUpResolution(
            status="clarify",
            intent_kind=intent.kind,
            query=prev_q,
            reason="another_with_verified_context",
            message=_localized_followup_msg(
                reply_lang,
                en=(
                    f'Do you want a new topic instead of "{prev_q}", '
                    f'or another video result for "{prev_q}"?'
                ),
                te=f'"{prev_q}" బదులుగా వేరే కొత్త టాపిక్ వెతకాలా, లేక అదే విషయంలో మరో వీడియో కావాలా?',
                mixed=(
                    f'"{prev_q}" badulu vere kotha topic search cheyyala, '
                    f'leda ade topic lo inko video kavala?'
                ),
            ),
        )
    return FollowUpResolution(
        status="clarify",
        intent_kind=intent.kind,
        reason="another_no_context",
        message=_localized_followup_msg(
            reply_lang,
            en="What new topic or item would you like me to look up?",
            te="తర్వాత ఏ కొత్త టాపిక్ లేదా అంశాన్ని వెతకాలో చెప్పండి.",
            mixed="Next ae kotha topic leda item search cheyyalo cheppandi.",
        ),
    )


@dataclass(frozen=True)
class ResearchWorkflowIntent:
    """Typed EN/TE/Tenglish research-and-report workflow intent (Sprint 1.1)."""

    status: Literal["run", "ambiguous"]
    topic: str
    include_comparison: bool
    include_email_draft: bool
    save_report: bool
    language: LanguageTag
    reason: str = ""


@dataclass(frozen=True)
class ScopedResearchApproval:
    """Strict scoped approval decision for saving a proposed research report."""

    decision: Literal["approve", "deny", "bare_affirmative_insufficient", "scope_mismatch", "ambiguous"]
    reason: str
    language: LanguageTag


_RESEARCH_PLAN_ONLY_RE = re.compile(
    r"(?:\b(?:(?:make|create|draft|build|give(?:\s+me)?|write|outline|propose|prepare)\s+"
    r"(?:a\s+|an\s+|me\s+a\s+)?(?:step[- ]by[- ]step\s+|simple\s+|quick\s+|short\s+|clear\s+)?plan|"
    r"don'?t\s+(?:actually\s+)?(?:execute|run|save|create|write)|"
    r"do\s+not\s+(?:actually\s+)?(?:execute|run|save|create|write)|"
    r"explain\s+how\s+(?:to|you\s+would))\b|"
    r"\bplan\s+(?:ivvu|ivvandi|cheppu|cheppandi)\b|"
    r"ప్లాన్\s*(?:ఇవ్వు|ఇవ్వండి|చెప్పు|చెప్పండి)|"
    r"(?:చేయకు|చేయవద్దు|రన్\s*చేయకు|సేవ్\s*చేయకు))",
    re.I,
)
_RESEARCH_YT_ONLY_RE = re.compile(r"\b(?:youtube|youtu\.be|yt)\b|యూట్యూబ్|యుట్యూబ్", re.I)
_RESEARCH_VERB_RE = re.compile(
    r"(?:\bresearch(?:ing)?\b|\bcompare\b|\bcomparison\b|"
    r"\bresearch\s+(?:chesi|cheyyi|cheyi|chey|cheyandi|cheyyandi)\b|"
    r"పరిశోధించి|పరిశోధన|పోలికల|పోల్చి)",
    re.I,
)
_RESEARCH_REPORT_RE = re.compile(
    r"(?:\b(?:report|comparison(?:\s+report)?|summary\s+report|results?|notes?)\b|"
    r"\b(?:save|create|write)\s+(?:a\s+|the\s+|my\s+)?(?:comparison\s+)?(?:report|results?|summary|file)\b|"
    r"\b(?:report|results?)\s+(?:save|create|write|ready)\s+(?:cheyyi|cheyi|chey|cheyandi|cheyyandi)\b|"
    r"నివేదిక(?:ను|ని)?|ఫలితాలను|పోలికల\s*నివేదిక)",
    re.I,
)
_RESEARCH_SAVE_VERB_RE = re.compile(
    r"(?:\b(?:save|create|write|generate|export|prepare|store)\b|"
    r"\b(?:save|create|write|ready)\s+(?:cheyyi|cheyi|chey|cheyandi|cheyyandi)\b|"
    r"సేవ్|సృష్టించు|రాయి|తయారు)",
    re.I,
)
_RESEARCH_EMAIL_DRAFT_RE = re.compile(
    r"(?:\b(?:draft\s+(?:an?\s+)?email|email\s+draft|create\s+(?:an?\s+)?email\s+draft)\b|"
    r"\bemail\s+draft\s+(?:ready|create|chey\w*)\b|"
    r"ఇమెయిల్\s*డ్రాఫ్ట్)",
    re.I,
)
_RESEARCH_INFO_Q_RE = re.compile(
    r"^\s*(?:what(?:'s|\s+is|\s+are)|why|how(?:\s+(?:do|does|can|to|is))?|when|where|who|which|"
    r"explain|define|tell\s+me\s+(?:what|about|how))\b",
    re.I,
)
_VAGUE_RESEARCH_TOPICS = frozenset(
    {
        "",
        "it",
        "this",
        "that",
        "something",
        "anything",
        "everything",
        "topics",
        "topic",
        "things",
        "multiple sources",
        "sources",
        "three approaches",
        "approaches",
        "edaina",
        "edina",
        "edi",
        "ediaina",
        "oka topic",
        "ఏదైనా",
        "దీని",
        "దాని",
    }
)
_RESEARCH_SCOPE_MISMATCH_RE = re.compile(
    r"\b(?:send(?:\s+(?:the|this|an?)\s+(?:email|mail|message))?|delete|remove|erase|wipe|format|"
    r"pay|purchase|buy|upload|publish|post|share|quit|shutdown|/etc|/system|/library|/users/)\b|"
    r"(?:పంపు|పంపించు|డిలీట్|తొలగించు)",
    re.I,
)
_RESEARCH_BARE_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|fine|go\s+ahead|proceed|approve|approved|confirm|confirmed|"
    r"avunu|sare|cheyyi|cheyi|chey|అవును|సరే|చేయి|చెయ్యి)[.!।,\s]*$",
    re.I,
)
_RESEARCH_APPROVE_ACTION_RE = re.compile(
    r"(?:\b(?:save|write|create(?:\s+(?:the\s+)?(?:folder|draft))?|store|report|folder|draft|sources\.md|report\.md|comparison)\b|"
    r"\b(?:save\s+cheyyi|save\s+cheyi|save\s+chey|save\s+cheyandi|report\s+save|folder\s+create|draft\s+create)\b|"
    r"సేవ్|నివేదిక|ఫోల్డర్|డ్రాఫ్ట్)",
    re.I,
)
_RESEARCH_AFFIRM_WORD_RE = re.compile(
    r"(?:\b(?:yes|yeah|yep|ok|okay|sure|approve|approved|confirm|confirmed|proceed|go\s+ahead|"
    r"save|write|create|avunu|sare)\b|అవును|సరే|సేవ్\s*(?:చేయి|చెయ్యి|చేయండి))",
    re.I,
)
_RESEARCH_DENY_RE = re.compile(
    r"(?:\b(?:no|nope|nah|cancel|stop|abort|deny|reject|decline|don'?t(?:\s+save)?|do\s+not(?:\s+save)?|"
    r"never\s+mind|skip|vaddu|oddu|raddu|cheyyaku|cheyaku|cheyyoddu|aapu)\b|"
    r"వద్దు|వద్దండి|రద్దు|ఆపు|చేయకు|చేయవద్దు|కాదు|లేదు)",
    re.I,
)


def _clean_research_topic(raw: str) -> str:
    work = _YT_GREETING_RE.sub("", raw.strip()).strip()
    work = _YT_POLITE_RE.sub("", work).strip()
    work = re.sub(r"[.!।?,;:]+$", "", work).strip()
    # Strip trailing email-draft clause.
    work = re.sub(
        r"\s*(?:,?\s*\b(?:and\s+)?(?:draft\s+(?:an?\s+)?email|create\s+(?:an?\s+)?email\s+draft|email\s+draft)\b.*$)",
        "",
        work,
        flags=re.I,
    ).strip()
    # Strip trailing report-saving clauses (EN / Tenglish / Telugu).
    work = re.sub(
        r"\s*(?:,?\s*\band\s+(?:then\s+)?(?:save|create|write|generate|prepare|store)\b.*$)",
        "",
        work,
        flags=re.I,
    ).strip()
    work = re.sub(
        r"\s*\b(?:from|across|using)\s+(?:multiple|several|different|various)\s+(?:sources|websites|sites)\b.*$",
        "",
        work,
        flags=re.I,
    ).strip()
    work = re.sub(
        r"\s*\b(?:multiple|several|different|various)\s+(?:sources|websites|sites)\s+(?:nunchi|nundi)\b.*$",
        "",
        work,
        flags=re.I,
    ).strip()
    work = re.sub(
        r"\s*\b(?:research\s+(?:chesi|cheyyi|cheyi|chey|cheyandi|cheyyandi)|compare\s+(?:chesi|cheyyi|cheyi|chey))\b.*$",
        "",
        work,
        flags=re.I,
    ).strip()
    work = re.sub(r"\s*(?:gurinchi|గురించి)\s*.*$", "", work, flags=re.I).strip()
    work = re.sub(r"\s*(?:పరిశోధించి|పోలికల\s*నివేదికను|నివేదికను|సేవ్\s*చేయి).*$", "", work, flags=re.I).strip()
    # Strip leading imperative framing verbs.
    work = re.sub(
        r"^(?:can\s+you\s+|could\s+you\s+|please\s+)*(?:research|compare|investigate|analyze|study)\s+(?:about\s+|on\s+|the\s+)?",
        "",
        work,
        flags=re.I,
    ).strip()
    work = re.sub(r"^(?:about|on|for)\s+", "", work, flags=re.I).strip()
    work = re.sub(r"\s*(?:comparison\s+report|report|results?)\s*$", "", work, flags=re.I).strip()
    work = " ".join(work.split()).strip(" ,.-")
    return work[:160]


def parse_research_workflow_request(text: str) -> ResearchWorkflowIntent | None:
    """Parse explicit EN/TE/Tenglish multi-source research-and-report requests.

    Returns `None` for plan-only requests, YouTube-only searches, ordinary
    questions, and unrelated utterances so existing routes stay untouched.
    """
    raw = (text or "").strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    if _RESEARCH_PLAN_ONLY_RE.search(raw) or _RESEARCH_YT_ONLY_RE.search(raw):
        return None
    if raw.endswith("?") and not re.match(r"^(?:can|could|will|would)\s+you\s+(?:research|compare)\b", raw, re.I):
        return None
    if _RESEARCH_INFO_Q_RE.search(raw) and not _RESEARCH_SAVE_VERB_RE.search(raw):
        return None
    has_research = bool(_RESEARCH_VERB_RE.search(raw))
    has_report = bool(_RESEARCH_REPORT_RE.search(raw))
    if _RESEARCH_YT_ONLY_RE.search(raw) and not has_report:
        return None
    if _EMAIL_DRAFT_EXPLICIT_RE.search(raw) and not re.search(
        r"\b(?:save|create|write)\s+(?:a\s+|the\s+|my\s+)?(?:comparison\s+|detailed\s+)?(?:report|results?)\b|"
        r"\bresearch\s+(?:chesi|cheyyi|cheyi|chey)\b|పరిశోధించి",
        raw,
        re.I,
    ):
        return None
    if not (has_research and has_report):
        return None

    lang = detect_language(raw)
    topic = _clean_research_topic(raw)
    include_comparison = bool(re.search(r"\bcompar\w*\b|పోలిక|పోల్చి", raw, re.I))
    include_email_draft = bool(_RESEARCH_EMAIL_DRAFT_RE.search(raw))
    save_report = bool(_RESEARCH_SAVE_VERB_RE.search(raw) or has_report)

    if not topic or topic.lower() in _VAGUE_RESEARCH_TOPICS or len(topic) < 2:
        return ResearchWorkflowIntent(
            status="ambiguous",
            topic="",
            include_comparison=include_comparison,
            include_email_draft=include_email_draft,
            save_report=save_report,
            language=lang,
            reason="missing_research_topic",
        )
    return ResearchWorkflowIntent(
        status="run",
        topic=topic,
        include_comparison=include_comparison,
        include_email_draft=include_email_draft,
        save_report=save_report,
        language=lang,
        reason="explicit_research_report",
    )


def parse_scoped_research_approval(
    text: str,
    *,
    folder_name: str,
    report_filename: str = "report.md",
    sources_filename: str = "sources.md",
) -> ScopedResearchApproval:
    """Strictly validate scoped user approval for saving a research report.

    A bare affirmative (`yes`, `ok`, `avunu`, `అవును`) NEVER approves mutations.
    Mentions of unrelated actions (e.g. `send`, `delete`, other folders) fail
    closed with `decision="scope_mismatch"`.
    """
    raw = (text or "").strip()
    lang = detect_language(raw)
    if not raw or not any(ch.isalnum() for ch in raw):
        return ScopedResearchApproval("ambiguous", "empty_reply", lang)
    if raw.endswith("?"):
        return ScopedResearchApproval("ambiguous", "question_not_approval", lang)

    if _RESEARCH_DENY_RE.search(raw):
        return ScopedResearchApproval("deny", "explicit_deny", lang)
    if _RESEARCH_SCOPE_MISMATCH_RE.search(raw):
        return ScopedResearchApproval("scope_mismatch", "unrelated_or_disallowed_action", lang)

    low = raw.lower()
    folder_low = folder_name.strip().lower()
    report_low = report_filename.strip().lower()
    sources_low = sources_filename.strip().lower()

    # Check if user explicitly named a DIFFERENT absolute/relative folder path.
    if re.search(r"(?:^|\s)(?:/[a-z0-9._-]+|~/[a-z0-9._-]+)", low):
        if folder_low and folder_low not in low:
            return ScopedResearchApproval("scope_mismatch", "destination_mismatch", lang)

    if _RESEARCH_BARE_YES_RE.match(raw):
        return ScopedResearchApproval("bare_affirmative_insufficient", "bare_yes_not_scoped", lang)

    mentions_target = (
        (bool(folder_low) and folder_low in low)
        or (bool(report_low) and report_low in low)
        or (bool(sources_low) and sources_low in low)
    )
    mentions_action = bool(_RESEARCH_APPROVE_ACTION_RE.search(raw))
    has_affirm = bool(_RESEARCH_AFFIRM_WORD_RE.search(raw))
    if has_affirm and (mentions_target or mentions_action):
        return ScopedResearchApproval("approve", "scoped_approve", lang)
    return ScopedResearchApproval("ambiguous", "missing_scoped_action_or_destination", lang)


@dataclass(frozen=True)
class DocumentWorkflowIntent:
    """Typed EN/TE/Tenglish natural-language document workflow intent (Sprint 1.3)."""

    op: Literal["summarize", "analyze", "compare", "explain", "append_to_report"]
    language: LanguageTag
    target_language: Literal["auto", "en", "te", "mixed"] = "auto"
    file_hints: tuple[str, ...] = ()
    format_hint: str = ""
    folder_hint: str = ""
    use_recent_doc: bool = False
    reason: str = ""


_DOC_NOUN_RE = re.compile(
    r"(?:\b(?:pdf|docx?|txt|markdown|md|csv|json|yaml|yml|documents?|docs?|files?|report)\b|"
    r"పిడిఎఫ్|పీడీఎఫ్|డాక్యుమెంట్|డాక్యుమెంట్లు|ఫైల్|ఫైళ్ళు|నివేదిక)",
    re.I,
)
_DOC_FILE_REF_RE = re.compile(
    r"(?:(?:~|/)?[A-Za-z0-9_./-]*[A-Za-z0-9_-]+\.(?:pdf|docx?|txt|md|csv|tsv|json|yaml|yml))\b",
    re.I,
)
_DOC_FOLDER_HINT_RE = re.compile(
    r"\bin\s+(?:my\s+|the\s+)?(?P<folder>[A-Za-z0-9_-]{2,48})\s+folder\b|"
    r"\b(?P<folder_te>[A-Za-z0-9_-]{2,48})\s+folder\s+lo\b",
    re.I,
)
_DOC_APPEND_REPORT_RE = re.compile(
    r"(?:\b(?:add|append|include|save)\b.*\b(?:document|pdf|docx?|analysis|summary)\b.*\bresearch\s+report\b|"
    r"\b(?:document|pdf|docx?)\s+analysis\b.*\b(?:add|append|include)\b.*\breport\b|"
    r"\b(?:add|append)\b.*\breport\b|"
    r"\b(?:research\s+)?report\s+(?:ki|lo)\s+(?:add|append)\s+(?:cheyyi|cheyi|chey|cheyandi)\b|"
    r"(?:నివేదిక|రిపోర్ట్)\s*(?:లో|కి)\s*(?:యాడ్|జోడించు))",
    re.I,
)
_DOC_COMPARE_RE = re.compile(
    r"(?:\bcompare\b.*\b(?:two|both|these|documents?|docs?|pdfs?|docx?|files?)\b|"
    r"\b(?:two|both)\s+(?:documents?|docs?|pdfs?|docx?|files?)\b.*\bcompar\w*\b|"
    r"రెండు\s*(?:డాక్యుమెంట్లు|ఫైళ్ళు|డాక్యుమెంట్ల)\s*.*(?:పోల్చు|పోలిక))",
    re.I,
)
_DOC_SUMMARIZE_RE = re.compile(
    r"(?:\b(?:summarize|summary|sum\s+up|brief\s+of|tldr|tl;dr)\b|"
    r"\bread\s+(?:this|the|my)\s+(?:pdf|docx?|document|file)\b|"
    r"\bsummarize\s+(?:cheyyi|cheyi|chey|cheyandi)\b|"
    r"సారాంశం|చదివి\s*సారాంశం)",
    re.I,
)
_DOC_ANALYZE_RE = re.compile(
    r"(?:\b(?:analyze|analyse|analysis|review|inspect|extract\s+text(?:\s+from)?)\b|"
    r"\banalyze\s+(?:cheyyi|cheyi|chey|cheyandi)\b|"
    r"విశ్లేషించు|విశ్లేషణ)",
    re.I,
)
_DOC_EXPLAIN_FINDINGS_RE = re.compile(
    r"(?:\bexplain\s+(?:the\s+|these\s+)?(?:important|key|main)?\s*findings\b|"
    r"\b(?:important|key|main)\s+findings\b.*\b(?:explain|tell|telugu|tenglish|english)\b|"
    r"\b(?:pdf|docx?|document)\b.*\bfindings\b|"
    r"(?:ముఖ్యమైన|ప్రధాన)\s*(?:అంశాలను|విషయాలను|ఫలితాలను)\s*(?:వివరించు|చెప్పు))",
    re.I,
)
_DOC_TARGET_TE_RE = re.compile(r"\bin\s+telugu\b|\btelugu\s*lo\b|తెలుగులో", re.I)
_DOC_TARGET_MIXED_RE = re.compile(r"\bin\s+tenglish\b|\btenglish\s*lo\b|టెంగ్లిష్\s*లో", re.I)
_DOC_TARGET_EN_RE = re.compile(r"\bin\s+english\b|\benglish\s*lo\b|ఇంగ్లీష్\s*లో", re.I)


def parse_document_workflow_request(text: str) -> DocumentWorkflowIntent | None:
    """Parse EN/TE/Tenglish natural-language document workflows without stealing web/YT/plan-only turns."""
    raw = (text or "").strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    if _RESEARCH_PLAN_ONLY_RE.search(raw) or _RESEARCH_YT_ONLY_RE.search(raw):
        return None
    if _RESEARCH_YT_ONLY_RE.search(raw) and not _DOC_FILE_REF_RE.search(raw):
        return None

    lang = detect_language(raw)
    tlang: Literal["auto", "en", "te", "mixed"] = "auto"
    if _DOC_TARGET_MIXED_RE.search(raw):
        tlang = "mixed"
    elif _DOC_TARGET_TE_RE.search(raw):
        tlang = "te"
    elif _DOC_TARGET_EN_RE.search(raw):
        tlang = "en"

    file_hints = tuple(dict.fromkeys(m.group(0) for m in _DOC_FILE_REF_RE.finditer(raw)))
    fm = _DOC_FOLDER_HINT_RE.search(raw)
    folder_hint = (fm.group("folder") or fm.group("folder_te") or "").strip() if fm else ""

    format_hint = ""
    if re.search(r"\bpdf\b|పిడిఎఫ్|పీడీఎఫ్", raw, re.I):
        format_hint = ".pdf"
    elif re.search(r"\bdocx?\b", raw, re.I):
        format_hint = ".docx"
    elif re.search(r"\bmarkdown\b|\b\.md\b", raw, re.I):
        format_hint = ".md"
    elif re.search(r"\b\.txt\b|\btext\s+file\b", raw, re.I):
        format_hint = ".txt"
    elif re.search(r"\b\.csv\b|\bcsv\s+file\b", raw, re.I):
        format_hint = ".csv"
    elif re.search(r"\b\.json\b|\bjson\s+file\b", raw, re.I):
        format_hint = ".json"
    elif re.search(r"\b\.ya?ml\b|\byaml\s+file\b", raw, re.I):
        format_hint = ".yaml"

    has_doc_ref = bool(file_hints or _DOC_NOUN_RE.search(raw))
    use_recent = bool(re.search(r"\b(?:this|the|that|these)\b|ఈ|ఆ", raw, re.I)) and not file_hints and not folder_hint

    if _DOC_APPEND_REPORT_RE.search(raw) and (
        re.search(r"\b(?:document|pdf|docx?|analysis|summary)\b|డాక్యుమెంట్|విశ్లేషణ", raw, re.I)
    ):
        return DocumentWorkflowIntent(
            op="append_to_report",
            language=lang,
            target_language=tlang,
            file_hints=file_hints,
            format_hint=format_hint,
            folder_hint=folder_hint,
            use_recent_doc=True,
            reason="append_document_analysis_to_report",
        )
    if _DOC_COMPARE_RE.search(raw) and (has_doc_ref or len(file_hints) >= 2):
        # Never hijack web research "compare AI automation platforms and save report".
        if re.search(r"\bresearch\b|పరిశోధించి", raw, re.I) and not file_hints:
            return None
        return DocumentWorkflowIntent(
            op="compare",
            language=lang,
            target_language=tlang,
            file_hints=file_hints,
            format_hint=format_hint,
            folder_hint=folder_hint,
            use_recent_doc=False,
            reason="compare_local_documents",
        )
    if _DOC_EXPLAIN_FINDINGS_RE.search(raw):
        return DocumentWorkflowIntent(
            op="explain",
            language=lang,
            target_language=tlang,
            file_hints=file_hints,
            format_hint=format_hint,
            folder_hint=folder_hint,
            use_recent_doc=True,
            reason="explain_document_findings",
        )
    if _DOC_SUMMARIZE_RE.search(raw) and has_doc_ref:
        return DocumentWorkflowIntent(
            op="summarize",
            language=lang,
            target_language=tlang,
            file_hints=file_hints,
            format_hint=format_hint,
            folder_hint=folder_hint,
            use_recent_doc=use_recent,
            reason="summarize_local_document",
        )
    if _DOC_ANALYZE_RE.search(raw) and has_doc_ref:
        return DocumentWorkflowIntent(
            op="analyze",
            language=lang,
            target_language=tlang,
            file_hints=file_hints,
            format_hint=format_hint,
            folder_hint=folder_hint,
            use_recent_doc=use_recent,
            reason="analyze_local_document",
        )
    return None


@dataclass(frozen=True)
class EmailDraftIntent:
    """Typed EN/TE/Tenglish explicit draft-only email preparation intent (Sprint 1.4)."""

    source_kind: Literal["research", "document", "workflow"]
    to: tuple[str, ...] = ()
    include_report_location: bool = False
    language: LanguageTag = "en"
    reason: str = ""


_EMAIL_DRAFT_EXPLICIT_RE = re.compile(
    r"(?:\b(?:prepare|draft|compose|create|write)\s+(?:an?\s+)?(?:email(?:\s+draft)?|mail\s+draft)\b|"
    r"\bemail\s+draft\s+(?:ready|create|prepare|save)\s*(?:cheyyi|cheyi|chey|cheyandi)?\b|"
    r"ఇమెయిల్\s*డ్రాఫ్ట్\s*(?:తయారు|సిద్ధం|చేయి|చేయండి))",
    re.I,
)
_EMAIL_LITERAL_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_EMAIL_SEND_WITHOUT_DRAFT_RE = re.compile(r"\bsend\s+(?:an?\s+)?(?:email|mail)\b|ఇమెయిల్\s*పంపు", re.I)


def parse_email_draft_request(text: str) -> EmailDraftIntent | None:
    """Parse explicit EN/TE/Tenglish draft-only email requests (never parses send requests)."""
    raw = (text or "").strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    if _RESEARCH_PLAN_ONLY_RE.search(raw) or _RESEARCH_YT_ONLY_RE.search(raw):
        return None
    if _RESEARCH_YT_ONLY_RE.search(raw) and "draft" not in raw.lower():
        return None
    if _EMAIL_SEND_WITHOUT_DRAFT_RE.search(raw) and "draft" not in raw.lower():
        return None
    if not _EMAIL_DRAFT_EXPLICIT_RE.search(raw):
        return None
    # If user explicitly asked to run a full web research report + draft email in one turn,
    # let `parse_research_workflow_request()` own that combined turn.
    if parse_research_workflow_request(raw) is not None:
        return None

    lang = detect_language(raw)
    to = tuple(dict.fromkeys(_EMAIL_LITERAL_ADDR_RE.findall(raw)))[:5]
    include_loc = bool(re.search(r"\b(?:location|path|folder|link|where\s+it\s+is)\b|లొకేషన్|పాత్", raw, re.I))
    if re.search(r"\b(?:document|pdf|docx?|file)\b|డాక్యుమెంట్|పిడిఎఫ్", raw, re.I):
        source_kind: Literal["research", "document", "workflow"] = "document"
    elif re.search(r"\b(?:research|report|comparison)\b|పరిశోధన|నివేదిక", raw, re.I):
        source_kind = "research"
    else:
        source_kind = "workflow"
    return EmailDraftIntent(
        source_kind=source_kind,
        to=to,
        include_report_location=include_loc,
        language=lang,
        reason=f"prepare_email_draft_{source_kind}",
    )


@dataclass(frozen=True)
class JobApplicationIntent:
    """Typed EN/TE/Tenglish government job application entry intent (Sprint 1.5)."""

    op: Literal["apply", "find_jobs", "complete_form"]
    language: LanguageTag
    reason: str = ""


_JOB_APP_RE = re.compile(
    r"(?:\b(?:government|govt|sarkari)\s+jobs?\b|"
    r"\bjob\s+application\b|"
    r"\bapply\s+for\s+(?:a\s+)?(?:government|govt)\s+job\b|"
    r"\bapplication\s+form\s+fill\b|"
    r"\bsuitable\s+(?:government|govt)\s+jobs?\b|"
    r"ప్రభుత్వ\s*ఉద్యోగ|ఉద్యోగ\s*దరఖాస్తు|దరఖాస్తు\s*ఫారమ్)",
    re.I,
)


def parse_job_application_request(text: str) -> JobApplicationIntent | None:
    """Parse explicit EN/TE/Tenglish government job application requests (excludes plan-only)."""
    raw = (text or "").strip()
    if not raw or not any(ch.isalnum() for ch in raw):
        return None
    if _RESEARCH_PLAN_ONLY_RE.search(raw) or _RESEARCH_YT_ONLY_RE.search(raw):
        return None
    if not _JOB_APP_RE.search(raw):
        return None
    lang = detect_language(raw)
    if re.search(r"\b(?:form\s+fill|complete\s+(?:this\s+)?(?:job\s+)?application)\b|ఫారమ్\s*నింప", raw, re.I):
        op: Literal["apply", "find_jobs", "complete_form"] = "complete_form"
    elif re.search(r"\b(?:find|search|suitable|qualifications?)\b|కనుగొను|అర్హతలకు", raw, re.I):
        op = "find_jobs"
    else:
        op = "apply"
    return JobApplicationIntent(op=op, language=lang, reason=f"govt_job_{op}")


_JOB_STATUS_RE = re.compile(
    r"(?:\b(?:status|progress|where\s+are\s+we|what\s+step|ekkada\s+undi|entha\s+ayindi|paristiti)\b|స్థితి|ఎక్కడ\s+ఉంది|ప్రోగ్రెస్)",
    re.I,
)
_JOB_CANCEL_RE = re.compile(
    r"(?:\b(?:cancel|abort|stop\s+(?:the\s+)?(?:job|application)|quit\s+application|aapey|raddu|vaddu)\b|రద్దు|వద్దు|ఆపెయ్)",
    re.I,
)
_JOB_GUIDE_DONE_RE = re.compile(
    r"(?:\b(?:done|completed|finished|complete\s+(?:chesanu|ayindi)|chesanu|tick\s+chesanu|captcha\s+done|otp\s+done|i\s+(?:did|completed|ticked|finished)\s+it|ready\s+now)\b|"
    r"పూర్తి\s*చేశాను|టిక్\s*చేశాను|అయిపోయింది|పూర్తయింది|చేశాను)",
    re.I,
)
_JOB_BARE_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|ok|okay|sure|fine|go\s+ahead|proceed|continue|avunu|sare|cheyyi|cheyandi|అవును|సరే|చేయి|చేయండి)[.!,\s]*$",
    re.I,
)
_JOB_DENY_RE = re.compile(
    r"\b(?:no|nope|don'?t|do\s+not|stop|cancel|deny|reject|decline|vaddu|kaadu|kadu|వద్దు|కాదు|రద్దు)\b",
    re.I,
)
_JOB_FILL_VERB_RE = re.compile(r"\b(?:fill|type|populate|enter)\b|నింపు|నింపండి", re.I)
_JOB_UPLOAD_VERB_RE = re.compile(r"\b(?:upload|attach)\b|అప్[‌\s]*లోడ్", re.I)
_JOB_PAY_VERB_RE = re.compile(r"\b(?:pay|payment|fee|inr|rs\.?)\b|చెల్లించు|చెల్లింపు|ఫీజు", re.I)
_JOB_SUBMIT_VERB_RE = re.compile(r"\b(?:submit|final\s+submit)\b|సమర్పించు|సమర్పించండి", re.I)
_JOB_ORDINAL_MAP: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:1|first|one|1st|modati|okati|oka)\b|మొదటి|ఒకటి", re.I), 0),
    (re.compile(r"\b(?:2|second|two|2nd|rendava|rendu)\b|రెండవ|రెండు", re.I), 1),
    (re.compile(r"\b(?:3|third|three|3rd|moodava|moodu)\b|మూడవ|మూడు", re.I), 2),
)
_DOMAIN_IN_TEXT_RE = re.compile(r"\b([a-z0-9-]+(?:\.[a-z0-9-]+)+)\b", re.I)


def is_job_status_query(text: str) -> bool:
    return bool(_JOB_STATUS_RE.search((text or "").strip()))


def is_job_cancel_request(text: str) -> bool:
    return bool(_JOB_CANCEL_RE.search((text or "").strip()))


def is_guide_mode_completion(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or _JOB_DENY_RE.search(raw):
        return False
    return bool(_JOB_GUIDE_DONE_RE.search(raw))


def parse_job_workflow_approval(
    text: str,
    *,
    expected_purpose: str,
    target_domain: str,
    amount_inr: int = 0,
) -> Literal["approve", "deny", "bare_yes", "scope_mismatch", "unclear"]:
    """Strictly scoped EN/TE/Tenglish approval matcher for job workflow steps."""
    raw = (text or "").strip()
    if not raw:
        return "unclear"
    if _JOB_DENY_RE.search(raw):
        return "deny"
    if _JOB_BARE_YES_RE.match(raw):
        return "bare_yes"

    has_fill = bool(_JOB_FILL_VERB_RE.search(raw))
    has_upload = bool(_JOB_UPLOAD_VERB_RE.search(raw))
    has_pay = bool(_JOB_PAY_VERB_RE.search(raw))
    has_submit = bool(_JOB_SUBMIT_VERB_RE.search(raw))

    # Reject domain mismatch whenever the user explicitly names a host/domain (ignore document filenames).
    _file_exts = (".pdf", ".png", ".jpg", ".jpeg", ".doc", ".docx", ".txt", ".md", ".csv")
    norm_target = target_domain.strip().lower().removeprefix("www.")
    named_domains = [m.group(1).lower().removeprefix("www.") for m in _DOMAIN_IN_TEXT_RE.finditer(raw)]
    if named_domains and norm_target:
        real_doms = [
            d
            for d in named_domains
            if any(ch.isalpha() for ch in d) and not any(d.endswith(ext) for ext in _file_exts)
        ]
        if real_doms and all(d != norm_target and not d.endswith("." + norm_target) for d in real_doms):
            return "scope_mismatch"

    if expected_purpose == "job_form_fill":
        if has_pay or has_submit or has_upload:
            return "scope_mismatch"
        return "approve" if has_fill else "unclear"
    if expected_purpose == "document_upload":
        if has_pay or has_submit or has_fill:
            return "scope_mismatch"
        return "approve" if has_upload else "unclear"
    if expected_purpose == "application_fee_payment":
        if has_submit or has_fill or has_upload:
            return "scope_mismatch"
        if has_pay:
            if amount_inr > 0 and re.search(r"\b(?:inr|rs\.?|rupees?)\s*(\d+)\b", raw, re.I):
                m_amt = re.search(r"\b(?:inr|rs\.?|rupees?)\s*(\d+)\b", raw, re.I)
                if m_amt and int(m_amt.group(1)) != amount_inr:
                    return "scope_mismatch"
            return "approve"
        return "unclear"
    if expected_purpose == "final_application_submission":
        if has_pay or has_fill or has_upload:
            return "scope_mismatch"
        return "approve" if has_submit else "unclear"
    return "unclear"


def parse_job_vacancy_selection(text: str, notifications: list[Any]) -> str | None:
    """Resolve user vacancy choice by exact job_id, title substring, or EN/TE/Tenglish ordinal."""
    raw = (text or "").strip()
    if not raw or not notifications:
        return None
    low = raw.lower()
    for n in notifications:
        jid = str(getattr(n, "job_id", "") or "")
        if jid and jid.lower() in low:
            return jid
    for n in notifications:
        title = str(getattr(n, "title", "") or "").lower()
        if title and len(title) >= 4 and title in low:
            return str(getattr(n, "job_id", ""))
    for pat, idx in _JOB_ORDINAL_MAP:
        if pat.search(raw) and 0 <= idx < len(notifications):
            return str(getattr(notifications[idx], "job_id", ""))
    if len(notifications) == 1 and re.search(r"\b(?:this\s+one|select\s+it|that\s+one|idi|daani)\b|దీన్ని|ఇది", raw, re.I):
        return str(getattr(notifications[0], "job_id", ""))
    return None


__all__ = [
    "DocumentWorkflowIntent",
    "EmailDraftIntent",
    "FollowUpIntent",
    "FollowUpResolution",
    "JobApplicationIntent",
    "PendingClarification",
    "ResearchWorkflowIntent",
    "ScopedResearchApproval",
    "SearchClarificationSlots",
    "VoiceCommandProposal",
    "VoiceConfirmationIntent",
    "VoiceContext",
    "WindowRef",
    "YouTubeSearchIntent",
    "is_guide_mode_completion",
    "is_job_cancel_request",
    "is_job_status_query",
    "map_voice_command",
    "parse_browser_choice",
    "parse_document_workflow_request",
    "parse_email_draft_request",
    "parse_followup_intent",
    "parse_job_application_request",
    "parse_job_vacancy_selection",
    "parse_job_workflow_approval",
    "parse_research_workflow_request",
    "parse_scoped_research_approval",
    "parse_search_clarification_answer",
    "parse_voice_confirmation",
    "parse_youtube_search_request",
    "resolve_followup_intent",
    "summarize_youtube_utterance_structure",
]
