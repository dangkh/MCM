"""Item attributes read from the metadata with fixed rules (no LLM): creator, series, genre,
style, platform and item type."""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

# Aspects by dataset kind, in a fixed order (the order of the relational features).
ASPECTS = {
    "video": ("platform", "series", "creator", "genre", "item type"),
    "music": ("creator", "genre", "style"),
    "generic": ("creator", "series", "genre"),
}

PLATFORMS = (  # the first match wins: specific names before generic ones
    ("PlayStation 5", r"playstation 5|\bps5\b"), ("PlayStation 4", r"playstation 4|\bps4\b"),
    ("PlayStation 3", r"playstation 3|\bps3\b"), ("PlayStation 2", r"playstation 2|\bps2\b"),
    ("PS Vita", r"\bvita\b"), ("PSP", r"\bpsp\b"),
    ("PlayStation", r"\bpsone\b|\bps1\b|playstation(?! [2-5]| vita| portable)"),
    ("Xbox One", r"xbox one"), ("Xbox 360", r"xbox 360|\b360\b"), ("Xbox", r"\bxbox\b"),
    ("Nintendo Switch", r"nintendo switch|\bswitch\b"), ("Wii U", r"wii u\b"), ("Wii", r"\bwii\b"),
    ("Nintendo 3DS", r"\b3ds\b"), ("Nintendo DS", r"nintendo ds|\bdsi\b|\bnds\b|\bds\b"),
    ("GameCube", r"gamecube"), ("Nintendo 64", r"nintendo 64|\bn64\b"), ("SNES", r"\bsnes\b|super nintendo"),
    ("NES", r"\bnes\b"), ("Game Boy Advance", r"game ?boy advance|\bgba\b"), ("Game Boy", r"game ?boy"),
    ("Sega Genesis", r"sega genesis|\bgenesis\b|mega drive"), ("Sega Saturn", r"sega saturn"),
    ("Dreamcast", r"dreamcast"), ("Atari", r"\batari\b"), ("Neo Geo", r"neo ?geo"),
    ("PC", r"\bpc\b|windows|\bmac\b|steam|online game code|\bdownload\b"),
)
GAME_GENRES = (
    ("RPG", r"\brpg\b|role[- ]playing"), ("shooter", r"shooter|\bfps\b|first[- ]person"),
    ("racing", r"racing|\brace\b|kart\b"),
    ("sports", r"\bnba\b|\bnfl\b|\bnhl\b|\bmlb\b|fifa|madden|soccer|football|basketball|baseball|hockey|"
               r"golf|tennis|skate"),
    ("fighting", r"fighting game|street fighter|tekken|mortal kombat|smash bros"),
    ("strategy", r"strategy|tower defense|\brts\b|tactic"), ("puzzle", r"puzzle|hidden object|match[- ]3|mahjong"),
    ("simulation", r"simulat|tycoon|farm"), ("platformer", r"platformer|side[- ]scroll"),
    ("horror", r"horror|survival|zombie"), ("action-adventure", r"adventure|action"),
)
ITEM_TYPES = (
    ("in-game currency / DLC", r"cash card|points card|\bpoints\b|currency|gift card|\bdlc\b|season pass|"
                               r"expansion|add-on"),
    ("skin / case", r"\bskin|decal|sticker|\bcase\b|shell|cover|protector|sleeve|\bbag\b"),
    ("controller / input device", r"controller|gamepad|joystick|\bwheel\b|remote|\bmouse\b|keyboard|headset|"
                                  r"headphone|\bpad\b|nunchuk|thumb grip|\bgrip"),
    ("charger / cable", r"charg|battery|adapter|cable|\bdock\b|power supply"),
    ("console", r"\bconsole\b|system bundle"),
)
# Category nodes that name a shop section, not a genre.
SHOP_CATEGORIES = ("today's deals", "autorip", "vinyl store", "cd rarities", "imports", "rhino records",
                   "universal music group", "cds $", "cds under", "general")
ROMAN = {"ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"}


def _flatten(x: Any) -> List[str]:
    out: List[str] = []
    for v in x if isinstance(x, list) else [x]:
        out += _flatten(v) if isinstance(v, list) else ([str(v)] if v is not None else [])
    return out


def _first_match(table: Sequence[Tuple[str, str]], text: str) -> Optional[str]:
    return next((name for name, pattern in table if re.search(pattern, text)), None)


def series_key(title: str) -> Optional[str]:
    """Up to two leading words, without a sequel number ("Halo 4" -> "halo")."""
    t = re.sub(r"[\(\[].*?[\)\]]", " ", title.lower())
    t = re.split(r" - |:", t)[0]
    words = re.sub(r"[^a-z0-9 ]", "", t.replace("'", "")).split()
    while words and words[0] in ("the", "a", "an"):
        words = words[1:]
    out = []
    for i, w in enumerate(words[:2]):
        if i and (any(ch.isdigit() for ch in w) or w in ROMAN):
            break
        out.append(w)
    return " ".join(out) or None


def _artist_from_description(title: str, descriptions: Iterable[str]) -> Optional[str]:
    t = title.lower().strip()
    for d in descriptions:
        d = d.strip()
        if not d or len(d) > 150:
            continue
        if " ~ " in d:
            return d.split(" ~ ")[0].strip() or None
        if t and d.lower().startswith(t + " by "):
            return d[len(t) + 4:].strip(" .") or None
        if t and " - " in d and t in d.lower():
            head = d.split(" - ")[0].strip()
            if head and head.lower() != t:
                return head
    return None


def describe(item: Dict[str, Any], kind: str) -> Dict[str, Optional[str]]:
    """Attribute values of one item (None = unknown), lower-cased."""
    title = str(item.get("title") or item.get("name") or "").replace("&amp;", "&")
    descriptions = _flatten(item.get("description") or [])
    creator = str(item.get("brand") or item.get("artist") or item.get("author") or "").strip() \
        or _artist_from_description(title, descriptions)
    if creator and creator.lower() in ("unknown", "various artists", "various", "n/a"):
        creator = None
    out = {"creator": creator, "series": series_key(title) if title else None}
    if kind == "video":
        head = " ".join(descriptions)[:400].lower()
        item_type = _first_match(ITEM_TYPES, title.lower())
        out["platform"] = _first_match(PLATFORMS, title.lower()) or _first_match(PLATFORMS, head)
        out["genre"] = _first_match(GAME_GENRES, title.lower() + " " + head)
        out["item type"] = item_type            # None = a game; a game after games carries no information
        if item_type:
            out["series"] = None                # the title head of an accessory ("xbox one ...") is not a series
    else:
        categories = [c.replace("&amp;", "&")
                      for c in _flatten(item.get("category") or item.get("categories") or item.get("main_cat") or [])
                      if c and c.lower() != "nan"]
        genres = [c for c in categories[1:] if not any(n in c.lower() for n in SHOP_CATEGORIES)]
        out["genre"] = genres[0] if genres else None
        out["style"] = genres[-1] if len(genres) > 1 else None
    return {a: (out.get(a) or "").strip().lower() or None for a in ASPECTS[kind]}


def values(value: Optional[str]) -> FrozenSet[str]:
    """A '|' in a value separates several values."""
    return frozenset(v.strip() for v in value.split("|") if v.strip()) if value else frozenset()
