import re

EXOPLANET_KEYWORDS = [
    "exoplanet", "planet", "orbit", "star", "habitable", "kepler", "tess",
    "mass", "radius", "distance", "temperature", "discovery"
]

JOURNEY_KEYWORDS = [
    "journey", "travel", "mission", "spacecraft", "roki", "explore",
    "galaxy", "universe", "cosmos", "adventure"
]

def is_in_domain(question: str) -> bool:
    q = question.lower()
    for kw in EXOPLANET_KEYWORDS + JOURNEY_KEYWORDS:
        if re.search(rf"\b{kw}\b", q):
            return True
    return False

FALLBACK = "i can not understand what do you say it is seems that it out of my life style"
