"""Name generation for synthetic entities.

Clean-room implementation: our own prompt and our own deterministic
fallback (syllable-combined fictional names) so the programmatic stages
run without an LLM. LLM mode uses the harness's ChatCompletionsClient
(OpenAI-compatible; defaults to DeepSeek via .env DEEPSEEK_API_KEY).
"""

import itertools
import json
import random

_NAME_SYLLABLES_1 = ["Ael", "Bryn", "Cael", "Drae", "Elys", "Fenn", "Gael", "Hale", "Ilyr", "Jor",
                     "Kael", "Lior", "Myr", "Nym", "Ora", "Pry", "Quen", "Rho", "Syl", "Tae",
                     "Umb", "Vex", "Wyn", "Xan", "Ysol", "Zeph", "Ast", "Bel", "Cor", "Dun",
                     "Em", "Fir", "Glo", "Hel", "Isk", "Jas", "Kor", "Lun", "Mor", "Nyx"]
_NAME_SYLLABLES_2 = ["dar", "dor", "fen", "gar", "hel", "ion", "kai", "lan", "mar", "neth",
                     "ore", "pen", "quar", "ris", "sae", "tan", "und", "var", "win", "xus",
                     "yar", "zel", "ara", "ben", "cin", "dra", "eth", "fal", "gon", "hae",
                     "ira", "jen", "kal", "lea", "mos", "nir", "ora", "pia", "qua", "ren"]
_NAME_SUFFIXES_PERSON = ["ov", "ski", "ton", "berg", "sen", "ova", "well", "ford", "wick", "more"]
_NAME_SUFFIXES_CITY = ["ton", "ville", "burg", "field", "port", "haven", "grad", "vale", "mere", "cliff"]
_NAME_SUFFIXES_COUNTRY = ["ia", "land", "stan", "nia", "dor", "ria", "mark", "ven", "ora", "dia"]


def _syllable_name(rng: random.Random, suffixes=None):
    base = rng.choice(_NAME_SYLLABLES_1) + rng.choice(_NAME_SYLLABLES_2).rstrip("aeiou") + rng.choice(_NAME_SYLLABLES_2)
    if suffixes and rng.random() < 0.6:
        base += rng.choice(suffixes)
    return base


SUFFIX_BY_TYPE = {
    "person": _NAME_SUFFIXES_PERSON,
    "city": _NAME_SUFFIXES_CITY,
    "country": _NAME_SUFFIXES_COUNTRY,
    "university": None,
    "company": None,
}


def generate_names(entity_type: str, count: int, *, seed: int = 42, client=None) -> list:
    """Return ``count`` unique names for the entity type.

    Uses the LLM client when provided (JSON ``{"names": [...]}``
    response); falls back to deterministic syllable-combined names
    (also used to top up when the LLM returns fewer names).
    """
    rng = random.Random(seed)
    names = []

    if client is not None:
        try:
            from experiments.searchgym_pipeline.llm_stages import run_on_loop

            prompt = (
                f"Generate {count} distinct fictional {entity_type} names for a synthetic knowledge "
                "graph. The names must sound plausible but must not be real-world names of people, "
                "places or organizations. Reply with a JSON object with a single key 'names' "
                "holding an array of strings."
            )

            async def _call():
                from search_harness.llm import Message

                response = await client.chat(
                    messages=[Message.system("You are a creative name generator."), Message.user(prompt)]
                )
                return response.content

            raw = run_on_loop(_call())
            data = json.loads(raw)
            names = [str(n).strip() for n in data.get("names", []) if str(n).strip()]
        except Exception as exc:  # LLM unavailable/crashed: fall through to procedural names
            print(f"[searchgym-pipeline] LLM name generation failed ({exc}); using procedural fallback")

    seen = set(names)
    attempts = 0
    while len(names) < count and attempts < count * 50:
        attempts += 1
        name = _syllable_name(rng, SUFFIX_BY_TYPE[entity_type])
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names[:count]


def _all_names_unique(names_by_type: dict) -> bool:
    seen = set()
    for names in names_by_type.values():
        for name in names:
            if name in seen:
                return False
            seen.add(name)
    return True


def generate_all_names(quantities: dict, *, seed: int = 42, client=None) -> dict:
    """Generate names for every entity type, keeping cross-type uniqueness."""
    names_by_type = {}
    for entity_type, count in quantities.items():
        names_by_type[entity_type] = generate_names(entity_type, count, seed=seed + hash(entity_type) % 1000, client=client)

    # cross-category dedup: regenerate colliding names
    used = set()
    for entity_type, names in names_by_type.items():
        deduped = []
        for name in names:
            while name in used:
                name = name + "_x"
            used.add(name)
            deduped.append(name)
        names_by_type[entity_type] = deduped
    assert _all_names_unique(names_by_type)
    return names_by_type
