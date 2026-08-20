"""Node construction for the synthetic KG.

Clean-room reimplementation of SearchGym's node-building stage
(arXiv:2601.14615). Deterministic given a seed; no LLM required.
"""

import random

from experiments.searchgym_pipeline.schema import (
    OPTIONAL_PROBABILITY,
    POST_ABSTRACT_RELATIONS,
    SCHEMA,
    VALUE_TYPE_LABELS,
)

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
LANGUAGES = ["Bralic", "Korvan", "Mivrish", "Selkar", "Dovan", "Tyralan", "Fenric",
             "Umbran", "Qarvel", "Hestian", "Loriun", "Narvish", "Xyli", "Corvae",
             "Astelan", "Mavrian", "Eldor", "Thalwen", "Vessan", "Pyrolic"]


def _unique_int(rng: random.Random, low: int, high: int, used: set) -> int:
    while True:
        value = rng.randint(low, high)
        if value not in used:
            used.add(value)
            return value


def _value_dict(name, type_label):
    return {"name": name, "type": type_label}


def _entity_dict(target_node):
    return {"name": target_node["name"], "type": target_node["node_type"], "node_id": target_node["node_id"]}


def _roll_optional(rng, attr):
    return rng.random() < OPTIONAL_PROBABILITY.get(attr, 0.5)


def _pick_abstract_attributes(rng, attributes):
    """Snapshot ~50% of the current attributes (before relationship
    attributes are attached) as the abstract-visible set."""
    keys = list(attributes.keys())
    rng.shuffle(keys)
    return sorted(keys[: (len(keys) + 1) // 2])


def build_country_nodes(names, rng, used_values):
    nodes = []
    for i, name in enumerate(names):
        node = {"node_id": f"country_{i}", "node_type": "Country", "name": name, "attributes": {}}
        attrs = node["attributes"]
        attrs["population"] = _value_dict(_unique_int(rng, 100_000_000, 1_000_000_000, used_values["population"]), VALUE_TYPE_LABELS["population"])
        attrs["gdp"] = _value_dict(_unique_int(rng, 1_000_000_000_000, 10_000_000_000_000, used_values["gdp"]), VALUE_TYPE_LABELS["gdp"])
        attrs["official_language"] = _value_dict(rng.choice(LANGUAGES), VALUE_TYPE_LABELS["official_language"])
        attrs["total_area"] = _value_dict(_unique_int(rng, 100_000_000, 1_000_000_000_000, used_values["total_area"]), VALUE_TYPE_LABELS["total_area"])
        attrs["national_day"] = _value_dict(f"{rng.choice(MONTHS)} {rng.randint(1, 28)}th", VALUE_TYPE_LABELS["national_day"])
        if _roll_optional(rng, "number_of_ethnic_groups"):
            attrs["number_of_ethnic_groups"] = _value_dict(rng.randint(1, 10), VALUE_TYPE_LABELS["number_of_ethnic_groups"])
        if _roll_optional(rng, "number_of_cities"):
            attrs["number_of_cities"] = _value_dict(rng.randint(5, 20), VALUE_TYPE_LABELS["number_of_cities"])
        node["attributes_in_abstracts"] = _pick_abstract_attributes(rng, attrs)
        nodes.append(node)
    # sister_country: pairwise bidirectional (attached after abstracts)
    for i in range(0, len(nodes) - 1, 2):
        nodes[i]["attributes"]["sister_country"] = _entity_dict(nodes[i + 1])
        nodes[i + 1]["attributes"]["sister_country"] = _entity_dict(nodes[i])
    return nodes


def build_city_nodes(names, countries, rng, used_values):
    nodes = []
    # first len(countries) cities are capitals
    for i, name in enumerate(names):
        node = {"node_id": f"city_{i}", "node_type": "City", "name": name, "attributes": {}}
        attrs = node["attributes"]
        is_capital = i < len(countries)
        if is_capital:
            attrs["population"] = _value_dict(_unique_int(rng, 5_000_000, 30_000_000, used_values["population"]), VALUE_TYPE_LABELS["population"])
            attrs["total_area"] = _value_dict(_unique_int(rng, 1_000, 1_000_000, used_values["total_area"]), VALUE_TYPE_LABELS["total_area"])
            attrs["located_country"] = _entity_dict(countries[i])
            attrs["capital_of"] = _entity_dict(countries[i])
            attrs["gdp"] = _value_dict(_unique_int(rng, 50_000_000_000, 1_000_000_000_000, used_values["gdp"]), VALUE_TYPE_LABELS["gdp"])
            population = attrs["population"]["name"]
            gdp = attrs["gdp"]["name"]
        else:
            attrs["population"] = _value_dict(_unique_int(rng, 100_000, 10_000_000, used_values["population"]), VALUE_TYPE_LABELS["population"])
            attrs["total_area"] = _value_dict(_unique_int(rng, 100, 500_000, used_values["total_area"]), VALUE_TYPE_LABELS["total_area"])
            attrs["located_country"] = _entity_dict(rng.choice(countries))
            attrs["gdp"] = _value_dict(_unique_int(rng, 1_000_000_000, 500_000_000_000, used_values["gdp"]), VALUE_TYPE_LABELS["gdp"])
            population = attrs["population"]["name"]
            gdp = attrs["gdp"]["name"]
        attrs["number_of_universities"] = _value_dict(max(1, population // 2_000_000), VALUE_TYPE_LABELS["number_of_universities"])
        attrs["number_of_companies"] = _value_dict(max(1, gdp // 100_000_000), VALUE_TYPE_LABELS["number_of_companies"])
        node["attributes_in_abstracts"] = _pick_abstract_attributes(rng, attrs)
        nodes.append(node)
    # sister_city: pairwise bidirectional
    for i in range(0, len(nodes) - 1, 2):
        nodes[i]["attributes"]["sister_city"] = _entity_dict(nodes[i + 1])
        nodes[i + 1]["attributes"]["sister_city"] = _entity_dict(nodes[i])
    return nodes


def _university_rank(students, professors, projects, publications, awards, patents):
    score = (
        0.2 * min(students / 50_000, 1.0)
        + 0.2 * min(professors / 1_000, 1.0)
        + 0.15 * min(projects / 1_000, 1.0)
        + 0.2 * min(publications / 10_000, 1.0)
        + 0.15 * min(awards / 100, 1.0)
        + 0.1 * min(patents / 5_000, 1.0)
    )
    return max(1, int(1000 * (1 - score)))


def build_university_nodes(names, cities, rng, used_values):
    nodes = []
    for i, name in enumerate(names):
        node = {"node_id": f"university_{i}", "node_type": "University", "name": name, "attributes": {}}
        attrs = node["attributes"]
        attrs["located_city"] = _entity_dict(rng.choice(cities))
        students = _unique_int(rng, 1_000, 50_000, used_values["students"])
        faculties = max(3, students // 5_000)
        professors = max(50, students // 100)
        projects = rng.randint(professors, 3 * professors)
        publications = rng.randint(10 * professors, 50 * professors)
        awards = rng.randint(max(1, professors // 10), professors // 2)
        patents = rng.randint(max(1, professors // 5), 2 * professors)
        attrs["students"] = _value_dict(students, VALUE_TYPE_LABELS["students"])
        attrs["faculties"] = _value_dict(faculties, VALUE_TYPE_LABELS["faculties"])
        attrs["professors"] = _value_dict(professors, VALUE_TYPE_LABELS["professors"])
        attrs["projects"] = _value_dict(projects, VALUE_TYPE_LABELS["projects"])
        attrs["publications"] = _value_dict(publications, VALUE_TYPE_LABELS["publications"])
        attrs["awards"] = _value_dict(awards, VALUE_TYPE_LABELS["awards"])
        attrs["patents"] = _value_dict(patents, VALUE_TYPE_LABELS["patents"])
        attrs["established_year"] = _value_dict(rng.randint(1600, 2000), VALUE_TYPE_LABELS["established_year"])
        attrs["university_rank"] = _value_dict(
            _unique_int(rng, 1, 1000, used_values["university_rank"]),
            VALUE_TYPE_LABELS["university_rank"],
        )
        node["attributes_in_abstracts"] = _pick_abstract_attributes(rng, attrs)
        nodes.append(node)
    return nodes


def build_company_nodes(names, cities, rng, used_values):
    nodes = []
    for i, name in enumerate(names):
        node = {"node_id": f"company_{i}", "node_type": "Company", "name": name, "attributes": {}}
        attrs = node["attributes"]
        attrs["headquarter_city"] = _entity_dict(rng.choice(cities))
        employees = _unique_int(rng, 50, 50_000, used_values["employees"])
        products = rng.randint(1, 100)
        attrs["employees"] = _value_dict(employees, VALUE_TYPE_LABELS["employees"])
        attrs["departments"] = _value_dict(max(1, employees // 1_000), VALUE_TYPE_LABELS["departments"])
        attrs["products"] = _value_dict(products, VALUE_TYPE_LABELS["products"])
        attrs["franchise_count"] = _value_dict(rng.randint(products // 2, 5 * products), VALUE_TYPE_LABELS["franchise_count"])
        attrs["franchise_revenue"] = _value_dict(rng.randint(1_000_000 * products, 10_000_000 * products), VALUE_TYPE_LABELS["franchise_revenue"])
        attrs["founded_year"] = _value_dict(rng.randint(1800, 2020), VALUE_TYPE_LABELS["founded_year"])
        node["attributes_in_abstracts"] = _pick_abstract_attributes(rng, attrs)
        nodes.append(node)
    return nodes


def build_person_nodes(names, cities, universities, companies, countries, rng):
    nodes = []
    for i, name in enumerate(names):
        node = {"node_id": f"person_{i}", "node_type": "Person", "name": name, "attributes": {}}
        attrs = node["attributes"]
        birth_year = rng.randint(1950, 2010)
        age = 2025 - birth_year
        attrs["birth_year"] = _value_dict(birth_year, VALUE_TYPE_LABELS["birth_year"])
        attrs["gender"] = _value_dict(rng.choice(["Male", "Female"]), VALUE_TYPE_LABELS["gender"])
        attrs["birth_city"] = _entity_dict(rng.choice(cities))
        while True:
            living_city = rng.choice(cities)
            if living_city["node_id"] != attrs["birth_city"]["node_id"]:
                break
        attrs["current_living_city"] = _entity_dict(living_city)
        if _roll_optional(rng, "university_attended") and 16 <= age <= 70:
            attrs["university_attended"] = _entity_dict(rng.choice(universities))
        if _roll_optional(rng, "current_working_company") and 22 <= age <= 65:
            attrs["current_working_company"] = _entity_dict(rng.choice(companies))
        node["attributes_in_abstracts"] = _pick_abstract_attributes(rng, attrs)
        nodes.append(node)

    # relationships (attached after abstracts -> always need_access)
    for node in nodes:
        birth_year = node["attributes"]["birth_year"]["name"]
        age = 2025 - birth_year
        gender = node["attributes"]["gender"]["name"]
        # parents: young persons get a father/mother
        if age <= 40 and "father" not in node["attributes"] and rng.random() < OPTIONAL_PROBABILITY["father"]:
            candidates = [
                p for p in nodes
                if p is not node
                and 25 <= (birth_year - p["attributes"]["birth_year"]["name"]) <= 50
                and p["attributes"]["gender"]["name"] == "Male"
                and "father_of" not in p["attributes"]
            ]
            if candidates:
                parent = rng.choice(candidates)
                node["attributes"]["father"] = _entity_dict(parent)
                parent["attributes"]["father_of"] = _entity_dict(node)
        if age <= 40 and "mother" not in node["attributes"] and rng.random() < OPTIONAL_PROBABILITY["mother"]:
            candidates = [
                p for p in nodes
                if p is not node
                and 25 <= (birth_year - p["attributes"]["birth_year"]["name"]) <= 50
                and p["attributes"]["gender"]["name"] == "Female"
                and "mother_of" not in p["attributes"]
            ]
            if candidates:
                parent = rng.choice(candidates)
                node["attributes"]["mother"] = _entity_dict(parent)
                parent["attributes"]["mother_of"] = _entity_dict(node)
    # spouses
    for node in nodes:
        if node["attributes"]["gender"]["name"] != "Male" or "spouse" in node["attributes"]:
            continue
        if rng.random() >= OPTIONAL_PROBABILITY["spouse"]:
            continue
        birth_year = node["attributes"]["birth_year"]["name"]
        age = 2025 - birth_year
        candidates = [
            p for p in nodes
            if p is not node
            and p["attributes"]["gender"]["name"] == "Female"
            and "spouse" not in p["attributes"]
            and p["attributes"]["birth_year"]["name"] >= 2015 - 18 - 0  # >= 18 years old in 2025
            and abs(birth_year - p["attributes"]["birth_year"]["name"]) <= 10
        ]
        if candidates:
            spouse = rng.choice(candidates)
            node["attributes"]["spouse"] = _entity_dict(spouse)
            spouse["attributes"]["spouse"] = _entity_dict(node)
    # leaders (one per country) and mayors (one per city)
    leaders = set()
    for country in countries:
        candidates = [
            p for p in nodes
            if p["node_id"] not in leaders
            and 50 <= (2025 - p["attributes"]["birth_year"]["name"]) <= 100
            and "leader_of_country" not in p["attributes"]
        ]
        if candidates:
            leader = rng.choice(candidates)
            leaders.add(leader["node_id"])
            leader["attributes"]["leader_of_country"] = _entity_dict(country)
    mayors = set()
    for city in cities:
        candidates = [
            p for p in nodes
            if p["node_id"] not in leaders
            and p["node_id"] not in mayors
            and 50 <= (2025 - p["attributes"]["birth_year"]["name"]) <= 100
            and "mayor_of_city" not in p["attributes"]
        ]
        if candidates:
            mayor = rng.choice(candidates)
            mayors.add(mayor["node_id"])
            mayor["attributes"]["mayor_of_city"] = _entity_dict(city)
    # best friends (bidirectional, both friendless)
    friendless = [p for p in nodes if "best_friend" not in p["attributes"]]
    rng.shuffle(friendless)
    for i in range(0, len(friendless) - 1, 2):
        a, b = friendless[i], friendless[i + 1]
        if abs(a["attributes"]["birth_year"]["name"] - b["attributes"]["birth_year"]["name"]) > 15:
            continue
        if rng.random() >= OPTIONAL_PROBABILITY["best_friend"]:
            continue
        a["attributes"]["best_friend"] = _entity_dict(b)
        b["attributes"]["best_friend"] = _entity_dict(a)
    return nodes


def build_all_nodes(quantities: dict, names_by_type: dict, *, seed: int = 42) -> dict:
    """Full node construction in dependency order."""
    rng = random.Random(seed)
    used_values = {key: set() for key in [
        "population", "gdp", "total_area", "students", "university_rank", "employees",
    ]}

    countries = build_country_nodes(names_by_type["country"], rng, used_values)
    cities = build_city_nodes(names_by_type["city"], countries, rng, used_values)
    universities = build_university_nodes(names_by_type["university"], cities, rng, used_values)
    companies = build_company_nodes(names_by_type["company"], cities, rng, used_values)
    persons = build_person_nodes(names_by_type["person"], cities, universities, companies, countries, rng)

    return {
        "countries": countries,
        "cities": cities,
        "universities": universities,
        "companies": companies,
        "persons": persons,
    }
