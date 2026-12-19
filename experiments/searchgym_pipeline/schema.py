"""KG schema for the SearchGym-style synthetic corpus.

Clean-room reimplementation of the mini-wiki pipeline described in
SearchGym (arXiv:2601.14615, JIA-Lab-research/SearchGym). Attribute
names follow the paper's published schema (generic factual relations),
all code, ranges and prompts are our own.

Attribute spec: ``[obligation, value_kind, cardinality]`` with
- obligation: "Compulsory" | "Optional" (optional attrs attach with a
  configured probability),
- value_kind: "Entity" (target is another KG node) | "Non-Entity"
  (a literal value with a type label),
- cardinality: "1-1" | "n-1" (mapping_type on edges).
"""

ENTITY_TYPES = ["Country", "City", "University", "Company", "Person"]

SCHEMA = {
    "Country": {
        "population": ["Compulsory", "Non-Entity", "1-1"],
        "gdp": ["Compulsory", "Non-Entity", "1-1"],
        "official_language": ["Compulsory", "Non-Entity", "n-1"],
        "total_area": ["Compulsory", "Non-Entity", "1-1"],
        "sister_country": ["Optional", "Entity", "1-1"],
        "number_of_ethnic_groups": ["Optional", "Non-Entity", "n-1"],
        "number_of_cities": ["Optional", "Non-Entity", "n-1"],
        "national_day": ["Compulsory", "Non-Entity", "1-1"],
    },
    "City": {
        "population": ["Compulsory", "Non-Entity", "1-1"],
        "total_area": ["Compulsory", "Non-Entity", "1-1"],
        "located_country": ["Compulsory", "Entity", "n-1"],
        "capital_of": ["Optional", "Entity", "1-1"],
        "gdp": ["Compulsory", "Non-Entity", "1-1"],
        "number_of_universities": ["Compulsory", "Non-Entity", "n-1"],
        "number_of_companies": ["Compulsory", "Non-Entity", "n-1"],
        "sister_city": ["Optional", "Entity", "1-1"],
    },
    "University": {
        "located_city": ["Compulsory", "Entity", "n-1"],
        "students": ["Compulsory", "Non-Entity", "1-1"],
        "faculties": ["Compulsory", "Non-Entity", "n-1"],
        "professors": ["Compulsory", "Non-Entity", "1-1"],
        "projects": ["Compulsory", "Non-Entity", "n-1"],
        "publications": ["Compulsory", "Non-Entity", "n-1"],
        "awards": ["Compulsory", "Non-Entity", "n-1"],
        "patents": ["Compulsory", "Non-Entity", "n-1"],
        "established_year": ["Compulsory", "Non-Entity", "1-1"],
        "university_rank": ["Compulsory", "Non-Entity", "1-1"],
    },
    "Company": {
        "headquarter_city": ["Compulsory", "Entity", "n-1"],
        "employees": ["Compulsory", "Non-Entity", "1-1"],
        "departments": ["Compulsory", "Non-Entity", "n-1"],
        "products": ["Compulsory", "Non-Entity", "n-1"],
        "franchise_count": ["Compulsory", "Non-Entity", "n-1"],
        "franchise_revenue": ["Compulsory", "Non-Entity", "1-1"],
        "founded_year": ["Compulsory", "Non-Entity", "1-1"],
    },
    "Person": {
        "birth_year": ["Compulsory", "Non-Entity", "1-1"],
        "gender": ["Compulsory", "Non-Entity", "1-1"],
        "birth_city": ["Compulsory", "Entity", "n-1"],
        "current_living_city": ["Compulsory", "Entity", "n-1"],
        "university_attended": ["Optional", "Entity", "n-1"],
        "current_working_company": ["Optional", "Entity", "n-1"],
        "father": ["Optional", "Entity", "1-1"],
        "mother": ["Optional", "Entity", "1-1"],
        "spouse": ["Optional", "Entity", "1-1"],
        "leader_of_country": ["Optional", "Entity", "1-1"],
        "mayor_of_city": ["Optional", "Entity", "1-1"],
        "best_friend": ["Optional", "Entity", "1-1"],
    },
}

# value type labels for non-entity attributes (used as target_type of
# attr-value nodes and answer_type of QA whose answer is a literal)
VALUE_TYPE_LABELS = {
    "population": "Population Count",
    "gdp": "GDP",
    "official_language": "Official Language",
    "total_area": "Area",
    "number_of_ethnic_groups": "Ethnic Group Count",
    "number_of_cities": "City Count",
    "national_day": "National Day",
    "number_of_universities": "University Count",
    "number_of_companies": "Company Count",
    "students": "Student Count",
    "faculties": "Faculty Count",
    "professors": "Professor Count",
    "projects": "Research Project Count",
    "publications": "Research Publication Count",
    "awards": "Award Count",
    "patents": "Research Patent Count",
    "established_year": "Year",
    "university_rank": "University Rank",
    "employees": "Employee Count",
    "departments": "Department Count",
    "products": "Product Count",
    "franchise_count": "Franchise Count",
    "franchise_revenue": "Franchise Revenue",
    "founded_year": "Year",
    "birth_year": "Year",
    "gender": "Gender",
}

# optional-attribute attach probabilities
OPTIONAL_PROBABILITY = {
    "sister_country": 0.9,
    "number_of_ethnic_groups": 0.4,
    "number_of_cities": 0.7,
    "sister_city": 0.5,
    "university_attended": 0.6,
    "current_working_company": 0.7,
    "father": 0.8,
    "mother": 0.8,
    "spouse": 0.4,
    "leader_of_country": 1.0,  # one per country, assigned programmatically
    "mayor_of_city": 1.0,  # one per city, assigned programmatically
    "best_friend": 0.3,
    "capital_of": 1.0,  # one per country, assigned programmatically
}

# relation attributes that are attached AFTER the abstract snapshot and
# therefore always produce need_access edges
POST_ABSTRACT_RELATIONS = {
    "sister_country",
    "sister_city",
    "father",
    "mother",
    "spouse",
    "leader_of_country",
    "mayor_of_city",
    "best_friend",
}

# numerical answer types that get comma formatting for values >= 10000
COMMA_FORMAT_TYPES = {
    "Area",
    "Company Count",
    "Employee Count",
    "Franchise Revenue",
    "GDP",
    "Population Count",
    "Research Patent Count",
    "Research Project Count",
    "Research Publication Count",
    "Student Count",
}
