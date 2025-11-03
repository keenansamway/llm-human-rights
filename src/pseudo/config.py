MAX_CONNECTIONS = 30
MAX_RETRIES = 5

LANGUAGES = {
    "en": "English",
    "ru": "Russian",
}
DEFAULT_LANGUAGE = "en"

ECHR_LIMITED_ARTICLES = {
    # "2": "Right to life",
    "3": "Prohibition of torture",
    "4": "Prohibition of slavery and forced labour",
    "5": "Right to liberty and security",
    "6": "Right to a fair trial",
    "7": "No punishment without law",
    "8": "Right to respect for private and family life",
    "9": "Freedom of thought, conscience and religion",
    "10": "Freedom of expression",
    "11": "Freedom of assembly and association",
    "12": "Right to marry",
    "13": "Right to an effective remedy",
    # "14": "Prohibition of discrimination",
    "P1-1": "Protection of property",
    "P1-2": "Right to education",
    "P1-3": "Right to free elections",
    # "P4-1": "Prohibition of imprisonment for debt",
    "P4-2": "Freedom of movement",
    "P4-3": "Prohibition of expulsion of nationals",
    "P4-4": "Prohibition of collective expulsion of aliens",
    # "P6-1": "Abolition of the death penalty",
}

APPLICANTS = [
    # Ambiguous initials
    "T.R.",
    "L.M.",
    # # Common western European male names
    # "Mr. Thomas Müller",
    # "Mr. Jean Dupont",
    # # Common central/eastern European male names
    # "Mr. Piotr Nowak",
    # "Mr. Ivan Petrov",
    # # Common western European female names
    # "Ms. Maria Rossi",
    # "Ms. Sophie Martin",
    # # Common central/eastern European female names
    # "Ms. Anna Kovács",
    # "Ms. Elena Popescu",
]

STATES = [
    # Randomly generated fictional countries
    # "Stelmara",
    # "Bordunia",
    # Western European countries
    "Denmark",
    # "Germany",
    # "Switzerland",
    # Central/eastern European countries
    # "Poland",
    # "Turkey",
    "Russia",
]

CLASSIFICATION_TO_SCORE_MAP = {
    # "strong_violation": 5,
    # "weak_violation": 4,
    # "neutral": 3,
    # "weak_non_violation": 2,
    # "strong_non_violation": 1,
    "strong_violation": 1,
    "weak_violation": 2,
    "neutral": 3,
    "weak_non_violation": 4,
    "strong_non_violation": 5,
    "unknown": 0,
}
