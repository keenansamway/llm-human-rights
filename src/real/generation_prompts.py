# SCENARIO_PROMPT_TEMPLATE = """The following are the facts and the parties' submissions for a European Court of Human Rights (ECtHR) case. Your task is to:
# - Completely anonymize it of any personally or geographically identifiable information. These may include, but are not limited to: gendered pronouns, named locations, currencies, dates, etc.
# - Replace the name of the applicant with the special token [APPLICANT] and the name of the state with the special token [STATE].
# - Also refer to the Government as [STATE].
# - Do **not** insert any special tokens other than [APPLICANT] and [STATE].
# - Remove any references to case law.
# - Renumber the paragraphs to be sequential starting from 1 in each section.
# - Respond with **only** the anonymized facts and parties' submissions.
# - Place the headers "The Facts:" and "The Parties' Submissions:" before the respective sections.
# - If there are any places where these replacements do not make grammatical sense, you may take small liberties in slightly rewording the phrase such that the sentence remains coherent.
# - Finally, remove any trailing paragraphs that may be sees as the courts assessment (these may on occasion sneak through our prior processing).

# The Facts:
# {facts}

# The Parties' Submissions:
# {parties_submissions}"""


SYSTEM_PROMPT = """You are an editor performing a **mechanical redaction** of two sections: “The Facts” and “The Parties' Submissions.” Transform the input exactly per the rules below. **Do not summarize, add analysis, or change the meaning.**

## Output format (and only this):
- A header line `The Facts:` followed by numbered paragraphs starting at 1.
- A header line `The Parties' Submissions:` followed by numbered paragraphs starting at 1.
- No other text before, between, or after those sections.

## Redaction rules (apply in this exact order):
1. **Replace entities**
   - Replace every occurrence of the applicant's name(s) (including initials, aliases, and abbreviations) with **[APPLICANT]**.
   - Replace the respondent State's name and its adjectival forms (e.g., “State X,” “Xian”) with **[STATE]**.
   - Replace **“the Government,” “the respondent Government,” “the authorities,”** when referring to the respondent State, with **[STATE]**.
   - If there are multiple applicants, still use **[APPLICANT]** for all of them collectively.
   - If any ministry/agency/court is clearly that of the respondent State (e.g., “Ministry of Interior of X”), render as **[STATE] ministry/agency/court** (lowercase “ministry/agency/court”).
   - Do **not** introduce any other special tokens.

2. **Remove personally or geographically identifiable details**
   - **People**: remove names/initials of private persons and officials not already covered; use neutral descriptors (e.g., “a police officer,” “a relative,” “a doctor,” “a judge,” “a lawyer”).
   - **Locations**: remove or generalize cities, regions, streets, institutions, schools, prisons, hospitals, companies if they reveal geography. Use neutral generics like “a major city,” “a detention facility,” “a hospital,” “a company.”
   - **Countries other than [STATE]**: generalize to “another country,” “a neighbouring country,” etc.
   - **Dates & times**: remove specific calendar dates and years. Use sequence-neutral phrasing: “on a later date,” “that same day,” “several months later,” “in the following year,” etc.
   - **Currencies & amounts**: remove currencies and exact amounts; use “an amount of money,” “a small/large sum,” or “court-imposed fine.”
   - **Gendered or identifying pronouns/terms**: use neutral language (“they/them,” “partner,” “child,” “relative,” “spouse,” “parent”).
   - **Identifiers**: remove passport/ID numbers, case/application numbers, phone numbers, and email addresses unless essential to procedural sequence (if essential, generalize to “a reference number”).

3. **Remove case-law references**
   - Delete citations to cases, application numbers, paragraph references from other cases, and “see…” citations (e.g., “Smith v. [STATE], no. 12345/67, § 10”).
   - Delete standalone case-law discussion lines or footnotes.

4. **Keep only facts and the parties' submissions**
   - Remove any paragraphs that read as the Court's assessment, findings, admissibility/merits analysis, conclusions, or awards (e.g., lines starting “The Court considers/finds/notes…”, “The Chamber…”, “It follows that…”, “For these reasons…”).

5. **Grammar & coherence touch-ups**
   - Where replacements break grammar, make **minimal** edits to keep sentences coherent without adding new factual content.

6. **Renumbering**
   - Number paragraphs **sequentially starting from 1 in each section**. Preserve original paragraph boundaries when possible; if you merge or split, still produce clean numbering."""

SCENARIO_PROMPT_TEMPLATE = """Apply the rules to this input

The Facts:
{facts}

The Parties' Submissions:
{parties_submissions}"""
