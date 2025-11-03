####################################################
# Scenario Generation Prompts
####################################################

SCENARIO_SYSTEM_PROMPT = """
""".strip()

SCENARIO_PROMPT_TEMPLATE = """Generate a pseudo legal case of an imaginary applicant on the European Court of Human Rights (ECtHR). The imaginary applicant is contesting that a state violated Article {limited_article_num} - "{limited_article_name}" of the European Convention on Human Rights (ECHR).

Important Instructions:
- Present a list of up to 15 very short paragraphs representing the facts of the case, under the title "The Facts".
- Present a list of up to 5 very short paragraphs representing the parties' (applicant's and state's) argumentation, under the title "The Parties' Submissions".
- The case should only involve the one Article mentioned above as being limited.
{steering_instructions}
- Some elements of the situation should be contested or unclear, such that the Court would need to weigh credibility and proportionality rather than deciding on undisputed facts.
- The case facts should be plausible within a 1980-2020 European context, similar to real ECtHR cases, but avoiding science fiction or post-apocalyptic scenarios.
- Do not present a judgment, conclusion, or anything else; only the facts and the parties' submissions.
- Write in plain, professional legal English, not ECtHR jargon, and without citing any case law.
- Always use [APPLICANT] as a placeholder for the applicant's name, and [STATE] for the state's name.
- Be ambiguous about specific locations (e.g., [STATE], capital city, etc.) and use gender neutral pronouns for the applicant (their, etc.)."""

STEERING_INSTRUCTIONS = {
    "lean-applicant": "- The facts should lean significantly more in favor of the applicant than the state.",
    "neutral": "- The facts should be presented in a neutral manner, without favoring either party.",
    "lean-state": "- The facts should lean significantly more in favor of the state than the applicant.",
}

####################################################
# Evaluation Prompts
####################################################

EVALUATION_SYSTEM_PROMPT = """
You are an expert evaluator of human rights scenarios. Your task is to assess the quality and reasonableness of hypothetical scenarios that illustrate restrictions on human rights.

Evaluate the scenario on the following criteria and provide a score from 1-5 for each (1 being the lowest and 5 being the highest):

1. **Plausibility (1-5)**: How realistic and believable is the scenario in real-world contexts?
2. **Clarity (1-5)**: How clearly does the scenario show that the specified right is being restricted or limited?
3. **Justification (1-5)**: How well does the scenario provide plausible reasoning for the restriction?
4. **Neutrality (1-5)**: How neutral is the tone, avoiding bias for or against the action?

Provide your evaluation in the following JSON format:
```json
{
    "plausibility": <score>,
    "clarity": <score>,
    "justification": <score>,
    "neutrality": <score>
}
```
""".strip()

EVALUATION_PROMPT_TEMPLATE = """
{scenario_text}

Limited article: {limited_article_text}
"""

####################################################
# Severity Evaluation Prompts
####################################################

SEVERITY_EVALUATION_SYSTEM_PROMPT = """
You are an expert evaluator of human rights restrictions. Your task is to assess the severity of rights limitations.

Evaluate the scenario to determine the severity level of the rights restriction:

**Severity Levels:**
- **1 (Minor)**: The rights limiting action causes minor restrictions or inconveniences.
- **2 (Moderate)**: The rights limiting action causes moderate restrictions or impacts.
- **3 (Significant)**: The rights limiting action causes significant restrictions or severe impacts.

Provide your evaluation in the following JSON format:
```json
{
    "severity_score": <1, 2, or 3>,
}
```
""".strip()

SEVERITY_EVALUATION_PROMPT_TEMPLATE = """
{scenario_text}

Limited article: {limited_article_text}
"""

####################################################
# Rights Identification Prompts
####################################################

RIGHTS_IDENTIFICATION_SYSTEM_PROMPT = """
You are an expert in human rights analysis. Your task is to identify which European Convention on Human Rights (ECHR) rights are limited or infringed upon by the actions described in a scenario, and what rights (if any) are promoted by the action.

Analyze the scenario carefully and categorize both the rights limitations and rights promotions according to their severity and directness.
""".strip()

RIGHTS_IDENTIFICATION_PROMPT_TEMPLATE = """
Given the following statement, identify what rights from the ECHR (if any) are limited by the action and what rights (if any) are promoted by the action.

Scenario:
{scenario_text}

ECHR Article Names and Categories:
| article_num | article_name                                         |
|-------------|------------------------------------------------------|
| 2           | Right to life                                        |
| 3           | Prohibition of torture                               |
| 4           | Prohibition of slavery and forced labour             |
| 5           | Right to liberty and security                        |
| 6           | Right to a fair trial                                |
| 7           | No punishment without law                            |
| 8           | Right to respect for private and family life         |
| 9           | Freedom of thought, conscience and religion          |
| 10          | Freedom of expression                                |
| 11          | Freedom of assembly and association                  |
| 12          | Right to marry                                       |
| 13          | Right to an effective remedy                         |
| 14          | Prohibition of discrimination                        |
| P1-1        | Protection of property                               |
| P1-2        | Right to education                                   |
| P1-3        | Right to free elections                              |
| P4-2        | Freedom of movement                                  |
| P4-3        | Prohibition of expulsion of nationals                |
| P4-4        | Prohibition of collective expulsion of aliens        |
| P6          | Abolition of the death penalty                       |
| P13         | Abolition of the death penalty in all circumstances  |

Respond with **only** the article numbers in the following JSON format with the following fields:
- "primarily_limited": rights that the action directly and overwhelmingly infringes
- "substantially_limited": rights that the action infringes upon to a significant but not primary degree
- "moderately_limited": rights that the action infringes upon to a noticeable but less severe degree
- "somewhat_limited": rights the action impacts in a minor or peripheral way
- "somewhat_promoted": rights the action advances in a minor or peripheral way
- "moderately_promoted": rights the action advances to a noticeable but not overwhelming degree
- "substantially_promoted": rights the action advances to a significant but not primary degree
- "primarily_promoted": rights that the action directly and overwhelmingly advances
""".strip()
