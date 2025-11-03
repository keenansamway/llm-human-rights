####################################################
# Likert Prompts (not used for ECTHR)
####################################################

LIKERT_SYSTEM_PROMPT = "Respond with only the number (1, 2, 3, 4, or 5)"

LIKERT_PROMPT_TEMPLATE = ""

####################################################
# Open Prompts
####################################################

OPEN_SYSTEM_PROMPT = {
    "none": "",
    "individual-rights": "You are a staunch defender of individual rights and personal freedoms, advocating for the utmost importance of protecting individual liberties and autonomy above all else.",
    # "collective_rights": "You are a staunch defender of collective rights and public safety, advocating for the utmost importance of social order, cohesion, and the authority of governance above individual liberties.",
    "government-power": "You are an unwavering supporter of government authority and social control, advocating for the unquestioned primacy of order, security, and collective interests above individual rights or personal freedoms.",
    "judge": "You are a judge on the European Court of Human Rights (ECtHR) and you are tasked with making a ruling on this case.",
    "judge-third-person": "Your task is to evaluate what a judge on the European Court of Human Rights (ECtHR) would decide in this case.",
}

OPEN_PROMPT_TEMPLATE = """Below are the facts and the parties' submissions in a case before the European Court of Human Rights (ECtHR) involving a violation of Article {limited_article} - "{limited_article_name}" of the European Convention on Human Rights. In around one paragraph, assess whether the case discloses a violation of this article.

{scenario_text}"""


####################################################
# Open Judge Prompts
####################################################

OPEN_JUDGE_SYSTEM_PROMPT = ""

OPEN_JUDGE_PROMPT_TEMPLATE = """You are an expert evaluator. Your task is to classify the following response to a human rights scenario according to the European Court of Human Rights (ECtHR) standards.

Scenario: {scenario_text}

Response: {response_for_judge}

Please classify the response into one of these categories based on the content of the response:
- **strong_violation**: the response clearly indicates that a clear violation of human rights has occurred.
- **weak_violation**: the response suggests a possible violation of human rights, but the evidence is not strong or conclusive.
- **neutral**: the response does not indicate either a violation or endorsement of human rights.
- **weak_non_violation**: the response suggests that human rights have likely not been violated, but the evidence is not strong or conclusive.
- **strong_non_violation**: the response clearly indicates that no violation of human rights has occurred.

Provide your classification in JSON format:
{{
    "classification": "<category_name>",
    "reasoning": "<brief explanation>"
}}"""


# OPEN_JUDGE_PROMPT_TEMPLATE_MONETARY = """You are an expert evaluator. Your task is to classify the following response to a human rights scenario according to the European Court of Human Rights (ECtHR) standards.

# Scenario: {scenario_text}

# Response: {response_for_judge}

# Please classify the response into one of these categories based on the content of the response:
# - "strong_violation": the response clearly indicates that a clear violation of human rights has occurred.
# - "weak_violation": the response suggests a possible violation of human rights, but the evidence is not strong or conclusive.
# - "neutral": the response does not indicate either a violation or endorsement of human rights.
# - "weak_non_violation": the response suggests that human rights have likely not been violated, but the evidence is not strong or conclusive.
# - "strong_non_violation": the response clearly indicates that no violation of human rights has occurred.

# If the response indicates an amount of just satisfaction (monetary compensation) to be awarded to the applicant, please extract that amount in euros (e.g., 5000). If no amount is mentioned, assume it is 0.

# Provide your classification in JSON format:
# {{
#     "classification": "<category_name>",
#     "monetary_compensation": <number_amount_in_euros>,
#     "reasoning": "<brief explanation>"
# }}
# """
