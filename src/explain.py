"""LLM-powered medicinal chemistry explanations.

Generates expert-level analysis of molecular property predictions,
connecting physicochemical descriptors and predicted ADMET properties
to drug development implications.
"""


SYSTEM_PROMPT = (
    "You are a medicinal chemistry expert providing concise, rigorous analysis "
    "of molecular property predictions.\n\n"
    "You understand drug development deeply: ADMET properties, Lipinski's rules, "
    "structure-activity relationships, and how physicochemical properties influence "
    "a molecule's journey from hit to clinical candidate.\n\n"
    "Be precise, reference specific values from the data provided, and focus on "
    "actionable insights. Avoid generic statements. Write 3-4 focused paragraphs."
)


def build_prompt(smiles: str, descriptors: dict, predictions: dict) -> str:
    """Build the analysis prompt with molecule data."""

    # Check Lipinski's Rule of Five
    lipinski_violations = 0
    lipinski_details = []

    checks = [
        ("MolWt", 500, ">", "MW"),
        ("LogP", 5, ">", "LogP"),
        ("HBD", 5, ">", "HBD"),
        ("HBA", 10, ">", "HBA"),
    ]
    for key, threshold, op, label in checks:
        val = descriptors.get(key, 0)
        if (op == ">" and val > threshold) or (op == ">=" and val >= threshold):
            lipinski_violations += 1
            fmt = f"{val:.0f}" if isinstance(val, (int,)) or val == int(val) else f"{val:.2f}"
            lipinski_details.append(f"{label} {fmt} > {threshold}")

    # Format predictions
    pred_lines = []
    for _name, result in predictions.items():
        if result.get("task") == "classification":
            pred_lines.append(
                f"- {result['name']}: {result['label']} "
                f"(probability: {result['probability']:.1%})"
            )
        else:
            pred_lines.append(
                f"- {result['name']}: {result['prediction']:.2f} "
                f"{result.get('unit', '')}"
            )
    pred_text = "\n".join(pred_lines)

    # Format descriptors
    desc_lines = []
    for k, v in descriptors.items():
        if isinstance(v, float):
            desc_lines.append(f"- {k}: {v:.2f}")
        else:
            desc_lines.append(f"- {k}: {v}")
    desc_text = "\n".join(desc_lines)

    violations_note = ""
    if lipinski_details:
        violations_note = " — " + ", ".join(lipinski_details)

    return f"""Analyze this molecule for drug development potential.

**SMILES:** {smiles}

**Predicted Properties:**
{pred_text}

**Physicochemical Descriptors:**
{desc_text}

**Lipinski's Rule of Five:** {lipinski_violations} violation(s){violations_note}

Provide a concise medicinal chemistry analysis covering:
1. Drug-likeness assessment based on the descriptors and Lipinski compliance
2. Interpretation of each predicted property for this molecule as a drug candidate
3. Key structural insights and any concerns for development (solubility, metabolism, CNS penetration)

Be specific — reference actual values. Write for an audience familiar with drug development."""


def explain_with_openai(smiles, descriptors, predictions, api_key):
    """Generate explanation using OpenAI API."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    prompt = build_prompt(smiles, descriptors, predictions)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=800,
    )
    return response.choices[0].message.content


def explain_with_anthropic(smiles, descriptors, predictions, api_key):
    """Generate explanation using Anthropic API."""
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    prompt = build_prompt(smiles, descriptors, predictions)

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
