"""Generate retrieval-then-calculation questions programmatically.

Helper for authoring EvidenceQuest tasks that combine web-retrieved facts with a
randomly generated arithmetic expression. Provide a prompt template containing
an `{expr}` placeholder, the values the agent must retrieve, and the expression
parameters; the module builds the expression, substitutes the values to compute
the ground truth, and returns a prompt ready to be used.

Usage:
    >>> prompt, answer = make_question(
    ...     prompt_template=(
    ...         "Calcule {expr}. Use x = número de habitantes do município X "
    ...         "(censo 2022) e y = área em km²."
    ...     ),
    ...     values={"x": 42123, "y": 234.5},
    ...     max_digits=2,
    ...     max_numbers=4,
    ...     max_depth=3,
    ... )
    >>> print(prompt)
    >>> print(answer)

Run the module directly to see a full example:
    python tools/generate_retrieve_calc_question.py
"""

import hashlib
import random
from fractions import Fraction

# Basic operations allowed in generated expressions.
OPERATORS = ("+", "-", "*", "/")

# Probability that a leaf is a variable (to be retrieved) instead of an integer.
_VAR_LEAF_PROBABILITY = 0.4


def _random_leaf(max_digits, variables):
    """Return a random leaf: a variable to retrieve or a random integer."""
    if variables and random.random() < _VAR_LEAF_PROBABILITY:
        return ("var", random.choice(variables))
    lo = 1 if max_digits == 1 else 10 ** (max_digits - 1)
    return ("num", random.randint(lo, 10**max_digits - 1))


def _build_tree(leaves, depth):
    """Assemble `leaves` into a binary tree with nesting depth at most `depth`.

    Splits are constrained so each side fits within `depth - 1`, which keeps the
    resulting tree within the requested depth while consuming every leaf.
    """
    if len(leaves) == 1:
        return leaves[0]
    op = random.choice(OPERATORS)
    max_side = 2 ** (depth - 1)
    left_min = max(1, len(leaves) - max_side)
    left_max = min(len(leaves) - 1, max_side)
    left_n = random.randint(left_min, left_max)
    return (
        op,
        _build_tree(leaves[:left_n], depth - 1),
        _build_tree(leaves[left_n:], depth - 1),
    )


def _to_string(node):
    """Render an expression node as an infix string."""
    if len(node) == 2:  # leaf: ("var", name) or ("num", value)
        return str(node[1])
    op, left, right = node
    return f"({_to_string(left)} {op} {_to_string(right)})"


def _evaluate(node, values):
    """Evaluate the expression exactly, substituting `values` for variables."""
    if len(node) == 2:
        kind, payload = node
        return Fraction(values[payload]) if kind == "var" else Fraction(payload)
    op, left, right = node
    left, right = _evaluate(left, values), _evaluate(right, values)
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if right == 0:
        raise ZeroDivisionError
    return left / right


def generate_expression(max_digits=3, max_numbers=5, max_depth=3, variables=("x", "y")):
    """Return a random expression tree that uses every variable at least once.

    Args:
        max_digits: maximum digits per generated number.
        max_numbers: maximum total number of leaves (variables + numbers).
        max_depth: maximum nesting depth of the expression.
        variables: variable names that must all appear as leaves.

    Returns:
        An expression tree (nested tuples) accepted by `_to_string`/`_evaluate`.

    Raises:
        ValueError: if the variables cannot all fit within `max_numbers` leaves
            and `max_depth` nesting.
    """
    variables = tuple(variables)
    capacity = min(max_numbers, 2**max_depth)
    if max_numbers < 2:
        raise ValueError("max_numbers must be at least 2")
    if len(variables) > capacity:
        raise ValueError(
            f"{len(variables)} variables do not fit in max_numbers={max_numbers} "
            f"leaves and max_depth={max_depth} nesting"
        )
    total = random.randint(max(2, len(variables)), capacity)
    extra = [_random_leaf(max_digits, variables) for _ in range(total - len(variables))]
    leaves = [("var", name) for name in variables] + extra
    random.shuffle(leaves)
    return _build_tree(leaves, max_depth)


def make_question(
    prompt_template,
    values,
    max_digits=3,
    max_numbers=5,
    max_depth=3,
    variables=None,
):
    """Generate a retrieval-then-calculation prompt and its ground truth.

    Args:
        prompt_template: prompt text with an `{expr}` placeholder where the
            generated expression is inserted (all other braces are kept as-is).
        values: mapping variable -> retrieved value, e.g. {"x": 42123, "y": 234.5}.
        max_digits: maximum digits per generated number.
        max_numbers: maximum number of numeric/variable leaves.
        max_depth: maximum nesting depth of the expression.
        variables: variable names that may appear (default: the keys of `values`);
            every listed variable is guaranteed to appear in the expression.

    Returns:
        A `(prompt, ground_truth)` tuple, ready to use in a sample.
    """
    variables = tuple(values) if variables is None else tuple(variables)
    while True:
        tree = generate_expression(max_digits, max_numbers, max_depth, variables)
        try:
            result = _evaluate(tree, values)
        except ZeroDivisionError:
            continue  # regenerate if a division by zero occurs
        expr = _to_string(tree)
        answer = int(result) if result.denominator == 1 else round(float(result), 8)
        return prompt_template.replace("{expr}", expr), answer


def build_sample(prompt, ground_truth):
    """Wrap a prompt and its ground truth into an EvidenceQuest sample dict.

    Returns the three required fields (`id`, `prompt`, `ground_truth`), ready
    to be written as one JSON Lines entry in `data/new_data/`.
    """
    return {
        "id": hashlib.md5(prompt.encode("utf-8")).hexdigest(),
        "prompt": prompt,
        "ground_truth": str(ground_truth),
    }


if __name__ == "__main__":
    prompt, answer = make_question(
        prompt_template=(
            "Calcule {expr}. Use x = número de habitantes do município X "
            "(censo 2022) e y = área em km²."
        ),
        values={"x": 42123, "y": 234.5},
        max_digits=2,
        max_numbers=4,
        max_depth=3,
    )
    sample = build_sample(prompt, answer)
    print(sample["prompt"])
    print("ground_truth:", sample["ground_truth"])
