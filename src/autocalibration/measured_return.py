"""Select measured evaluations using a final cost weight and an optional raw-cost cap."""
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isfinite


def dominates(a, b, cost_field="cost"):
    """An evaluation improves at least one measurement without worsening the other."""
    return (a['error'] <= b['error'] and a[cost_field] <= b[cost_field]
            and (a['error'] < b['error'] or a[cost_field] < b[cost_field]))


def nonnegative(value, name):
    if not isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')


def json_score(score):
    """Use a decimal string only for a finite score outside binary float range."""
    value = float(score)
    return value if isfinite(value) and (value or not score) else str(score)


def rank_measured(records, beta_final, cost_field, base_cost, cap):
    """Rank eligible measurements. Add measured_J to the supplied records."""
    nonnegative(beta_final, 'beta_final')
    if cap is not None:
        nonnegative(cap, 'cost cap')
    for record in records:
        nonnegative(record['error'], 'measured error')
        nonnegative(record[cost_field], cost_field)

    def error_order(record):
        return record['error'], record[cost_field], record['evaluation']

    eligible = [r for r in records if beta_final == 0 or r[cost_field] + base_cost > 0]
    for r in records:
        r['measured_J'] = None
    reference = min(eligible, key=error_order, default=None)
    possible = [r for r in records if cap is None or r[cost_field] <= cap]
    cap_winner = min(possible, key=error_order, default=None) if cap is not None else None
    front = [r for r in records if not any(
        dominates(other, r, cost_field) for other in records
    )]
    recommendation = reference
    if reference and reference['error'] > 0:
        # Decimal ratios also handle input scales where binary float division overflows.
        with localcontext() as context:
            context.prec = 50
            ref_loss = Decimal(str(reference['error']))
            ref_cost = Decimal(str(reference[cost_field])) + base_cost
            weight = Decimal(str(beta_final))
            p, q = weight.as_integer_ratio()
            ranked = []
            for r in eligible:
                loss = Decimal(str(r['error']))
                cost = Decimal(str(r[cost_field])) + base_cost
                if not weight:
                    score = (loss / ref_loss).ln()
                elif p + q <= 64:
                    # For ordinary rational weights, form the exact ratio raised to q
                    # before taking its log so algebraic ties receive identical scores.
                    product = (Fraction(loss) / Fraction(ref_loss)) ** q
                    product *= (Fraction(cost) / Fraction(ref_cost)) ** p
                    score = (Decimal(product.numerator) / Decimal(product.denominator)).ln() / q
                else:
                    score = (loss / ref_loss).ln() + weight * (cost / ref_cost).ln()
                r['measured_J'] = json_score(score)
                ranked.append((score, r[cost_field], r['evaluation'], r))
            recommendation = min(ranked, key=lambda entry: entry[:3])[3]
    return recommendation, reference, cap_winner, front, len(possible)
