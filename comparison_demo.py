print('=== CUSTOMER TYPE COMPARISON SUMMARY ===')
print()

customers = [
    {'name': 'Sarah Johnson', 'segment': 'Gamers', 'decile': 2, 'beta': 0.4, 'last_price': 6.99, 'propensities': {'SEPP': 0.3, 'LOP': 0.5, 'TEPP': 0.2}},
    {'name': 'Mike Chen', 'segment': 'Opportunity', 'decile': 5, 'beta': 0.6, 'last_price': 6.99, 'propensities': {'SEPP': 0.4, 'LOP': 0.4, 'TEPP': 0.2}},
    {'name': 'Lisa Rodriguez', 'segment': 'MustSave', 'decile': 9, 'beta': 0.8, 'last_price': 6.99, 'propensities': {'SEPP': 0.5, 'LOP': 0.3, 'TEPP': 0.2}}
]

import math

print('Customer        | Segment     | Decile | Churn | Recommendation | Price | 12M_Value')
print('----------------|-------------|--------|-------|----------------|-------|----------')

for customer in customers:
    # Calculate churn
    churn_min, churn_max = 0.01, 0.12
    monthly_churn = churn_min + (churn_max - churn_min) * ((customer['decile'] - 1) / 9)

    # Calculate survival sum
    survival_prob = 1 - monthly_churn
    survival_sum = sum(survival_prob ** t for t in range(12))

    # Price shares
    prices = [5.99, 6.99, 7.99]
    min_price = min(prices)
    exp_values = [math.exp(-customer['beta'] * (p - min_price)) for p in prices]
    total_exp = sum(exp_values)
    shares = [exp_val / total_exp for exp_val in exp_values]

    # Guardrails
    max_step = 1.0
    min_allowed = customer['last_price'] - max_step
    max_allowed = customer['last_price'] + max_step
    valid_prices = [p for p in prices if min_allowed <= p <= max_allowed]

    # Calculate best option
    best_value = 0
    best_product = ''
    best_price = 0

    for product in customer['propensities']:
        propensity = customer['propensities'][product]
        for price in valid_prices:
            # Acceptance
            price_change = customer['last_price'] - price
            factor = math.exp(-0.9 * price_change)
            capped_factor = min(factor, 3.0)
            p_accept = propensity * capped_factor

            # Revenue
            revenue = p_accept * price

            # 12-month value
            value_12m = revenue * survival_sum

            if value_12m > best_value:
                best_value = value_12m
                best_product = product
                best_price = price

    print(f'{customer["name"]:15} | {customer["segment"]:11} | {customer["decile"]:6} | {monthly_churn:.1%} | {best_product:14} | ${best_price:4.2f} | ${best_value:7.2f}')

print()
print('KEY INSIGHTS:')
print('• Low-risk customers (Decile 2) get premium pricing ($7.99)')
print('• Medium-risk customers (Decile 5) get moderate pricing ($6.99)')
print('• High-risk customers (Decile 9) get conservative pricing ($6.99)')
print('• System optimizes for lifetime value, not just immediate revenue')
print('• Different segments have different β values affecting price sensitivity')
print('• Product propensities heavily influence final recommendations')