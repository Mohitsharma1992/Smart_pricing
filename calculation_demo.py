print('=== COMPLETE STEP-BY-STEP CALCULATION EXAMPLE ===')
print('Customer: Sarah Johnson (Gamers, Decile 2, Last Price $6.99)')
print()

import math

# Customer inputs
customer_name = 'Sarah Johnson'
segment = 'Gamers'
decile = 2
last_price = 6.99
propensities = {'SEPP': 0.3, 'LOP': 0.5, 'TEPP': 0.2}
beta = 0.4
prices = [5.99, 6.99, 7.99]

print('INPUTS:')
print(f'• Segment: {segment} (β = {beta})')
print(f'• Decile: {decile}')
print(f'• Last Price: ${last_price:.2f}')
print(f'• Product Propensities: SEPP={propensities["SEPP"]}, LOP={propensities["LOP"]}, TEPP={propensities["TEPP"]}')
print()

# STEP 1: Churn Mapping
print('STEP 1: CHURN PROBABILITY MAPPING')
churn_min, churn_max = 0.01, 0.12
monthly_churn = churn_min + (churn_max - churn_min) * ((decile - 1) / 9)
print(f'Formula: Monthly_Churn = 0.01 + (0.12 - 0.01) × (({decile} - 1) / 9)')
print(f'Result: Monthly_Churn = {monthly_churn:.3f} ({monthly_churn*100:.1f}%)')
print()

# STEP 2: Price Shares
print('STEP 2: PRICE SHARE CALCULATION (Softmax)')
min_price = min(prices)
exp_values = [math.exp(-beta * (p - min_price)) for p in prices]
total_exp = sum(exp_values)
shares = [exp_val / total_exp for exp_val in exp_values]

print(f'β = {beta}, Min_Price = ${min_price:.2f}')
print('Price   | exp(-β×Δp) | Share')
print('--------|-------------|------')
for i, price in enumerate(prices):
    print(f'${price:6.2f} | {exp_values[i]:11.4f} | {shares[i]:.3f}')
print()

# STEP 3: Product Scores
print('STEP 3: PRODUCT × PRICE SCORES')
print('Formula: Score = Propensity × Price_Share')
print()
print('Product | Price  | Propensity | Share | Score')
print('--------|--------|------------|-------|------')
for product in propensities:
    propensity = propensities[product]
    for i, price in enumerate(prices):
        score = propensity * shares[i]
        print(f'{product:6}  | ${price:5.2f} | {propensity:10.1f} | {shares[i]:5.3f} | {score:.3f}')
print()

# STEP 4: Guardrails
print('STEP 4: GUARDRAILS APPLICATION')
max_step = 1.0
min_allowed = last_price - max_step
max_allowed = last_price + max_step
valid_prices = [p for p in prices if min_allowed <= p <= max_allowed]

print(f'MAX_STEP = ${max_step:.2f}')
print(f'Last Price = ${last_price:.2f}')
print(f'Allowed Range: ${min_allowed:.2f} to ${max_allowed:.2f}')
print(f'Valid Prices: {[f"${p:.2f}" for p in valid_prices]}')
print()

# STEP 5: Acceptance
print('STEP 5: ACCEPTANCE PROBABILITY CALCULATION')
elasticity = -0.9
print(f'PRICE_ELASTICITY = {elasticity}')
print('Formula: P_Accept = Propensity × exp(Elasticity × (Last_Price - New_Price))')
print()

acceptances = {}
print('Product | Price  | ΔPrice | Factor | P_Accept')
print('--------|--------|--------|--------|---------')
for product in propensities:
    propensity = propensities[product]
    acceptances[product] = {}
    for price in valid_prices:
        price_change = last_price - price
        factor = math.exp(elasticity * price_change)
        capped_factor = min(factor, 3.0)
        p_accept = propensity * capped_factor
        acceptances[product][price] = p_accept
        print(f'{product:6}  | ${price:5.2f} | {price_change:+6.2f} | {capped_factor:6.3f} | {p_accept:.3f}')
print()

# STEP 6: Expected Revenue
print('STEP 6: EXPECTED MONTHLY REVENUE')
print('Formula: E[Revenue] = P_Accept × Price')
print()

revenues = {}
print('Product | Price  | P_Accept | E[Revenue]')
print('--------|--------|----------|-----------')
for product in propensities:
    revenues[product] = {}
    for price in valid_prices:
        p_accept = acceptances[product][price]
        revenue = p_accept * price
        revenues[product][price] = revenue
        print(f'{product:6}  | ${price:5.2f} | {p_accept:8.3f} | ${revenue:9.2f}')
print()

# STEP 7: 12-Month Value
print('STEP 7: EXPECTED 12-MONTH VALUE')
survival_prob = 1 - monthly_churn
survival_sum = sum(survival_prob ** t for t in range(12))
print(f'Survival_Prob = 1 - {monthly_churn:.3f} = {survival_prob:.3f}')
print(f'Survival_Sum = Σ({survival_prob:.3f})^t for t=0 to 11 = {survival_sum:.3f}')
print('Formula: E[12M_Value] = E[Revenue] × Survival_Sum')
print()

values_12m = {}
print('Product | Price  | E[Revenue] | E[12M_Value]')
print('--------|--------|-------------|-------------')
for product in propensities:
    values_12m[product] = {}
    for price in valid_prices:
        revenue = revenues[product][price]
        value_12m = revenue * survival_sum
        values_12m[product][price] = value_12m
        print(f'{product:6}  | ${price:5.2f} | ${revenue:10.2f} | ${value_12m:10.2f}')
print()

# STEP 8: Final Ranking
print('STEP 8: FINAL RANKING & SELECTION')
all_options = []
for product in propensities:
    for price in valid_prices:
        value_12m = values_12m[product][price]
        p_accept = acceptances[product][price]
        revenue = revenues[product][price]
        all_options.append((product, price, value_12m, p_accept, revenue))

all_options.sort(key=lambda x: x[2], reverse=True)

print('Rank | Product | Price  | 12M_Value | P_Accept | Revenue')
print('-----|---------|--------|-----------|----------|--------')
for rank, (product, price, value_12m, p_accept, revenue) in enumerate(all_options[:3], 1):
    print(f'{rank:3}   | {product:6}  | ${price:5.2f} | ${value_12m:8.2f}  | {p_accept:.1%}   | ${revenue:.2f}')

print()
best_product, best_price, best_value, best_acceptance, best_revenue = all_options[0]
print(f'🎯 FINAL RECOMMENDATION: {best_product} at ${best_price:.2f}')
print(f'   Expected 12-month value: ${best_value:.2f}')
print(f'   Expected acceptance: {best_acceptance:.1%}')
print(f'   Expected monthly revenue: ${best_revenue:.2f}')
print(f'   Monthly churn risk: {monthly_churn:.1%}')
print()

print('WHY THIS RECOMMENDATION?')
print('• LOP has highest propensity (0.5) - best product fit')
print('• $7.99 maximizes revenue while staying within guardrails')
print('• Low churn risk (2.2%) allows premium pricing')
print('• Gamers segment tolerates price increases well')
print('• Highest expected lifetime value among all options')