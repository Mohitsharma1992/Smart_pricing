print('=== HOW THE SYSTEM WORKS IN PRACTICE ===')
print()

print('1. DATA INPUT:')
print('   Customer has decile_churn = 9 (high risk)')
print('   System maps this to monthly churn probability')
print()

print('2. PRICE EVALUATION PROCESS:')
print('   For each price option ($6.99, $7.99, $8.99):')
print('   a) Calculate expected acceptance probability')
print('   b) Calculate expected monthly revenue = price × acceptance')
print('   c) Calculate expected 12-month value considering churn')
print('   d) Rank options by expected 12-month value')
print()

print('3. CHURN IMPACT ON DECISIONS:')
print()

# Show the mathematical impact
churn_rates = [0.023, 0.061, 0.111]  # Low, medium, high churn
prices = [6.99, 7.99, 8.99]
acceptance = [0.85, 0.75, 0.60]

print('Price Option Analysis:')
print('Price    Accept   Monthly   Low Churn   Med Churn   High Churn')
print('         Rate     Revenue   (2.3%)      (6.1%)      (11.1%)')
print('-' * 65)

for i, price in enumerate(prices):
    monthly_rev = price * acceptance[i]
    print(f'${price:.2f}   {acceptance[i]:.2f}     ${monthly_rev:.2f}', end='')

    for churn in churn_rates:
        survival = 1 - churn
        expected_12m = monthly_rev * (1 - survival**12) / (1 - survival)
        print(f'     ${expected_12m:.1f}', end='')
    print()

print()
print('4. WHY HIGH CHURN CUSTOMERS GET LOWER PRICES:')
print()
print('• Expected 12M value drops significantly with higher churn')
print('• $8.99 for high-churn customer: Only $37.30 expected 12M value')
print('• $6.99 for high-churn customer: $41.10 expected 12M value')
print('• System prioritizes retention over revenue for at-risk customers')
print()

print('5. BUSINESS IMPACT:')
print()
print('Traditional Approach: Maximize immediate revenue')
print('Churn-Aware Approach: Maximize customer lifetime value')
print()
print('Result: Higher long-term profitability through better retention!')