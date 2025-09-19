# Smart Pricing Agentic Simulation Notebook

## Overview

This Jupyter notebook (`smart_pricing_agentic_simulation.ipynb`) demonstrates an agentic smart pricing system that simulates personalized pricing optimization for 100 customers across different segments.

## Features

- **Agentic Pricing Flow**: Implements an intelligent pricing system with guardrails and personalization
- **Customer Segmentation**: Simulates three customer segments (Gamers, Opportunity, MustSave)
- **Baseline Comparison**: Compares personalized pricing against a simple baseline strategy
- **Interactive Visualizations**: Multiple charts and analysis plots
- **Comprehensive Analytics**: Segment-level performance metrics and insights
- **File Export**: Saves results to CSV files and charts

## How to Run

1. **Prerequisites**:
   ```bash
   pip install numpy pandas matplotlib seaborn jupyter
   # Optional for interactive widgets:
   pip install ipywidgets
   ```

2. **Open the Notebook**:
   ```bash
   jupyter notebook smart_pricing_agentic_simulation.ipynb
   ```

3. **Run Step by Step**:
   - Execute cells in order from top to bottom
   - Each step includes explanations and expected outputs
   - Visualizations will appear inline in the notebook

## Output Files

The notebook generates several output files in the `agentic_smart_pricing_run/` directory:

- `customers_100.csv` - Customer profiles and characteristics
- `decisions_100.csv` - Detailed pricing decisions and outcomes
- `dashboard_by_segment.csv` - Segment-level performance summary
- `comprehensive_dashboard.png` - Combined visualization charts

## Key Components

### 1. Configuration
- Customer segments and pricing tiers
- Price sensitivity parameters (β)
- Guardrails for pricing stability

### 2. Customer Simulation
- Realistic customer profiles with spending patterns
- Historical purchase behavior
- Product propensities

### 3. Agentic Pricing Logic
- Product selection based on customer propensities
- Price optimization using softmax with segment-specific sensitivity
- Guardrails to prevent excessive price jumps

### 4. Acceptance Modeling
- Price elasticity simulation
- Churn probability modeling
- Expected value calculations

### 5. Performance Analysis
- Acceptance rate improvements
- Revenue uplift calculations
- Segment-level breakdowns

## Expected Results

Typical simulation results show:
- **Acceptance Rate Improvement**: 5-15% over baseline
- **Revenue Uplift**: $50-200 per customer depending on segment
- **Best Performance**: Usually in the "Gamers" segment due to higher price sensitivity

## Customization

You can modify the simulation by changing:

- **Customer segments** in the `SEGMENTS` list
- **Pricing tiers** in the `PRICES` dictionary
- **Price sensitivity** parameters in the `BETA` dictionary
- **Guardrail limits** (`MAX_STEP`, `MAX_TIER_INDEX_IF_HISTORY`)
- **Sample size** by changing the `N` variable

## Troubleshooting

### Common Issues:

1. **Import Errors**: Make sure all required packages are installed
2. **Display Issues**: If plots don't show, try `%matplotlib inline` in a code cell
3. **File Path Errors**: Ensure write permissions for the output directory
4. **Memory Issues**: Reduce `N` if you encounter memory problems

### Error Handling:

The notebook includes comprehensive error handling and will display helpful error messages if something goes wrong. Most issues can be resolved by:

- Restarting the kernel and running cells again
- Checking that all required packages are installed
- Ensuring sufficient disk space for output files

## Educational Value

This notebook serves as both a practical tool and a learning resource for:

- **Agentic Systems**: How AI agents can optimize business decisions
- **Personalization**: Implementing customer-specific pricing strategies
- **A/B Testing**: Comparing personalized vs. baseline approaches
- **Data Analysis**: Working with customer segmentation and performance metrics
- **Business Intelligence**: Revenue optimization and customer lifetime value

## Next Steps

After running the simulation, you can:

1. **Analyze Results**: Examine the CSV outputs for detailed insights
2. **Modify Parameters**: Experiment with different pricing strategies
3. **Extend the Model**: Add more customer attributes or pricing tiers
4. **Production Implementation**: Adapt the logic for real-world applications

---

**Happy simulating! 🚀**