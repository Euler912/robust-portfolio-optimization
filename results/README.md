# Results provenance

The two CSV files are transcriptions of the original Colab output, not newly executed market-data results. The 95% sweep contains all 10 gamma values; joint_winners.csv contains only the 8 joint winners from the 80-point grid. The complete numerical 80-row table and original portfolio time series were not supplied. Running the code regenerates the full grid, heatmaps and monthly records in results/generated/. Yahoo adjusted prices can be revised, so exact reproduction is not guaranteed.

The included chart gamma_sweep_95.svg is drawn from the supplied 95% table. joint_wins_grid.svg shows the reported binary outcome (not a numerical delta heatmap). The reported counts imply that all 8 positive Sharpe differences and all 8 positive cumulative-return differences occur in the same 8 cells.
