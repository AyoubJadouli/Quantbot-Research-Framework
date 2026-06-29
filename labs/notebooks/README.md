No notebooks are required for P0.

- `cross_pair_volume_perturbation_strategy.ipynb`: research-only top-10 cross-pair daily rotation notebook. It selects one pair per day from prior-day quote-volume shock plus price perturbation, simulates filtered hourly paper trades, and plots green win dots / red loss dots.
- `all4one_cnn_lstm_45m_research_pipeline.ipynb`: research-only fixed 45m all-symbol CNN+LSTM notebook. Parameters are defined at the top, then it builds the candidate tensor dataset, chooses chronological validation folds, trains/tests the acceptance model, and plots all ten halal pairs over the same period with buy and win/loss sell markers.
- `all4one_cnn_lstm_45m_visual_audit.ipynb`: lighter visual notebook for changing the fold or date window and replotting the ten pair close charts with blue buy markers, green winning sells, and red losing sells.
- `backtested_strategy_period_visualizer.ipynb`: generic period visualizer for any saved backtest/paper strategy trades CSV. Edit the first cell to choose the strategy, symbols, folds, and date windows; it generates ten-pair buy/sell charts, equity curves, period summaries, and symbol breakdown CSVs.
