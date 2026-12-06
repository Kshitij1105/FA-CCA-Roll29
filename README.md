# Financial Analytics CCA — Roll No. 29

**Student:** Kshitij Hemanth  
**USN:** 1BY23CB029  
**Course:** Financial Analytics (BCB701)  
**Institution:** BMS Institute of Technology and Management, Bengaluru

## Project overview
This project analyses five assigned Indian equities—ADANIPORTS, TECHM, SIEMENS, TCS and MARUTI—against the NIFTY 50 benchmark, with ETH-USD as the crypto comparison asset. Python/yfinance is used for data collection and visualization; Snowflake SQL is used for cloud data storage, cleaning and financial analytics.

## Assigned parameters
- Period: 1 November 2022 to 31 October 2025
- Risk-free rate: 6.9%
- VaR: 95% confidence, 10 trading days
- Notional: INR 10,00,000
- Maximum stock weight: 50%
- Credit scenario: PD 5%, recovery 60%, LGD 40%, EAD INR 10,00,000

## Repository contents
- `FA_CCA_Roll29.ipynb`: Colab notebook for downloading data, analyses and charts.
- `FA_CCA_Roll29_Snowflake.sql`: Core Snowflake setup, preparation and analytics.
- `SUPPLEMENTAL_ANALYSES.sql`: Additional Sortino, ranking, drawdown and rolling-correlation queries.
- `FA_CCA_Roll29_Analysis.py`: Reproducible Python workflow for data download, return analytics, VaR, portfolio optimization and colour charts.
- `requirements.txt`: Python package requirements.
- `.gitignore`: Excludes credentials, keys, generated raw data and local output folders.

**Report and evidence files:** The PDF/DOCX report and screenshot/chart collection have been prepared as separate downloads in the ChatGPT conversation. They are not yet stored in this GitHub repository. The original `all_prices.csv` and the full executed Snowsight worksheet `KSHITIJ.sql` also need to be added before final submission.

## Execution
1. Open the notebook in Google Colab.
2. Run its installation and Yahoo Finance download cells to generate `all_prices.csv`.
3. In Snowflake, create/use warehouse `FA_WH`, database `FA_DB` and schema `MARKET`.
4. Upload `all_prices.csv` to `FA_DB.MARKET.ALL_PRICES`.
5. Execute the core SQL worksheet.
6. Execute the supplemental SQL after the `RETURNS` view exists.
7. Compare the resulting SQL output with the saved report figures.

## Observed data checks
The Snowflake load confirmation showed 5,548 inserted rows. The common NIFTY trading calendar has 742 rows for each of the five equities and NIFTY 50; ETH-USD contained 1,096 raw daily observations before alignment. The aligned return series contains 741 observations per instrument.

## Important submission notes
- The full live Snowsight worksheet was named `KSHITIJ.sql`. The core starter file included here is not a byte-for-byte export of that live worksheet. Export the final live worksheet from Snowsight and add it as `KSHITIJ_Executed_Worksheet.sql` before final academic submission.
- The original `all_prices.csv` was not available in the packaged project directory. Regenerate it by running the notebook's download cell and include it if the instructor requires the source CSV.
- Do not commit Snowflake passwords, tokens, private keys or other credentials. The raw CSV should only be published if permitted by the course/instructor and data-source terms.

## Integrity declaration
The basket and parameters in this project are those assigned for roll number R = 29.