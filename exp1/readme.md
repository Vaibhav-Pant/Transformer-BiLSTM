Experiment: OLID Dataset Preprocessing
Date: YYYY-MM-DD
Purpose: Prepare OLID dataset for text classification experiments (levels a, b, c)
Source: OLID v1.0
Steps:
1. Copy raw CSVs and TSVs into raw/
2. Merge labels and tweets using ID
3. Clean tweets: remove @USER, URLs, remove '#' symbol, lowercase text
4. Save processed CSVs in processed/
5. Maintain logs of all actions
Outcome:
- Ready-to-use processed OLID dataset per level
- Data integrity preserved (raw files untouched)
