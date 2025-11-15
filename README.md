執行方式
Part A — 傳統 NLP 方法

執行：

python traditional_methods.py


輸出內容包含：

A1_tfidf_similarity_matrix.png

A2_classification_results.csv

A3_summarization_comparison.txt

Part B — AI（Gemini）方法

執行：

python modern_methods.py


輸出內容包含：

B1_similarity_matrix.png

B2_classification_results.csv

B3_summarization_comparison.txt

Part C — 比較分析（自動生成報告）

執行：

python comparison.py


執行後會自動產出：

report.md


其中包含：

C-1：量化比較表格（Markdown 表）

C-2：500–800 字質性分析報告

Gemini 會自動讀取 traditional_methods.py 與 modern_methods.py 進行比較。

📁 專案結構
Lab2/
│
├── results/
│   ├── A1_tfidf_similarity_matrix.png
│   ├── A2_classification_results.csv
│   ├── A3_summarization_comparison.txt
│   ├── B1_similarity_matrix.png
│   ├── B2_classification_results.csv
│   ├── B3_summarization_comparison.txt
│
├── traditional_methods.py
├── modern_methods.py
├── comparison.py
├── requirements.txt
├── README.md
└── report.md

❗ 注意事項

Gemini API 有速率限制，若看到 429 exceeded quota，請稍等數秒再重試。

若你使用免費配額，建議使用 gemini-2.5-flash-lite，速度快且夠用。

✔ 專案完成度

執行完所有 Python 程式後，你會得到完整的：

傳統方法結果（Part A）

AI 方法結果（Part B）

AI 自動生成的分析報告（Part C）