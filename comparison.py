import os
import time
import json
import google.generativeai as genai

# ========= 全域模型 =========
model = None

def init_model(api_key):
    """只初始化一次 Gemini 模型"""
    global model
    if model is None:
        genai.configure(api_key=api_key)
        print("[Model] 初始化 Gemini 2.5 Flash Lite ...")
        model = genai.GenerativeModel("models/gemini-2.5-flash-lite")
    return model


# ========= 讀取純文字 =========
def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ========= 讀取圖片 Bytes =========
def read_image(path):
    with open(path, "rb") as f:
        return f.read()


# ========= 主比較報告產生 =========
def generate_comparison_report(api_key):

    model = init_model(api_key)

    print("\n=== 生成 Part C 比較分析報告 ===\n")

    # ========== 載入資料 ==========
    modern_code = read_text("modern_methods.py")
    traditional_code = read_text("traditional_methods.py")


    print("已載入所有資料，正在讓 AI 進行跨方法分析 ...")

    # ========== AI 多模態分析 ==========
    PROMPT = f"""
你是一位資料科學與自然語言處理專家。

我將提供你兩份 Python 程式碼：
1. 傳統方法：traditional_methods.py  
2. AI 方法：modern_methods.py  

這兩份程式碼都包含三種 NLP 任務：
- 相似度計算
- 文本分類
- 自動摘要

請依照提供的程式碼內容，完成以下兩個部分：

=====================================================
C-1：量化比較
=====================================================

請根據 **程式碼本身的邏輯、複雜度、支援度、計算方式、可擴充性** 等特性，  
填寫下表（Markdown 表格）。

注意：  
- 若程式碼中無法得出準確率，可用「—」或合理預估  
- 處理時間請依照演算法特性提供合理比較（例如：TF-IDF 屬快，AI 模型屬慢）  
- 成本：AI 模型需 API，傳統方法為 0  
- 支援類別數：TF-IDF 需人工定義、有限；AI 可處理「無限類別」  
- 自動摘要評估指標：資訊保留度、語句通順度、長度控制

表格格式（請依照此格式回傳，不可修改）：

| 評估指標 | TF-IDF / 傳統方法 | GPT-4o / AI 方法 |
|---------|------------------|------------------|
| **相似度計算** | | |
| 準確率 |  |  |
| 處理時間 |  |  |
| 成本 |  |  |
| **文本分類** | | |
| 準確率 |  |  |
| 處理時間 |  |  |
| 支援類別數 |  |  |
| **自動摘要** | | |
| 資訊保留度 |  |  |
| 語句通順度 |  |  |
| 長度控制 |  |  |

=====================================================
C-2：質性分析
=====================================================

請撰寫總字數 **500–800 字** 重點分析報告，不用前言只要結論。  
字數限制內需包含（各項目簡述即可，請全部涵蓋，且需以自然段落撰寫）：

1. **方法特性比較**
   - 傳統方法的優勢與限制
   - AI 方法的優勢與限制
   - 兩者適用的情境與場景差異

2. **實作心得**
   - 依照程式碼特性推測可能遇到的實作困難
   - 使用兩種方法後的理解與感受
   - 對未來學習與應用的方向建議

3. **應用建議**
   - 什麼情況下適合用傳統方法？
   - 什麼情況下應該用 AI？
   - 如何結合兩者以發揮最大效益？

=====================================================
請將你的最終輸出整理成 **Markdown 格式**：
- 先呈現 C-1 表格  
- 接著呈現 C-2 分析文章  
- 不要加入額外說明、程式碼、或其他資訊

以下是兩份程式碼：

-----------------------------------------------------
【traditional_methods.py】
{traditional_code}
-----------------------------------------------------

-----------------------------------------------------
【modern_methods.py】
{modern_code}
-----------------------------------------------------
請開始分析。
"""

    response = model.generate_content(
        [
            PROMPT
        ]
    )

    report = response.text

    # ========== 儲存 report.md ==========
    with open("report.md", "w", encoding="utf-8") as f:
        f.write(report)

    print("\n🎉 report.md 已成功產生於同層資料夾！")

# =========================
#   主程式執行
# =========================
if __name__ == "__main__":
    # 讀取名為 "GEMINI_API_KEY" 的環境變數
    API_KEY = os.environ.get("GEMINI_API_KEY")

    if not API_KEY:
        raise ValueError("錯誤：尚未設定 GEMINI_API_KEY 環境變數。")

    generate_comparison_report(API_KEY)
