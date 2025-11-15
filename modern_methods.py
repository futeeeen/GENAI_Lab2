import os
import pandas as pd
import math
import jieba
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

import google.generativeai as genai
import os
import time
import json

# 初始化模型
model = None

"""
B1: 語意相似度計算
"""
def ai_similarity(text1, text2, api_key):
    """
    
    """
    global model
    if model is None:
        genai.configure(api_key=API_KEY)
        print("API Key 已成功從環境變數載入。")

        # 初始化模型
        model = genai.GenerativeModel('models/gemini-2.5-flash-lite')
        print("模型初始化完成！")
    
    prompt = f"""
    請評估以下兩段文字的語意相似度。
    考慮因素:
    1. 主題相關性
    2. 語意重疊程度
    3. 表達的觀點是否一致
    
    文字1 : {text1}
    文字2 : {text2}
    
    請只回答一個0-100的數字，代表相似度百分比。
    """
    
    # 呼叫 API 並取得回應
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        score = float(text)
        return min(max(score, 0), 100)
    except Exception as e:
        print(f"⚠️ AI 相似度計算錯誤: {e}")
        return 0

# ========== 視覺化與儲存 ==========
def img_crt(similarity_matrix):
    plt.figure(figsize=(6, 5))
    plt.imshow(similarity_matrix, cmap='YlGnBu', vmin=0, vmax=100)
    plt.colorbar(label="similarity (%)")
    plt.title("AI similarity_matrix (gemini-2.5-flash-lite)")
    plt.xticks(range(n), [f"Doc{i+1}" for i in range(n)])
    plt.yticks(range(n), [f"Doc{i+1}" for i in range(n)])
    plt.tight_layout()

    img_path = "results/B1_similarity_matrix.png"
    plt.savefig(img_path)
    plt.close()
    print(f"✅ 相似度矩陣圖已儲存至: {img_path}")

"""
B2: 基於規則的文本分類（情感分類 + 主題分類）
"""
def ai_classify(text, api_key):
    global model
    if model is None:
        genai.configure(api_key=API_KEY)
        print("API Key 已成功從環境變數載入。")

        # 初始化模型
        model = genai.GenerativeModel('models/gemini-2.5-flash-lite')
        print("模型初始化完成！")
        
    prompt = f"""
    text : {text}
    請將text的內容進行多維度分析並按照以下返回格式的範例做回應。
    請根據輸入文字回傳結果，格式如下，且不要加上任何 Markdown 標記：
    {{
        "sentiment": "正面/負面/中性",
        "topic": "主題類別",
        "confidence": 0.95
    }}
    """
    response = model.generate_content(prompt)
    
    text_response = response.text.strip()
    print(text_response)
    # 嘗試解析為 JSON 格式
    try:
        result = json.loads(text_response)
    except json.JSONDecodeError:
        # 若不是合法 JSON，則手動包裝
        result = {"sentiment": "未知", "topic": "未知", "confidence": 0.0, "raw": text_response}

    return result
"""
A3: 統計式自動摘要
"""
def ai_summarize(text, max_length, api_key):
    global model
    if model is None:
        genai.configure(api_key=API_KEY)
        print("API Key 已成功從環境變數載入。")

        # 初始化模型
        model = genai.GenerativeModel('models/gemini-2.5-flash-lite')
        print("模型初始化完成！")
    prompt = f"""
    text = {text}
    根據text內容提供文本長度為{max_length}的摘要，並且語句要通順。
    """
    response = model.generate_content(prompt)
    return response.text


# ========== 主程式 ==========
if __name__ == "__main__":
    
    # 讀取名為 "GEMINI_API_KEY" 的環境變數
    API_KEY = os.environ.get("GEMINI_API_KEY")

    if not API_KEY:
        raise ValueError("錯誤：尚未設定 GEMINI_API_KEY 環境變數。")
    
    """
    B1 Part
    """
    print("=== 執行B1 part ===")
    # 測試資料
    documents = [
        "人工智慧正在改變世界，機器學習是其核心技術",
        "深度學習推動了人工智慧的發展，特別是在圖像識別領域",
        "今天天氣很好，適合出去運動",
        "機器學習和深度學習都是人工智慧的重要分支",
        "運動有益健康，每天都應該保持運動習慣"
    ]

    n = len(documents)
    similarity_matrix = np.zeros((n, n))

    # 逐對計算相似度
    for i in range(n):
        for j in range(n):
            if i == j:
                similarity_matrix[i][j] = 100.0
            elif i < j:
                print(f" 計算第 {i+1}-{j+1} 對句子相似度...")
                score = ai_similarity(documents[i], documents[j], API_KEY)
                similarity_matrix[i][j] = similarity_matrix[j][i] = score
                time.sleep(2)  # 避免 API 過快被限制
    
    # ===================== 視覺化 =====================
    img_crt(similarity_matrix)
    
    """
    B2 Part
    """
    print("")
    print("=== 執行B2 part ===")
    test_texts = [
        "這家餐廳的牛肉麵真的太好吃了，湯頭濃郁，麵條Q彈，下次一定再來！",
        "最新的AI技術突破讓人驚豔，深度學習模型的表現越來越好",
        "這部電影劇情空洞，演技糟糕，完全是浪費時間",
        "每天慢跑5公里，配合適當的重訓，體能進步很多"
    ]
    
    results = []

    for idx, text in enumerate(test_texts, 1):
        print(f"\n 分析第 {idx} 段文字 ...")
        result = ai_classify(text, API_KEY)
        result["text"] = text
        results.append(result)
        time.sleep(2)  # 保險延遲

    # 轉成 DataFrame 並輸出
    df = pd.DataFrame(results, columns=["text", "sentiment", "topic", "confidence"])
    print("\n=== 分析結果 ===")
    print(df)

    # 儲存結果
    df.to_csv("results/B2_classification_results.csv", index=False, encoding="utf-8-sig")
    print("\n💾 結果已儲存為 B2_classification_results.csv")
    
    """
    B3 Part
    """
    print("")
    print("=== 執行B3 part ===")
    # ================= 測試文章 =================
    text = """
    人工智慧（AI）的發展正在深刻改變我們的生活方式。從早上起床時的智慧鬧鐘，
    到通勤時的路線規劃，再到工作的各種輔助工具，AI 無處不在。

    在醫療領域，AI 協助醫生進行疾病診斷，提高了診斷的準確率和效率。
    透過分析大量的醫療影像和病歷資料，AI 能夠發現人眼容易忽略的細節，
    為患者提供更好的治療方案。

    教育方面，AI 個人化學習系統能夠根據每個學生的學習進度和特點，
    提供客製化的教學內容。這種因材施教的方式，讓學習變得更加高效和有趣。

    然而，AI 的快速發展也帶來了一些挑戰。首先是就業問題，
    許多傳統工作可能會被 AI 取代。其次是隱私和安全問題，
    AI 系統需要大量數據來訓練，如何保護個人隱私成為重要議題。
    最後是倫理問題，AI 的決策過程往往缺乏透明度，可能會產生偏見或歧視。

    面對這些挑戰，我們需要在推動 AI 發展的同時，
    建立相應的法律法規和倫理準則。只有這樣，才能確保 AI 技術為人類福祉服務，
    創造一個更美好的未來。
    """
    max_length = 200
    response = ai_summarize(text, max_length, API_KEY)
    # 輸出結果
    output_text = (
        "====== 原文摘要結果 ======\n"
        + response
    )

    # 儲存到檔案
    os.makedirs("results", exist_ok=True)
    output_path = os.path.join("results", "B3_summarization_comparison.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_text)

    print("\n"+output_text)
    print(f"\n✅ 已將結果儲存至： {output_path}")
    
    
    
    