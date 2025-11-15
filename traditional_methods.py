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


# ========== 手動計算部分 ==========
def calculate_tf(word_dict, total_words):
    """
    計算詞頻 (TF)
    Args:
        word_dict: 詞彙計數字典
        total_words: 總詞數
    Returns:
        tf_dict: TF 值字典
    """
    tf_dict = {}
    for word, count in word_dict.items():
        tf_dict[word] = count / total_words
    return tf_dict


def calculate_idf(documents, word):
    """
    計算逆文件頻率 (IDF)
    Args:
        documents: 文件列表
        word: 目標詞彙
    Returns:
        idf: IDF 值
    """
    N = len(documents)
    containing_docs = sum(1 for doc in documents if word in doc)
    idf = math.log(N / (1 + containing_docs))
    return idf


# ========== 視覺化與儲存 ==========
def img_crt(manual_similarity, sklearn_similarity):
    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(manual_similarity, cmap='YlGnBu')
    plt.title("手動 TF-IDF 相似度")
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.imshow(sklearn_similarity, cmap='YlGnBu')
    plt.title("sklearn TF-IDF 相似度")
    plt.colorbar()

    plt.tight_layout()

    output_path = os.path.join("results", "A1_tfidf_similarity_matrix.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"\n✅ 圖片已儲存至：{output_path}")

"""
A2: 基於規則的文本分類（情感分類 + 主題分類）
"""

# =============================
# A2_1 情感分類器
# =============================

class RuleBasedSentimentClassifier:
    def __init__(self):
        # 建立正負面詞彙庫
        self.positive_words = ['好', '棒', '優秀', '喜歡', '推薦', '滿意', '開心', '值得', '精彩', '完美']
        self.negative_words = ['差', '糟', '失望', '討厭', '不推薦', '浪費', '無聊', '爛', '糟糕', '差勁']
        # 加入否定詞處理
        self.negation_words = ['不', '沒', '無', '非', '別']

    def classify(self, text):
        """
        分類邏輯：
        1. 計算正負詞數量
        2. 處理否定詞（否定詞 + 正面詞 → 負面）
        3. 返回：正面 / 負面 / 中性
        """
        text = text.strip()
        pos_count = 0
        neg_count = 0

        words = list(text)  # 中文逐字處理

        for i, w in enumerate(words):
            # 判斷是否是正面或負面詞
            if w in self.positive_words:
                # 如果前面一字是否定詞，反轉情緒
                if i > 0 and words[i-1] in self.negation_words:
                    neg_count += 1
                else:
                    pos_count += 1
            elif w in self.negative_words:
                if i > 0 and words[i-1] in self.negation_words:
                    pos_count += 1
                else:
                    neg_count += 1

        # 判斷結果
        if pos_count > neg_count:
            return "正面"
        elif neg_count > pos_count:
            return "負面"
        else:
            return "中性"


# =============================
# A2_2 主題分類器
# =============================

class TopicClassifier:
    def __init__(self):
        self.topic_keywords = {
            '科技': ['AI', '人工智慧', '電腦', '軟體', '程式', '演算法'],
            '運動': ['運動', '健身', '跑步', '游泳', '球類', '比賽'],
            '美食': ['吃', '食物', '餐廳', '美味', '料理', '烹飪'],
            '旅遊': ['旅行', '景點', '飯店', '機票', '觀光', '度假']
        }

    def classify(self, text):
        """回傳最可能的主題"""
        scores = {topic: 0 for topic in self.topic_keywords}

        for topic, keywords in self.topic_keywords.items():
            for kw in keywords:
                if kw in text:
                    scores[topic] += 1

        # 選出分數最高的主題
        best_topic = max(scores, key=scores.get)
        if scores[best_topic] == 0:
            return "未知"
        return best_topic

"""
A3: 統計式自動摘要
"""

class StatisticalSummarizer:
    def __init__(self):
        # 載入停用詞
        self.stop_words = set(['的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '上', '也', '很', '到', '說', '要', '去', '你'])

    def clean_text(self, text):
        """移除多餘符號"""
        return re.sub(r'[^\u4e00-\u9fa5A-Za-z0-9，。！？、\s]', '', text)

    def sentence_score(self, sentence, word_freq, position, total_sentences):
        """計算句子重要性分數"""
        words = [w for w in jieba.lcut(sentence) if w not in self.stop_words and len(w.strip()) > 1]
        if not words:
            return 0
        
        # 1 詞頻得分
        freq_score = sum(word_freq.get(w, 0) for w in words) / len(words)
        
        # 2 位置加權（首句與尾句略加權）
        pos_weight = 1.0
        if position == 0 or position == total_sentences - 1:
            pos_weight = 1.2
        
        # 3 句長調整（太短或太長扣分）
        length = len(words)
        if length < 5:
            len_weight = 0.8
        elif length > 25:
            len_weight = 0.9
        else:
            len_weight = 1.0
        
        # 4 專有詞（英文大寫字母或數字）
        proper_nouns = len(re.findall(r'[A-Z0-9]+', sentence))
        noun_weight = 1.0 + 0.1 * proper_nouns
        
        return freq_score * pos_weight * len_weight * noun_weight

    def summarize(self, text, ratio=0.3):
        """生成摘要"""
        text = self.clean_text(text)
        sentences = re.split(r'[。！？]', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
        total_sentences = len(sentences)
        if total_sentences == 0:
            return ""
        
        # 分詞計算詞頻
        words = [w for s in sentences for w in jieba.lcut(s) if w not in self.stop_words and len(w.strip()) > 1]
        word_freq = Counter(words)
        for w in word_freq:
            word_freq[w] = word_freq[w] / max(word_freq.values())

        # 計算每句分數
        scores = [self.sentence_score(s, word_freq, i, total_sentences) for i, s in enumerate(sentences)]
        
        # 選前 ratio 比例句子
        top_n = max(1, int(total_sentences * ratio))
        ranked_sentences = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)
        selected = [s for s, _ in ranked_sentences[:top_n]]
        
        # 保持原文順序
        summary = [s for s in sentences if s in selected]
        return "。".join(summary) + "。"


# ========== 主程式 ==========
if __name__ == "__main__":
    """
    A1 Part
    """
    print("=== 執行A1 part ===")
    # 測試資料
    documents = [
        "人工智慧正在改變世界，機器學習是其核心技術",
        "深度學習推動了人工智慧的發展，特別是在圖像識別領域",
        "今天天氣很好，適合出去運動",
        "機器學習和深度學習都是人工智慧的重要分支",
        "運動有益健康，每天都應該保持運動習慣"
    ]

    # 1 分詞
    tokenized_docs = [list(jieba.cut(doc)) for doc in documents]

    # 2 建立所有文件的詞彙表
    all_words = set(word for doc in tokenized_docs for word in doc)

    # 3 手動計算 TF-IDF 向量
    tfidf_vectors = []

    for doc in tokenized_docs:
        word_dict = Counter(doc)
        total_words = sum(word_dict.values())

        tf_dict = calculate_tf(word_dict, total_words)

        tfidf_dict = {}
        for word in all_words:
            tf_value = tf_dict.get(word, 0)
            idf_value = calculate_idf(tokenized_docs, word)
            tfidf_dict[word] = tf_value * idf_value

        # 轉成向量（詞彙順序固定）
        tfidf_vectors.append([tfidf_dict[word] for word in all_words])

    tfidf_vectors = np.array(tfidf_vectors)

    # 4 計算餘弦相似度
    manual_similarity = cosine_similarity(tfidf_vectors)
    print("手動 TF-IDF 相似度矩陣：")
    print(np.round(manual_similarity, 3))


    # ========== sklearn 實作部分 ==========
    vectorizer = TfidfVectorizer(tokenizer=jieba.lcut)
    tfidf_matrix = vectorizer.fit_transform(documents)
    sklearn_similarity = cosine_similarity(tfidf_matrix)

    print("\nscikit-learn 相似度矩陣：")
    print(np.round(sklearn_similarity, 3))
    # ========== 視覺化與儲存 ==========
    img_crt(manual_similarity, sklearn_similarity)

    """
    A2 Part
    """
    print("")
    print("=== 執行A2 part ===")
    test_texts = [
        "這家餐廳的牛肉麵真的太好吃了，湯頭濃郁，麵條Q彈，下次一定再來！",
        "最新的AI技術突破讓人驚豔，深度學習模型的表現越來越好",
        "這部電影劇情空洞，演技糟糕，完全是浪費時間",
        "每天慢跑5公里，配合適當的重訓，體能進步很多"
    ]

    sentiment_clf = RuleBasedSentimentClassifier()
    topic_clf = TopicClassifier()

    results = []

    print("=== 文本分類結果 ===")
    for text in test_texts:
        sentiment = sentiment_clf.classify(text)
        topic = topic_clf.classify(text)
        print(f"文本: {text}")
        print(f"➡ 主題分類: {topic}　|　情感分類: {sentiment}")
        print("-" * 60)
        results.append({"text": text, "topic": topic, "sentiment": sentiment})
        
    # 建立 results 資料夾
    os.makedirs("results", exist_ok=True)
    # 輸出 CSV
    df = pd.DataFrame(results)
    output_path = os.path.join("results", "A2_classification_results.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n✅ 結果已儲存至：{output_path}")
    
    """
    A3 Part
    """
    print("")
    print("=== 執行A3 part ===")
    # ================= 測試文章 =================
    article = """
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

    summarizer = StatisticalSummarizer()
    summary = summarizer.summarize(article, ratio=0.4)

    # 輸出結果
    output_text = (
        "====== 原文摘要結果 ======\n"
        + summary
    )

    # 儲存到檔案
    os.makedirs("results", exist_ok=True)
    output_path = os.path.join("results", "A3_summarization_comparison.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(output_text)
    print(f"\n✅ 已將結果儲存至： {output_path}")
    
    
    
    