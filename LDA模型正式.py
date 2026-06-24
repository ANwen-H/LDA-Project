import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import jieba
import logging
import os
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel,Word2Vec
from wordcloud import WordCloud
import pyLDAvis.gensim_models
from tqdm import tqdm  # 用于进度条
from pymannkendall import original_test


"""整体的代码结构使用LDA模型进行主题建模，然后通过关键词评分机制确定绿色主题，最后计算每个季度中绿色主题的文档占比来生成趋势图，"""

# 配置日志
logging.basicConfig(
    format='%(asctime)s : %(levelname)s : %(message)s',
    level=logging.INFO,
    handlers=[
        logging.FileHandler("lda_analysis.log"),
        logging.StreamHandler()
    ]
)

"""中文文本预处理"""
def preprocess_text(text):
    """中文文本预处理（包含异常处理）"""
    try:
        if pd.isna(text):
            return []
        # 结巴分词 + 去除停用词
        words = jieba.lcut(str(text))
        # 基本过滤（可根据需要添加自定义停用词）
        return [word.strip() for word in words if len(word) > 1 and not word.isspace()]
    except Exception as e:
        logging.error(f"文本处理失败: {str(e)}")
        return []

"""自动选择最优主题数"""
def best_theme(data, corpus, dictionary):

    logging.info("\n开始主题数优化分析...")

    min_topics = 2
    max_topics = 5  # 根据数据量调整上限
    step = 1
    perplexities = []
    coherences = []
    texts = data['tokens'].tolist()

    results = []
    for num_topics in range(min_topics, max_topics + 1, step):
        # 训练LDA模型
        lda_model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            random_state=42,
            passes=10,
            alpha='auto'
        )

        # 计算困惑度（添加异常处理）
        try:
            perplexity = np.exp(lda_model.log_perplexity(corpus))
        except Exception as e:
            perplexity = np.nan
            logging.warning(f"主题数 {num_topics} 困惑度计算失败: {str(e)}")
        # 计算一致性
        try:
            coherence_model = CoherenceModel(
                model=lda_model,
                texts=texts,
                dictionary=dictionary,
                coherence='c_v'
            )
            coherence = coherence_model.get_coherence()
        except Exception as e:
            coherence = np.nan
            logging.warning(f"主题数 {num_topics} 一致性计算失败: {str(e)}")

        # 记录结果
        results.append({
            'num_topics': num_topics,
            'perplexity': perplexity,
            'coherence': coherence
        })
        logging.info(f"主题数: {num_topics:2d} | 困惑度: {perplexity:.2f} | 一致性: {coherence:.4f}")

    # 可视化结果
    df_eval = pd.DataFrame(results)
    plt.figure(figsize=(12, 5))

    # 困惑度图
    plt.subplot(1, 2, 1)
    plt.plot(df_eval['num_topics'], df_eval['perplexity'], 'bo-')
    plt.xlabel('主题数')
    plt.ylabel('困惑度')
    plt.title('主题数 vs 困惑度')
    plt.grid(True)

    # 一致性图
    plt.subplot(1, 2, 2)
    plt.plot(df_eval['num_topics'], df_eval['coherence'], 'go-')
    plt.xlabel('主题数')
    plt.ylabel('一致性得分')
    plt.title('主题数 vs 一致性')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("主题数优化分析.png")
    plt.close()

    # 自动选择最佳主题数（优先考虑一致性）
    best_num = df_eval.loc[df_eval['coherence'].idxmax(), 'num_topics']
    logging.info(f"\n推荐主题数: {best_num} (最高一致性得分)")
    return best_num

VIS_TOP_N = 30

"""LDA模型训练与结果保存"""
def LDA_train(data, corpus, dictionary, num_topics, green_keywords=None, output_dir="LDA_results"):

    logging.info(f"\n开始LDA模型训练（主题数={num_topics}）...")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 训练最终模型
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=15,
        random_state=42,
        alpha='auto',
        eta='auto'
    )
    # === 关键改进：绿色主题判定依据 ===
    # 动态扩展绿色关键词
    base_green_words = ['环保', '可降解', '绿色', '可持续', '低碳' '无污染', '可回收', '生态','卫生','能耗','省电','品质','重金属']
    blacklist = {'一次性', '方便', '便宜','餐具','饭盒','盘子'}
    blacklist.update({
        '快递', '包装', '物流',  # 与服务属性相关
        '便宜', '价格', '优惠',  # 与价格属性相关
        '套装', '组合装'  # 与产品规格相关
    })
    green_keywords = set(base_green_words) - blacklist
    try:
        w2v_model = Word2Vec(sentences=data['tokens'], vector_size=100, window=5, min_count=3, seed=42)  # 固定随机种子
        for word in base_green_words:
            try:
                similar = w2v_model.wv.most_similar(word, topn=5)
                # 关键修改：扩展时过滤黑名单
                filtered_similar = [
                    w for w, _ in similar
                    if w not in blacklist and len(w) > 1  # 同时过滤单字词
                ]
                green_keywords.update(filtered_similar)
                logging.debug(f"从 '{word}' 扩展得到有效相似词：{filtered_similar}")  # 调试日志
            except KeyError:
                continue
        logging.info(f"最终绿色关键词集（含扩展）：{green_keywords}")  # 确认关键词
    except Exception as e:
        logging.warning(f"Word2Vec训练失败: {str(e)}，使用基础关键词")
    green_analysis = []
    for topic_id in range(num_topics):
        topic_words = lda_model.get_topic_terms(topic_id, topn=VIS_TOP_N)
        matched = []
        score = 0
        for word_id, prob in topic_words:
            word = dictionary[word_id]
            if word in green_keywords:
                matched.append((word, prob))
                score += prob
        green_analysis.append({...})

    # 添加验证日志
    logging.info("\n=== 主题关键词验证 ===")
    for topic_id in range(num_topics):
        words = [dictionary[id] for id, _ in lda_model.get_topic_terms(topic_id, VIS_TOP_N)]
        logging.info(f"主题 {topic_id + 1} 前10词: {', '.join(words[:10])}")

    # 修正可视化显示词数
    vis = pyLDAvis.gensim_models.prepare(
        lda_model, corpus, dictionary,
        R=VIS_TOP_N,  # 控制显示词数
        sort_topics=False  # 保持主题顺序
    )
    # 计算每个主题的绿色得分明细
    green_analysis = []
    for topic_id in range(num_topics):
        topic_words = lda_model.get_topic_terms(topic_id, topn=20)
        matched = []
        score = 0
        for word_id, prob in topic_words:
            word = dictionary[word_id]
            if word in green_keywords:
                matched.append((word, prob))
                score += prob
        green_analysis.append({
            'topic_id': topic_id,
            'score': score,
            'matched_keywords': matched
        })
        logging.info(f"主题 {topic_id+1} 绿色得分: {score:.4f} | 关联词: {', '.join([f'{w}({p:.2f})' for w,p in matched])}")

    # 选择绿色主题
    green_topic = max(green_analysis, key=lambda x: x['score'])
    logging.info(f"\n=== 绿色主题判定依据 ===")
    logging.info(f"选定主题: {green_topic['topic_id']+1}")
    logging.info(f"总得分: {green_topic['score']:.4f}")
    logging.info("关联词明细:")
    for word, prob in green_topic['matched_keywords']:
        logging.info(f"- {word}: {prob:.4f}")

    # 保存绿色主题分析报告
    pd.DataFrame(green_analysis).to_csv(os.path.join(output_dir, "绿色主题分析明细.csv"), index=False)
    # 保存模型
    model_file = os.path.join(output_dir, "lda_model")
    lda_model.save(model_file)
    logging.info(f"模型已保存至: {model_file}")

    # === 可视化分析 ===
    try:
        # 词云生成
        plt.figure(figsize=(15, num_topics * 3))
        for i in range(num_topics):
            plt.subplot(num_topics, 1, i + 1)
            wordcloud = WordCloud(
                font_path='simhei.ttf',
                background_color='white',
                width=800,
                height=400
            ).fit_words(dict(lda_model.show_topic(i, 50)))
            plt.imshow(wordcloud)
            plt.title(f"主题 {i + 1}")
            plt.axis("off")
        plt.savefig(os.path.join(output_dir, "主题词云.png"), bbox_inches='tight')
        plt.close()
    except Exception as e:
        logging.error(f"词云生成失败: {str(e)}")

    # 交互式可视化
    try:
        vis = pyLDAvis.gensim_models.prepare(lda_model, corpus, dictionary)
        pyLDAvis.save_html(vis, os.path.join(output_dir, "LDA_可视化.html"))
    except Exception as e:
        logging.error(f"交互可视化失败: {str(e)}")

    # === 主题分析 ===
    # 保存主题关键词
    topics = []
    for topic_id in range(num_topics):
        topic_words = [f"{word}({prob:.2f})" for word, prob in lda_model.show_topic(topic_id, topn=15)]
        topics.append({
            "主题ID": topic_id + 1,
            "关键词": " | ".join(topic_words)
        })
    pd.DataFrame(topics).to_csv(os.path.join(output_dir, "主题关键词.csv"), index=False)

    # === 绿色主题识别 ===
    if green_keywords is None:
        green_keywords = {
            '环保',  '有机','可降解', '绿色', '可持续', '低碳', '无污染', '可回收', '生态',
            '再生', '天然', '节能', '环保材料', '无添加', '零污染','能耗','省电'
        }

    green_scores = []
    for topic_id in range(num_topics):
        topic_words = lda_model.get_topic_terms(topic_id, topn=20)
        MIN_PROB = 0.01  # 可配置参数

        score = sum(
            prob for word_id, prob in topic_words
            if (dictionary[word_id] in green_keywords) and (prob >= MIN_PROB)
        )
        green_scores.append((topic_id, score))

    green_topic_id = max(green_scores, key=lambda x: x[1])[0]
    logging.info(f"\n识别到绿色主题: 主题 {green_topic_id + 1}")

    # === 保存主题分布 ===
    topic_probs = []
    for doc in corpus:
        probs = lda_model.get_document_topics(doc, minimum_probability=0.01)
        topic_probs.append([prob for _, prob in probs])

    df_dist = pd.DataFrame(topic_probs, columns=[f"主题_{i + 1}" for i in range(num_topics)])
    df_dist = pd.concat([data.reset_index(drop=True), df_dist], axis=1)
    df_dist.to_csv(os.path.join(output_dir, "主题分布详情.csv"), index=False)

    return lda_model, green_topic['topic_id']


"""时间切片分析主题占比趋势变化-----------------------------------------------------------------------------------------------------------"""

def analyze_temporal_evolution(lda_model, data, dictionary, green_topic_id, start_year=2019, end_year=2024):
    """分析绿色主题随时间变化趋势"""
    logging.info("\n=== 开始时间演化分析 ===")

    # 1. 数据时间范围筛选（2023-07-01 到 2024-12-31）
    start_date = pd.to_datetime("2023-07-01")
    end_date = pd.to_datetime("2024-12-31")
    data = data[(data['时间'] >= start_date) & (data['时间'] <= end_date)].copy()

    # 2. 生成季度标签（如 '2023Q3', '2024Q4'）
    data['季度'] = data['时间'].dt.to_period('Q')  # 自动识别季度（Q3=7-9月，Q4=10-12月）


    # 3. 定义目标季度范围（共6个季度：2023Q3, 2023Q4, 2024Q1, 2024Q2, 2024Q3, 2024Q4）
    target_quarters = pd.period_range(start='2023Q3', end='2024Q4', freq='Q')
    data = data[data['季度'].isin(target_quarters)]

    # 4. 按季度分组分析
    quarterly_strength = []
    for quarter in target_quarters:
        quarter_data = data[data['季度'] == quarter]
        if len(quarter_data) == 0:
            logging.warning(f"跳过 {quarter}: 无数据")
            continue

        # 构建季度语料
        corpus = [dictionary.doc2bow(text) for text in quarter_data['tokens']]
        green_count = 0

        for doc in corpus:
            topics = lda_model.get_document_topics(doc, minimum_probability=0.01)
            if not topics:
                continue
            main_topic = max(topics, key=lambda x: x[1])[0]
            if main_topic == green_topic_id:
                green_count += 1

        # 计算占比（保留两位小数）
        strength = round((green_count / len(corpus) * 100), 2) if len(corpus) > 0 else 0
        quarterly_strength.append({
            '季度': str(quarter),
            'strength': strength,
            'doc_count': len(corpus)
        })

    # 5. 数据整理（按季度顺序排序）
    df_trend = pd.DataFrame(quarterly_strength)
    df_trend['季度'] = pd.Categorical(df_trend['季度'], categories=target_quarters, ordered=True)
    df_trend = df_trend.sort_values('季度')

    # 6. 趋势可视化
    plt.figure(figsize=(14, 6))
    plt.plot(df_trend['季度'].astype(str), df_trend['strength'], 'g-o', markersize=10, linewidth=2)  # 将季度转换为字符串类型

    # 美化图表
    plt.title("绿色主题季度占比趋势 (2023Q3 - 2024Q4)", fontsize=14)
    plt.xlabel("季度", fontsize=12)
    plt.ylabel("主题占比 (%)", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.2, linestyle='--')

    # 7. Mann-Kendall趋势检验
    # 7. Mann-Kendall趋势检验
    mk_result = original_test(df_trend['strength'])

    # 8. 保存趋势分析的结果为表格
    trend_results = pd.DataFrame({
        '季度': df_trend['季度'],
        '主题占比': df_trend['strength'],
        'Mann-Kendall 趋势': [mk_result.trend[3:]] * len(df_trend),
        'P值': [mk_result.p] * len(df_trend)
    })

    # 保存Mann-Kendall检验结果到CSV
    output_dir = os.path.join("LDA_分析结果_产品13", "季度演化分析")
    os.makedirs(output_dir, exist_ok=True)
    trend_results.to_csv(os.path.join(output_dir, "趋势分析结果.csv"), index=False)

    logging.info(f"季度分析结果已保存至：{output_dir}")

    # 保存图表
    plt.savefig(os.path.join(output_dir, "绿色主题季度趋势图.png"), bbox_inches='tight')
    plt.close()


"""主函数"""
if __name__ == '__main__':
    # === 数据加载 ===
    try:
        data_path = r"D:\桌面文件\绿色产品3\combined_comments_3.xlsx"
        data = pd.read_excel(
            data_path,
            parse_dates=['时间'],
            engine='openpyxl',
            dtype={'内容': str}
        )
        logging.info(f"成功加载数据，共 {len(data)} 条记录")
    except Exception as e:
        logging.error(f"数据加载失败: {str(e)}")
        raise

    # === 数据清洗 ===
    # 处理日期
    data['时间'] = pd.to_datetime(data['时间'], errors='coerce')
    invalid_dates = data['时间'].isna().sum()
    if invalid_dates > 0:
        logging.warning(f"发现 {invalid_dates} 条无效日期记录，已删除")
        data = data.dropna(subset=['时间'])

    # 创建时间段
    data['时间段'] = data['时间'].dt.to_period('M')

    # === 文本预处理 ===
    if '内容' not in data.columns:
        raise ValueError("数据中缺少'内容'字段")

    logging.info("开始文本预处理...")
    tqdm.pandas()  # 启用进度条
    data['tokens'] = data['内容'].progress_apply(preprocess_text)

    # 过滤空文本
    empty_count = data['tokens'].apply(len).eq(0).sum()
    if empty_count > 0:
        logging.warning(f"发现 {empty_count} 条空文本记录，已删除")
        data = data[data['tokens'].apply(len) > 0]

    # === 构建语料 ===
    try:
        dictionary = corpora.Dictionary(data['tokens'])
        dictionary.filter_extremes(no_below=5, no_above=0.5)
        corpus = [dictionary.doc2bow(text) for text in data['tokens']]
        logging.info(f"语料构建完成，词典大小: {len(dictionary)}")
    except Exception as e:
        logging.error(f"语料构建失败: {str(e)}")
        raise

    # === 主题数优化 ===
    best_num = best_theme(data, corpus, dictionary)

    model, green_topic_id = LDA_train(  # 修改函数返回值为 (model, green_topic_id)
        data=data,
        corpus=corpus,
        dictionary=dictionary,
        num_topics=best_num,
        output_dir="LDA_分析结果_产品9.4"
    )
    analyze_temporal_evolution(
        lda_model=model,
        data=data,
        dictionary=dictionary,
        green_topic_id=green_topic_id  # 动态传递当前模型的绿色主题ID
    )
    logging.info("分析流程已完成！结果保存在 LDA_分析结果目录")


