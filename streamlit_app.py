from __future__ import annotations

import base64
import random
from pathlib import Path

import fitz
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
REPORT_PDF = BASE_DIR / "Kaggle_50_Startups_report.pdf"
PTT_PDF = BASE_DIR / "Kaggle_50_Startups_ptt.pdf"
PERFORMANCE_IMAGE = BASE_DIR / "similar_50_Startups.png"
HERO_IMAGE = BASE_DIR / "Kaggle_50_Startups_img.png"

FEATURE_RESULTS = pd.DataFrame(
    {
        "特徵數": [1, 2, 3, 4, 5],
        "選取特徵": [
            "R&D Spend",
            "R&D Spend, Marketing Spend",
            "R&D Spend, Marketing Spend, State_New York",
            "R&D Spend, Marketing Spend, State_New York, State_Florida",
            "R&D Spend, Marketing Spend, State_New York, State_Florida, State_California",
        ],
        "RMSE": [8274.868018, 8198.797191, 8309.059683, 8409.916714, 9137.990153],
        "R-squared": [0.946459, 0.947439, 0.946015, 0.944697, 0.934707],
    }
)

TEXT = {
    "zh": {
        "site_title": "WH6 教學網站",
        "page_label": "選擇頁面",
        "pages": ["首頁", "互動模型實驗", "特徵選擇結果", "課後小測驗", "PDF 研讀報告"],
        "hero_title": "50 Startups 多元線性迴歸",
        "hero_text": "用 Kaggle 50_Startups 主題學會資料欄位、特徵選擇、模型訓練、RMSE 與 R-squared 解讀，並透過互動控制理解每個決策如何影響預測表現。",
        "startup_data": "筆 startup 資料概念",
        "best_rmse": "最佳 RMSE",
        "best_r2": "最佳 R-squared",
        "feature_count": "建議特徵數",
        "learn_title": "這份作業在學什麼",
        "learn_text": "多元線性迴歸用多個特徵一起預測連續數值。本案例以 Profit 為目標，觀察 R&D Spend、Administration、Marketing Spend 與 State 對獲利預測的影響。",
        "learn_note": "重點不是把所有欄位都丟進模型，而是比較不同特徵組合的誤差與解釋力。這也是特徵選擇在機器學習流程中的核心價值。",
        "flow_title": "學習流程",
        "steps": [("認識欄位", "分辨數值特徵、類別特徵與預測目標。"), ("建立模型", "用線性方程式估計 Profit。"), ("比較指標", "用 RMSE 看誤差大小，用 R-squared 看解釋比例。"), ("回到特徵", "檢查加入特徵後是否真的改善泛化表現。")],
        "experiment_title": "互動模型實驗",
        "experiment_text": "調整資料雜訊與特徵組合，觀察簡化版線性模型的預測圖與指標變化。",
        "controls": "實驗控制", "seed": "隨機種子", "noise": "資料雜訊", "model_features": "模型特徵",
        "feature_warning": "請至少選擇一個特徵，模型才有足夠資訊可以訓練。",
        "features_used": "使用特徵", "unit": "個", "coefficient": "模型係數", "item": "項目", "value": "係數",
        "data_preview": "查看模擬資料前 10 筆",
        "result_title": "特徵選擇結果",
        "result_text": "下表整理 WH6 現有圖表中的模型比較結果。RMSE 越低越好，R-squared 越接近 1 通常代表解釋力越高。",
        "result_caption": "WH6 既有特徵選擇效能圖",
        "result_note": "從這組結果看，加入 R&D Spend 與 Marketing Spend 的二特徵模型取得最低 RMSE。加入更多 State dummy variables 後，R-squared 沒有同步改善，代表更複雜不一定更好。",
        "quiz_title": "課後小測驗", "check": "檢查答案", "refresh_questions": "更換題目", "correct": "答對", "questions_unit": "題", "wrong_review": "答錯題目說明",
        "report_title": "PDF 研讀報告", "report_missing": "找不到 PDF 報告檔案。", "download": "下載完整研讀報告", "preview": "在頁面中預覽 PDF", "pdf_page": "預覽頁碼", "select_page": "選取頁碼", "previous_page": "上一頁", "next_page": "下一頁", "report_tab": "50 Startups 研讀報告", "ptt_tab": "50 Startups PTT 報告",
        "columns": {"特徵數": "特徵數", "選取特徵": "選取特徵"},
    },
    "en": {
        "site_title": "WH6 Learning Site",
        "page_label": "Choose a page",
        "pages": ["Home", "Interactive Experiment", "Feature Selection Results", "Quiz", "PDF Report"],
        "hero_title": "50 Startups Multiple Linear Regression",
        "hero_text": "Use the Kaggle 50_Startups topic to learn about data fields, feature selection, model training, RMSE, and R-squared, then explore how each decision affects prediction performance.",
        "startup_data": "startup records", "best_rmse": "Best RMSE", "best_r2": "Best R-squared", "feature_count": "Recommended features",
        "learn_title": "What this project teaches",
        "learn_text": "Multiple linear regression uses several features to predict a continuous value. Here, Profit is the target, while R&D Spend, Administration, Marketing Spend, and State are examined as predictors.",
        "learn_note": "The goal is not to put every field into the model, but to compare the error and explanatory power of different feature sets. This is the core value of feature selection in a machine-learning workflow.",
        "flow_title": "Learning workflow",
        "steps": [("Understand the fields", "Distinguish numeric features, categorical features, and the prediction target."), ("Build the model", "Estimate Profit with a linear equation."), ("Compare metrics", "Use RMSE for error size and R-squared for explained variation."), ("Review the features", "Check whether added features actually improve generalization.")],
        "experiment_title": "Interactive Model Experiment",
        "experiment_text": "Adjust the data noise and feature set to observe changes in the prediction chart and metrics of a simplified linear model.",
        "controls": "Experiment controls", "seed": "Random seed", "noise": "Data noise", "model_features": "Model features",
        "feature_warning": "Select at least one feature so the model has enough information to train.",
        "features_used": "Features used", "unit": "", "coefficient": "Model coefficients", "item": "Item", "value": "Coefficient",
        "data_preview": "View the first 10 simulated records",
        "result_title": "Feature Selection Results",
        "result_text": "The table summarizes the model comparisons in the existing WH6 chart. Lower RMSE is better, while R-squared closer to 1 usually indicates greater explanatory power.",
        "result_caption": "Existing WH6 feature-selection performance chart",
        "result_note": "In these results, the two-feature model using R&D Spend and Marketing Spend has the lowest RMSE. Adding more State dummy variables does not improve R-squared, showing that a more complex model is not always better.",
        "quiz_title": "Quick Quiz", "check": "Check answers", "refresh_questions": "New questions", "correct": "Correct", "questions_unit": "questions", "wrong_review": "Review incorrect answers",
        "report_title": "PDF Study Report", "report_missing": "The PDF report file could not be found.", "download": "Download the full study report", "preview": "Preview PDF on this page", "pdf_page": "Preview page", "select_page": "Select page", "previous_page": "Previous", "next_page": "Next", "report_tab": "50 Startups Study Report", "ptt_tab": "50 Startups PTT Report",
        "columns": {"特徵數": "Feature Count", "選取特徵": "Selected Features"},
    },
}


def set_page_style() -> None:
    st.markdown(
        """
<style>
  .stAppToolbar,
  [data-testid="stToolbar"] {
    display: none;
  }
  .stAppHeader,
  header[data-testid="stHeader"] {
    display: none;
  }
  .stTabs [data-baseweb="tab"],
  .stTabs [data-baseweb="tab"] p {
    font-size: 20px;
  }
  .stApp {
    background: #f5f7f8;
    color: #17202a;
  }
  .main .block-container {
    max-width: 1180px;
    padding-top: 1.3rem;
    padding-bottom: 3rem;
  }
  h1, h2, h3 {
    letter-spacing: 0;
  }
  .hero {
    position: relative;
    min-height: 360px;
    overflow: hidden;
    border-radius: 8px;
    background: #16212c;
    margin-bottom: 1.1rem;
  }
  .hero img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .hero:after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, rgba(8, 15, 22, .9), rgba(8, 15, 22, .62) 58%, rgba(8, 15, 22, .22));
  }
  .hero-content {
    position: relative;
    z-index: 1;
    width: min(720px, 100%);
    padding: 58px 46px 72px;
    color: white;
  }
  .hero-content h1 {
    margin: 0 0 .8rem;
    font-size: clamp(2.1rem, 5.4vw, 4.2rem);
    line-height: 1.05;
  }
  .hero-content p {
    margin: 0;
    color: rgba(255, 255, 255, .86);
    font-size: 1.05rem;
    line-height: 1.75;
  }
  .eyebrow {
    margin-bottom: .7rem;
    color: #f0b35b;
    font-size: .82rem;
    font-weight: 800;
    text-transform: uppercase;
  }
  .metric-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .8rem;
    margin: .4rem 0 1.4rem;
  }
  .metric-card {
    border: 1px solid #dbe3ea;
    border-radius: 8px;
    background: white;
    padding: .95rem 1rem;
  }
  .metric-card strong {
    display: block;
    color: #087f8c;
    font-size: 1.45rem;
    line-height: 1.25;
  }
  .metric-card span {
    color: #657384;
    font-size: .88rem;
  }
  .note {
    border-left: 4px solid #087f8c;
    background: #edf8f6;
    padding: .85rem 1rem;
    border-radius: 8px;
    line-height: 1.7;
  }
  .step {
    display: grid;
    grid-template-columns: 34px 1fr;
    gap: .7rem;
    align-items: start;
    padding: .72rem 0;
    border-bottom: 1px solid #dbe3ea;
  }
  .step:last-child {
    border-bottom: 0;
  }
  .step-no {
    width: 34px;
    height: 34px;
    display: grid;
    place-items: center;
    border-radius: 50%;
    background: #087f8c;
    color: white;
    font-weight: 800;
  }
  @media (max-width: 760px) {
    .hero-content {
      padding: 46px 24px 64px;
    }
    .metric-row {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  @media (max-width: 520px) {
    .metric-row {
      grid-template-columns: 1fr;
    }
  }
</style>
        """,
        unsafe_allow_html=True,
    )


def file_data_uri(path: Path, mime: str) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def configure_chinese_chart_font() -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    candidates = [
        "Microsoft JhengHei",
        "Microsoft YaHei",
        "PingFang TC",
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "Arial Unicode MS",
    ]
    chinese_font = next((font for font in candidates if font in available_fonts), None)
    if chinese_font:
        plt.rcParams["font.family"] = chinese_font
        plt.rcParams["axes.unicode_minus"] = False


def make_startup_data(seed: int, noise: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states = rng.choice(["New York", "Florida", "California"], size=50, p=[0.34, 0.33, 0.33])
    rd_spend = rng.uniform(0, 165000, size=50)
    administration = rng.uniform(51000, 183000, size=50)
    marketing = rng.uniform(0, 472000, size=50)
    state_effect = {"New York": 2200, "Florida": 900, "California": -700}
    profit = (
        48200
        + rd_spend * 0.78
        + administration * 0.025
        + marketing * 0.031
        + np.array([state_effect[state] for state in states])
        + rng.normal(0, noise, size=50)
    )
    return pd.DataFrame(
        {
            "R&D Spend": rd_spend,
            "Administration": administration,
            "Marketing Spend": marketing,
            "State": states,
            "Profit": profit,
        }
    )


def prepare_features(data: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    encoded = pd.get_dummies(data, columns=["State"], drop_first=False, dtype=float)
    feature_pool = {
        "R&D Spend": encoded["R&D Spend"],
        "Administration": encoded["Administration"],
        "Marketing Spend": encoded["Marketing Spend"],
        "State_New York": encoded["State_New York"],
        "State_Florida": encoded["State_Florida"],
        "State_California": encoded["State_California"],
    }
    return pd.DataFrame({name: feature_pool[name] for name in feature_names})


def fit_linear_model(x: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
    coefficients = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)[0]
    predictions = design @ coefficients
    return coefficients, predictions


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float]:
    residual = y_true.to_numpy(dtype=float) - y_pred
    rmse = float(np.sqrt(np.mean(residual**2)))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    return rmse, r2


def hero(lang: str) -> None:
    text = TEXT[lang]
    image_html = ""
    if HERO_IMAGE.exists():
        image_html = f'<img src="{file_data_uri(HERO_IMAGE, "image/png")}" alt="50 Startups learning visual">'
    st.markdown(
        f"""
<section class="hero">
  {image_html}
  <div class="hero-content">
    <div class="eyebrow">WH6 Streamlit Teaching Site</div>
    <h1>{text["hero_title"]}</h1>
    <p>{text["hero_text"]}</p>
  </div>
</section>
        """,
        unsafe_allow_html=True,
    )


def overview_page(lang: str) -> None:
    text = TEXT[lang]
    hero(lang)
    best = FEATURE_RESULTS.loc[FEATURE_RESULTS["RMSE"].idxmin()]
    st.markdown(
        f"""
<div class="metric-row">
  <div class="metric-card"><strong>50</strong><span>{text["startup_data"]}</span></div>
  <div class="metric-card"><strong>{best["RMSE"]:,.0f}</strong><span>{text["best_rmse"]}</span></div>
  <div class="metric-card"><strong>{best["R-squared"]:.4f}</strong><span>{text["best_r2"]}</span></div>
  <div class="metric-card"><strong>{int(best["特徵數"])}</strong><span>{text["feature_count"]}</span></div>
</div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, 1])
    with left:
        st.subheader(text["learn_title"])
        st.write(text["learn_text"])
        st.markdown(
            f"""
<div class="note">
{text["learn_note"]}
</div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.subheader(text["flow_title"])
        for index, (title, description) in enumerate(text["steps"], start=1):
            st.markdown(
                f"""
<div class="step">
  <div class="step-no">{index}</div>
  <div><strong>{title}</strong><br>{description}</div>
</div>
                """,
                unsafe_allow_html=True,
            )


def experiment_page(lang: str) -> None:
    text = TEXT[lang]
    if lang == "zh":
        configure_chinese_chart_font()
    st.title(text["experiment_title"])
    st.write(text["experiment_text"])

    feature_options = [
        "R&D Spend",
        "Administration",
        "Marketing Spend",
        "State_New York",
        "State_Florida",
        "State_California",
    ]
    with st.sidebar:
        st.header(text["controls"])
        seed = st.slider(text["seed"], 1, 100, 42, 1)
        noise = st.slider(text["noise"], 1000, 18000, 8500, 500)
        selected_features = st.multiselect(
            text["model_features"],
            feature_options,
            default=["R&D Spend", "Marketing Spend", "State_New York"],
        )

    data = make_startup_data(seed, noise)
    if not selected_features:
        st.warning(text["feature_warning"])
        return

    x = prepare_features(data, selected_features)
    coefficients, predictions = fit_linear_model(x, data["Profit"])
    rmse, r2 = regression_metrics(data["Profit"], predictions)

    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{rmse:,.0f}")
    c2.metric("R-squared", f"{r2:.4f}")
    c3.metric(text["features_used"], f"{len(selected_features)} {text['unit']}".strip())

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(data["Profit"], predictions, color="#087f8c", alpha=0.78, edgecolor="white")
    low = min(data["Profit"].min(), predictions.min())
    high = max(data["Profit"].max(), predictions.max())
    chart_text = ("實際獲利", "預測獲利", "實際與預測獲利", "完美預測") if lang == "zh" else ("Actual Profit", "Predicted Profit", "Actual vs. Predicted Profit", "Perfect prediction")
    ax.plot([low, high], [low, high], color="#c45f2d", linewidth=2, label=chart_text[3])
    ax.set_xlabel(chart_text[0])
    ax.set_ylabel(chart_text[1])
    ax.set_title(chart_text[2])
    ax.grid(True, alpha=0.25)
    ax.legend()
    st.pyplot(fig)

    coef_rows = [{text["item"]: "Intercept", text["value"]: coefficients[0]}]
    coef_rows.extend({text["item"]: name, text["value"]: value} for name, value in zip(selected_features, coefficients[1:]))
    st.subheader(text["coefficient"])
    st.dataframe(pd.DataFrame(coef_rows), use_container_width=True, hide_index=True)

    with st.expander(text["data_preview"]):
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)


def result_page(lang: str) -> None:
    text = TEXT[lang]
    st.title(text["result_title"])
    st.write(text["result_text"])
    st.dataframe(FEATURE_RESULTS.rename(columns=text["columns"]), use_container_width=True, hide_index=True)

    if PERFORMANCE_IMAGE.exists():
        st.image(str(PERFORMANCE_IMAGE), caption=text["result_caption"], use_container_width=True)

    st.markdown(
        f"""
<div class="note">
{text["result_note"]}
</div>
        """,
        unsafe_allow_html=True,
    )


def refresh_quiz_questions(question_count: int, sample_key: str) -> None:
    previous_questions = set(st.session_state.get(sample_key, []))
    new_questions = random.sample(range(question_count), k=5)
    while set(new_questions) == previous_questions:
        new_questions = random.sample(range(question_count), k=5)
    st.session_state[sample_key] = new_questions

    for key in list(st.session_state):
        if key.startswith(("quiz-zh-", "quiz-en-")):
            del st.session_state[key]


def quiz_page(lang: str) -> None:
    text = TEXT[lang]
    st.title(text["quiz_title"])
    questions_zh = [
        {
            "q": "RMSE 主要衡量什麼？",
            "options": ["預測誤差大小", "模型使用的欄位數", "資料筆數"],
            "answer": "預測誤差大小",
            "explanation": "RMSE 是預測值與實際值之間誤差的整體衡量，數值越低通常越好。",
        },
        {
            "q": "R-squared 越接近 1 通常代表什麼？",
            "options": ["模型解釋變異的比例越高", "模型一定不會過擬合", "資料沒有雜訊"],
            "answer": "模型解釋變異的比例越高",
            "explanation": "R-squared 越接近 1，表示模型能解釋的目標變異比例通常越高。",
        },
        {
            "q": "為什麼 State 需要轉成 dummy variables？",
            "options": ["因為它是類別資料", "因為它是目標欄位", "因為它不能被視覺化"],
            "answer": "因為它是類別資料",
            "explanation": "State 是文字類別，需轉成數值形式的 dummy variables 才能供線性模型使用。",
        },
        {
            "q": "50 Startups 模型要預測的目標欄位是什麼？",
            "options": ["State", "Profit", "Administration"],
            "answer": "Profit",
            "explanation": "本案例使用其他欄位作為特徵，預測連續數值 Profit。",
        },
        {
            "q": "比較兩個模型時，哪一個 RMSE 表現通常較好？",
            "options": ["RMSE 較高的模型", "RMSE 較低的模型", "兩者一定相同"],
            "answer": "RMSE 較低的模型",
            "explanation": "RMSE 越低，代表模型的預測結果整體上越接近實際值。",
        },
        {
            "q": "加入更多特徵是否一定會讓模型表現更好？",
            "options": ["不一定，需要用指標驗證", "一定會", "只要是類別特徵就會"],
            "answer": "不一定，需要用指標驗證",
            "explanation": "更多特徵可能加入雜訊或造成過擬合，應使用驗證指標確認效果。",
        },
        {
            "q": "固定隨機種子的主要用途是什麼？",
            "options": ["增加資料筆數", "讓實驗結果可以重現", "自動提高 R-squared"],
            "answer": "讓實驗結果可以重現",
            "explanation": "固定隨機種子會產生相同的隨機資料，方便重現與比較實驗。",
        },
        {
            "q": "資料雜訊增加時，預測通常會發生什麼變化？",
            "options": ["誤差通常增加", "誤差一定歸零", "資料類別會消失"],
            "answer": "誤差通常增加",
            "explanation": "雜訊會降低資料規律的清晰度，因此模型的預測誤差通常會增加。",
        },
        {
            "q": "線性模型中的 Intercept 代表什麼？",
            "options": ["所有係數的總和", "特徵皆為零時的預測基準值", "資料的最大值"],
            "answer": "特徵皆為零時的預測基準值",
            "explanation": "Intercept 是所有輸入特徵為零時，模型給出的基準預測值。",
        },
        {
            "q": "實際值與預測值散佈圖中的完美預測線代表什麼？",
            "options": ["預測值等於實際值", "所有 Profit 都相同", "RMSE 等於 1"],
            "answer": "預測值等於實際值",
            "explanation": "落在線上的點，其預測值與實際值相同；偏離越遠代表誤差越大。",
        },
    ]
    questions_en = [
        {
            "q": "What does RMSE mainly measure?",
            "options": ["Prediction error size", "Number of fields used by the model", "Number of records"],
            "answer": "Prediction error size",
            "explanation": "RMSE summarizes the differences between predicted and actual values; lower is usually better.",
        },
        {
            "q": "What does an R-squared value closer to 1 usually indicate?",
            "options": ["The model explains more of the variation", "The model can never overfit", "The data has no noise"],
            "answer": "The model explains more of the variation",
            "explanation": "R-squared closer to 1 usually means the model explains a larger share of the target's variation.",
        },
        {
            "q": "Why must State be converted into dummy variables?",
            "options": ["Because it is categorical data", "Because it is the target field", "Because it cannot be visualized"],
            "answer": "Because it is categorical data",
            "explanation": "State contains text categories, so it must be encoded as numeric dummy variables for a linear model.",
        },
        {
            "q": "Which field is the prediction target in the 50 Startups model?",
            "options": ["State", "Profit", "Administration"],
            "answer": "Profit",
            "explanation": "This example uses the other fields as features to predict the continuous value Profit.",
        },
        {
            "q": "When comparing two models, which RMSE usually indicates better performance?",
            "options": ["The higher RMSE", "The lower RMSE", "They must be identical"],
            "answer": "The lower RMSE",
            "explanation": "Lower RMSE means the model's predictions are closer to the actual values overall.",
        },
        {
            "q": "Does adding more features always improve model performance?",
            "options": ["Not necessarily; metrics must confirm it", "Yes, always", "Only when they are categorical"],
            "answer": "Not necessarily; metrics must confirm it",
            "explanation": "Extra features can add noise or overfitting, so validation metrics must confirm an improvement.",
        },
        {
            "q": "What is the main purpose of fixing the random seed?",
            "options": ["To add more records", "To make results reproducible", "To increase R-squared automatically"],
            "answer": "To make results reproducible",
            "explanation": "A fixed random seed produces the same random data, making experiments reproducible and comparable.",
        },
        {
            "q": "What usually happens when data noise increases?",
            "options": ["Prediction error usually increases", "Error always becomes zero", "Data categories disappear"],
            "answer": "Prediction error usually increases",
            "explanation": "Noise makes patterns less clear, so prediction error will usually increase.",
        },
        {
            "q": "What does the Intercept represent in a linear model?",
            "options": ["The sum of all coefficients", "The baseline prediction when all features are zero", "The maximum data value"],
            "answer": "The baseline prediction when all features are zero",
            "explanation": "The intercept is the model's baseline prediction when every input feature equals zero.",
        },
        {
            "q": "What does the perfect-prediction line represent in an actual-versus-predicted plot?",
            "options": ["Predicted values equal actual values", "All Profit values are identical", "RMSE equals 1"],
            "answer": "Predicted values equal actual values",
            "explanation": "Points on this line have equal predicted and actual values; greater distance means greater error.",
        },
    ]
    questions = questions_zh if lang == "zh" else questions_en
    sample_key = "quiz-question-indices"
    if sample_key not in st.session_state:
        st.session_state[sample_key] = random.sample(range(len(questions)), k=5)
    st.button(
        text["refresh_questions"],
        on_click=refresh_quiz_questions,
        args=(len(questions), sample_key),
    )

    score = 0
    wrong_questions = []
    selected_questions = [questions[index] for index in st.session_state[sample_key]]
    for question_index, item in zip(st.session_state[sample_key], selected_questions):
        choice = st.radio(item["q"], item["options"], key=f"quiz-{lang}-{question_index}")
        if choice == item["answer"]:
            score += 1
        else:
            wrong_questions.append(item)

    if st.button(text["check"], type="primary"):
        st.success(f"{text['correct']} {score} / {len(selected_questions)} {text['questions_unit']}")
        if wrong_questions:
            st.warning(text["wrong_review"])
            for item in wrong_questions:
                st.markdown(f"- **{item['q']}**  \n  {item['explanation']}")


def turn_pdf_page(page_key: str, select_key: str, step: int) -> None:
    page_number = st.session_state[page_key] + step
    st.session_state[page_key] = page_number
    st.session_state[select_key] = page_number


def select_pdf_page(page_key: str, select_key: str) -> None:
    st.session_state[page_key] = st.session_state[select_key]


def pdf_panel(path: Path, text: dict, key_prefix: str) -> None:
    if not path.exists():
        st.warning(f'{text["report_missing"]} ({path.name})')
        return

    st.download_button(
        text["download"],
        data=path.read_bytes(),
        file_name=path.name,
        mime="application/pdf",
        use_container_width=True,
        key=f"{key_prefix}-download",
    )
    if st.checkbox(text["preview"], value=True, key=f"{key_prefix}-preview"):
        with fitz.open(path) as document:
            page_key = f"{key_prefix}-page"
            select_key = f"{key_prefix}-page-select"
            if page_key not in st.session_state:
                st.session_state[page_key] = 1
            if select_key not in st.session_state:
                st.session_state[select_key] = st.session_state[page_key]

            page_number = st.session_state[page_key]
            st.markdown(f"**{text['pdf_page']}：{page_number} / {document.page_count}**")
            previous, page_select, next_page = st.columns([1, 0.8, 1])
            previous.button(
                text["previous_page"],
                disabled=page_number <= 1,
                use_container_width=True,
                key=f"{key_prefix}-previous",
                on_click=turn_pdf_page,
                args=(page_key, select_key, -1),
            )
            page_select.selectbox(
                text["select_page"],
                range(1, document.page_count + 1),
                key=select_key,
                label_visibility="collapsed",
                on_change=select_pdf_page,
                args=(page_key, select_key),
            )
            next_page.button(
                text["next_page"],
                disabled=page_number >= document.page_count,
                use_container_width=True,
                key=f"{key_prefix}-next",
                on_click=turn_pdf_page,
                args=(page_key, select_key, 1),
            )

            page = document.load_page(page_number - 1)
            preview = page.get_pixmap(dpi=130, alpha=False).tobytes("png")
        st.image(preview, use_container_width=True)


def report_page(lang: str) -> None:
    text = TEXT[lang]
    st.title(text["report_title"])
    report_tab, ptt_tab = st.tabs([text["report_tab"], text["ptt_tab"]])
    with report_tab:
        pdf_panel(REPORT_PDF, text, "report")
    with ptt_tab:
        pdf_panel(PTT_PDF, text, "ptt")


def main() -> None:
    st.set_page_config(
        page_title="WH6 50 Startups 多元線性迴歸教學",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    set_page_style()

    language = st.sidebar.selectbox("語言 / Language", ["中文", "English"])
    lang = "zh" if language == "中文" else "en"
    text = TEXT[lang]

    st.sidebar.title(text["site_title"])
    page_ids = ["home", "experiment", "results", "quiz", "report"]
    page = st.sidebar.radio(
        text["page_label"],
        page_ids,
        format_func=lambda page_id: text["pages"][page_ids.index(page_id)],
    )

    if page == "home":
        overview_page(lang)
    elif page == "experiment":
        experiment_page(lang)
    elif page == "results":
        result_page(lang)
    elif page == "quiz":
        quiz_page(lang)
    else:
        report_page(lang)


if __name__ == "__main__":
    main()
