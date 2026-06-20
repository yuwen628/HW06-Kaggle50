# 50 Startups 多元線性迴歸教學網站

這是一個以 Kaggle `50_Startups` 為主題的 Streamlit 互動式教學網站，用來介紹多元線性迴歸、特徵選擇，以及 RMSE 與 R-squared 等模型評估指標。

## 線上 Demo

[開啟 Streamlit Demo](https://hw06-kaggle50-2pytjberygqhnnrbzndrvk.streamlit.app/)

## 網站功能

- **首頁**：介紹資料欄位、學習目標與建模流程。
- **互動模型實驗**：調整隨機種子、資料雜訊與輸入特徵，即時觀察預測結果、評估指標及迴歸係數。
- **特徵選擇結果**：比較不同特徵數量對 RMSE 與 R-squared 的影響。
- **課後小測驗**：練習 RMSE、R-squared 與 dummy variables 的基本概念。
- **PDF 研讀報告**：在線預覽或下載完整分析報告。

互動實驗使用程式產生的 50 筆模擬資料，欄位結構參考 `50_Startups` 資料集。特徵選擇頁面則呈現既有分析結果。

## 安裝與執行

在 PowerShell 中進入專案目錄：

```powershell
cd D:\PythonWork\HW06-Kaggle50
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

啟動後，瀏覽器通常會自動開啟 `http://localhost:8501`。

## 專案結構

```text
HW06-Kaggle50/
├── streamlit_app.py                    # Streamlit 網站主程式
├── generate_performance_chart.py       # 產生特徵效能比較圖
├── requirements.txt                    # Python 套件需求
├── similar_50_Startups.png             # 特徵效能比較圖
├── Kaggle_50_Startups_img.png          # 首頁主視覺
├── Kaggle_50_Startups_report.pdf       # 網站內預覽與下載的分析報告
├── Kaggle_50_Startups_ptt.pdf          # 專題相關 PDF 資料
└── README.md
```

## 重新產生效能比較圖

若要更新 `similar_50_Startups.png`，請先在 `generate_performance_chart.py` 中調整特徵與評估數值，再於專案目錄執行：

```powershell
python generate_performance_chart.py
```

新圖片會覆寫專案目錄中的 `similar_50_Startups.png`。

## 主要套件

- Streamlit
- PyMuPDF
- NumPy
- pandas
- Matplotlib

完整套件清單請參考 `requirements.txt`。
