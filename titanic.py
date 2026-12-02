"""Titanic 生存預測 Streamlit 示範應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).with_name("titanic_clean.csv")
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data
def load_data() -> pd.DataFrame:
    """讀取第一階段產生的清理資料。"""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到 {DATA_PATH.name}。請先安裝套件並執行：python prepare_data.py"
        )
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(data_path: str, modified_time: float) -> Pipeline:
    """使用 CSV 訓練隨機森林；前處理也包在管線中，確保輸入轉換一致。"""
    data = pd.read_csv(data_path)
    numeric_processor = Pipeline(
        steps=[("補缺值", SimpleImputer(strategy="median"))]
    )
    categorical_processor = Pipeline(
        steps=[
            ("補缺值", SimpleImputer(strategy="most_frequent")),
            ("類別編碼", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("數值欄位", numeric_processor, NUMERIC_FEATURES),
            ("類別欄位", categorical_processor, CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("資料前處理", preprocessor),
            (
                "隨機森林",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(data[FEATURES], data["survived"].astype(int))
    return model


def main() -> None:
    st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
    st.title("🚢 Titanic 生存預測")
    st.write("輸入乘客資料，使用隨機森林模型預測生存結果。")

    try:
        data = load_data()
        model = train_model(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    except (FileNotFoundError, pd.errors.EmptyDataError) as error:
        st.error(str(error))
        st.stop()

    st.caption(f"模型訓練資料：{len(data):,} 位乘客（titanic_clean.csv）")

    # 表單可集中輸入資料，按下按鈕後才執行預測。
    with st.form("passenger_form"):
        st.subheader("乘客資料")
        column1, column2 = st.columns(2)
        with column1:
            pclass = st.selectbox("船艙等級", [1, 2, 3], index=2)
            sex = st.selectbox("性別", ["female", "male"], format_func=lambda x: "女性" if x == "female" else "男性")
            age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=29.0, step=1.0)
            fare = st.number_input("票價", min_value=0.0, value=14.45, step=1.0)
        with column2:
            sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
            embarked = st.selectbox(
                "登船港口",
                ["s", "c", "q"],
                format_func=lambda x: {"s": "Southampton", "c": "Cherbourg", "q": "Queenstown"}[x],
            )
        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        # 欄名及類別值與訓練 CSV 保持一致。
        passenger = pd.DataFrame(
            [
                {
                    "pclass": pclass,
                    "sex": sex,
                    "age": age,
                    "sibsp": sibsp,
                    "parch": parch,
                    "fare": fare,
                    "embarked": embarked,
                }
            ]
        )
        prediction = int(model.predict(passenger)[0])
        survival_probability = float(model.predict_proba(passenger)[0][1])
        if prediction == 1:
            st.success(f"預測結果：可能生還（機率 {survival_probability:.1%}）")
        else:
            st.error(f"預測結果：可能未生還（生還機率 {survival_probability:.1%}）")
        st.caption("此結果為教學示範模型的估計，不代表歷史個人結果的確定判斷。")


if __name__ == "__main__":
    main()
