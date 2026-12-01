import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import time, timedelta

st.set_page_config(page_title="نظام التنبؤ بالازدحام في جدة", page_icon="🚦", layout="wide", initial_sidebar_state="expanded")

NAVY = "#1C2F50"
YELLOW = "#E8D58B"
GRAY = "#465568"
PALE = "#F5F7FA"
DATA_URL = "https://raw.githubusercontent.com/taha-yasin-saad/jeddah-traffic-dataset/main/jeddah_traffic_dataset.csv"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"] {{ font-family: 'Cairo', sans-serif; direction: rtl; }}
.stApp {{ background: #FFFFFF; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1250px; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {{ padding: 7px 10px; border-radius: 9px; }}
h1,h2,h3 {{ color: {NAVY}; font-weight: 800; }}
.stButton > button, .stFormSubmitButton > button {{ background: {NAVY}; color: white; border: 0; border-radius: 11px; padding: .65rem 1rem; font-weight: 700; }}
.stButton > button:hover, .stFormSubmitButton > button:hover {{ background: {GRAY}; color: white; border: 0; }}
[data-testid="stMetric"] {{ background: {PALE}; border: 1px solid #E4E8EF; padding: 15px; border-radius: 14px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: #E5E9EF; border-radius: 15px; }}
.hero {{ background: linear-gradient(110deg, {NAVY}, {GRAY}); color: white; padding: 28px 30px; border-radius: 18px; margin-bottom: 20px; }}
.hero h1 {{ color: white !important; margin: 0 0 8px 0; }}
.hero p {{ color: #F3F5F8; margin: 0; font-size: 1.02rem; }}
.section-note {{ background: #FBF8EC; border-right: 5px solid {YELLOW}; padding: 13px 16px; border-radius: 10px; color: {NAVY}; }}
.small-muted {{ color: {GRAY}; font-size: .88rem; }}
.result {{ background: #F7F8FA; border: 1px solid #E5E8ED; border-radius: 16px; padding: 22px; text-align: center; }}
.result-score {{ color: {NAVY}; font-size: 2.4rem; font-weight: 800; }}
footer {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)

ROADS = [
    "طريق الملك عبدالعزيز", "طريق الملك فهد", "شارع الأمير سلطان", "شارع التحلية",
    "شارع فلسطين", "طريق المدينة المنورة", "طريق مكة القديم", "طريق الأمير ماجد",
    "طريق الكورنيش", "طريق الحرمين", "شارع صاري", "شارع حراء", "شارع الأمير متعب"
]
DAYS = ["الأحد", "الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت"]
DAY_MAP = {"الأحد": 6, "الاثنين": 0, "الثلاثاء": 1, "الأربعاء": 2, "الخميس": 3, "الجمعة": 4, "السبت": 5}
WEATHER = {"مشمس": 0, "غائم": 1, "ممطر": 4, "ضباب": 3}
ROAD_STATE = {"طبيعي": 0, "يوجد تحويلة": 1, "أعمال صيانة": 3, "حادث مروري": 2}

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA_URL)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date", "CongestionIndex"]).copy()
    df["Weekday"] = df["Date"].dt.weekday
    df["Month"] = df["Date"].dt.month
    required = ["Weekday", "Month", "WeatherSeverity", "RoadWorkLevel", "TrafficVolume", "AccidentsInsideCity", "AccidentsOutsideCity", "CongestionIndex"]
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=required)

@st.cache_resource(show_spinner=False)
def train_model(data):
    features = ["Weekday", "Month", "WeatherSeverity", "RoadWorkLevel", "TrafficVolume", "AccidentsInsideCity", "AccidentsOutsideCity"]
    X_train, X_test, y_train, y_test = train_test_split(data[features], data["CongestionIndex"], test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=250, max_depth=7, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, features, mean_absolute_error(y_test, predictions), r2_score(y_test, predictions)

@st.cache_data(show_spinner=False)
def get_data_and_metrics():
    data = load_data()
    model, features, mae, r2 = train_model(data)
    return data, model, features, mae, r2

try:
    data, model, features, mae, r2 = get_data_and_metrics()
    data_error = None
except Exception as exc:
    data, model, features, mae, r2 = None, None, [], None, None
    data_error = str(exc)

# Sidebar navigation: the callback updates the radio before Streamlit reruns.
def go_to_prediction():
    st.session_state["page_nav"] = "تنبؤ جديد"

st.sidebar.markdown("<div style='text-align:center;padding:8px 0 18px'><div style='font-size:42px'>🚦</div><div style='font-size:20px;font-weight:800'>نظام جدة المروري</div><div style='font-size:12px;opacity:.8'>التنبؤ بمستوى الازدحام</div></div>", unsafe_allow_html=True)
pages = ["الرئيسية", "تنبؤ جديد", "نتيجة التنبؤ", "الازدحام خلال السنة", "عن البيانات", "أداء النموذج"]
if "page_nav" not in st.session_state:
    st.session_state.page_nav = "الرئيسية"
page = st.sidebar.radio("القائمة الرئيسية", pages, key="page_nav")
st.sidebar.markdown("---")
st.sidebar.caption("لوحة تجريبية لتحليل مؤشرات الازدحام المروري")

if page == "الرئيسية":
    st.markdown("<div class='hero'><h1>🚦 التنبؤ بالازدحام المروري في جدة</h1><p>أدخلي تفاصيل الطريق والوقت والظروف المحيطة للحصول على تقدير لمستوى الازدحام.</p></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("سجلات مجموعة البيانات", f"{len(data):,}" if data is not None else "غير متاح")
    c2.metric("الفترة الزمنية", "عام 2024")
    c3.metric("خوارزمية التنبؤ", "Random Forest")
    st.markdown("### ابدئي من هنا")
    st.write("حددي الشارع واليوم والوقت وحالة الطقس والطريق، ثم اعرضي نتيجة التوقع.")
    st.button("ابدأ التنبؤ الآن", on_click=go_to_prediction, use_container_width=True)
    st.markdown("<div class='section-note'>ملاحظة: مجموعة البيانات المتاحة اصطناعية لأغراض التجربة والتعلم، وليست قراءات مباشرة من حساسات الشوارع.</div>", unsafe_allow_html=True)

elif page == "تنبؤ جديد":
    st.markdown("<div class='hero'><h1>تنبؤ جديد</h1><p>أدخلي بيانات الرحلة للحصول على تقدير لمؤشر الازدحام.</p></div>", unsafe_allow_html=True)
    if data is None:
        st.error("تعذر تحميل مجموعة البيانات. تحققي من اتصال الإنترنت ثم أعيدي تحميل الصفحة.")
        st.code(data_error or "")
    else:
        with st.form("prediction_form"):
            st.markdown("#### 📍 معلومات الطريق والوقت")
            a, b, c = st.columns(3)
            road = a.selectbox("اسم الشارع", ROADS)
            day = b.selectbox("اليوم", DAYS, index=0)
            chosen_time = c.time_input("الوقت (بالساعة والدقيقة)", value=time(7, 30), step=timedelta(minutes=1))
            d, e, f = st.columns(3)
            day_type = d.selectbox("نوع اليوم", ["يوم عمل", "يوم عطلة", "نهاية الأسبوع"])
            direction = e.selectbox("اتجاه الطريق", ["شمال", "جنوب", "شرق", "غرب"])
            event = f.selectbox("وجود مناسبة أو فعالية", ["لا توجد", "توجد فعالية", "موسم أو إجازة"])
            st.markdown("#### 🌦️ الظروف المحيطة")
            g, h, i = st.columns(3)
            weather = g.selectbox("حالة الطقس", list(WEATHER.keys()))
            road_condition = h.selectbox("حالة الطريق", list(ROAD_STATE.keys()))
            schools = i.selectbox("حالة المدارس والجامعات", ["دوام", "إجازة", "لا ينطبق"])
            submitted = st.form_submit_button("اعرض التوقع", use_container_width=True)

        if submitted:
            weekday = DAY_MAP[day]
            # Use the closest available daily dataset averages for the selected weekday.
            weekday_rows = data[data["Weekday"] == weekday]
            base = weekday_rows if not weekday_rows.empty else data
            row = {
                "Weekday": weekday,
                "Month": 12,
                "WeatherSeverity": WEATHER[weather],
                "RoadWorkLevel": ROAD_STATE[road_condition],
                "TrafficVolume": float(base["TrafficVolume"].median()),
                "AccidentsInsideCity": float(base["AccidentsInsideCity"].median()),
                "AccidentsOutsideCity": float(base["AccidentsOutsideCity"].median()),
            }
            raw_score = float(model.predict(pd.DataFrame([row])[features])[0])
            # Small illustrative adjustments for factors not represented in the daily source dataset.
            hour = chosen_time.hour + chosen_time.minute / 60
            time_adjustment = 9 if (7 <= hour < 10 or 16 <= hour < 20) else (3 if 12 <= hour < 15 else -3)
            day_adjustment = -5 if day_type == "نهاية الأسبوع" else (2 if day_type == "يوم عمل" else -2)
            event_adjustment = 7 if event == "توجد فعالية" else (4 if event == "موسم أو إجازة" else 0)
            school_adjustment = 4 if schools == "دوام" and 6 <= hour < 9 else (-2 if schools == "إجازة" else 0)
            road_adjustment = 8 if road_condition == "حادث مروري" else (5 if road_condition == "أعمال صيانة" else (2 if road_condition == "يوجد تحويلة" else 0))
            score = float(np.clip(raw_score + time_adjustment + day_adjustment + event_adjustment + school_adjustment + road_adjustment, 10, 100))
            level = "منخفض" if score < 45 else ("متوسط" if score < 65 else "مرتفع")
            result = {"road": road, "day": day, "time": chosen_time.strftime("%H:%M"), "day_type": day_type,
                      "direction": direction, "event": event, "weather": weather, "road_condition": road_condition,
                      "schools": schools, "score": score, "level": level}
            st.session_state["last_prediction"] = result
            st.success("تم إنشاء التوقع بنجاح. يمكنك مشاهدة التفاصيل من صفحة نتيجة التنبؤ.")
            st.metric("مؤشر الازدحام التقديري", f"{score:.1f} / 100")
            st.subheader(f"مستوى الازدحام: {level}")
            st.caption("هذا تقدير تجريبي يجمع بين نموذج مدرّب على بيانات يومية اصطناعية وتعديلات توضيحية لبعض المدخلات التي لا تتوفر في مجموعة البيانات كقياسات مستقلة.")
            st.button("الانتقال إلى النتيجة", on_click=lambda: st.session_state.update({"page_nav": "نتيجة التنبؤ"}), use_container_width=True)

elif page == "نتيجة التنبؤ":
    st.markdown("<div class='hero'><h1>نتيجة التنبؤ</h1><p>ملخص تفاصيل الحالة المرورية ونتيجة النموذج.</p></div>", unsafe_allow_html=True)
    result = st.session_state.get("last_prediction")
    if not result:
        st.info("ما فيه توقع محفوظ حاليًا. انتقلي إلى صفحة «تنبؤ جديد» وأدخلي البيانات أولًا.")
        st.button("إنشاء توقع جديد", on_click=go_to_prediction, use_container_width=True)
    else:
        st.markdown(f"<div class='result'><div style='color:{GRAY};font-weight:700'>مؤشر الازدحام التقديري</div><div class='result-score'>{result['score']:.1f} / 100</div><div style='font-size:22px;color:{NAVY};font-weight:800'>مستوى الازدحام: {result['level']}</div></div>", unsafe_allow_html=True)
        st.markdown("### تفاصيل الاختيار")
        labels = [("الشارع", "road"), ("اليوم", "day"), ("الوقت", "time"), ("نوع اليوم", "day_type"), ("اتجاه الطريق", "direction"), ("الطقس", "weather"), ("حالة الطريق", "road_condition"), ("الفعالية", "event"), ("المدارس والجامعات", "schools")]
        cols = st.columns(3)
        for idx, (label, key) in enumerate(labels):
            cols[idx % 3].metric(label, result[key])
        st.caption("النتيجة تقديرية وتجريبية؛ مجموعة البيانات لا تحتوي على قياسات منفصلة لكل شارع أو ساعة بالدقيقة.")
        st.button("إجراء توقع آخر", on_click=go_to_prediction, use_container_width=True)

elif page == "الازدحام خلال السنة":
    st.markdown("<div class='hero'><h1>مؤشرات الازدحام خلال عام 2024</h1><p>استعراض السجلات اليومية ومؤشرات السرعة والازدحام.</p></div>", unsafe_allow_html=True)
    if data is None:
        st.error("تعذر تحميل البيانات: " + str(data_error))
    else:
        monthly = data.set_index("Date").resample("MS")["CongestionIndex"].mean()
        st.markdown("#### متوسط مؤشر الازدحام الشهري")
        st.line_chart(monthly, height=280)
        st.markdown("#### متوسط سرعة المركبات شهريًا (كم/ساعة)")
        st.bar_chart(data.set_index("Date").resample("MS")["AverageSpeed"].mean(), height=280)
        st.caption("الرسوم مبنية على السجلات اليومية المنشورة لعام 2024، وهي بيانات اصطناعية وليست قياسات فعلية مباشرة.")

elif page == "عن البيانات":
    st.markdown("<div class='hero'><h1>عن البيانات</h1><p>مصدر البيانات وطريقة استخدامها في النظام.</p></div>", unsafe_allow_html=True)
    st.markdown("### مجموعة البيانات المستخدمة")
    st.write("اسم الملف: `jeddah_traffic_dataset.csv` — يحتوي على 366 سجلًا يوميًا لعام 2024.")
    st.markdown("**المتغيرات المتاحة:** التاريخ، حجم المرور، متوسط السرعة، الحوادث داخل وخارج المدينة، شدة تأثير الطقس، مستوى أعمال الطرق، ومؤشر الازدحام.")
    st.markdown("**المصدر:** [Jeddah Traffic Dataset على GitHub](https://github.com/taha-yasin-saad/jeddah-traffic-dataset)")
    st.warning("يوضح ناشر المجموعة أن البيانات اصطناعية مولّدة برمجيًا ومهيأة للتعليم والتجربة، وليست بيانات خامًا من حساسات أو جهة حكومية. كما أنها يومية ولا تتضمن أسماء شوارع أو توقيتًا بالدقيقة.")
    if data is not None:
        st.metric("عدد السجلات المحمّلة", f"{len(data):,}")
        st.dataframe(data.head(10), use_container_width=True)

elif page == "أداء النموذج":
    st.markdown("<div class='hero'><h1>أداء النموذج</h1><p>مقاييس تقييم النموذج على عينة اختبار من مجموعة البيانات.</p></div>", unsafe_allow_html=True)
    if data is None:
        st.error("تعذر تحميل البيانات: " + str(data_error))
    else:
        x, y = st.columns(2)
        x.metric("متوسط الخطأ المطلق (MAE)", f"{mae:.2f}")
        y.metric("معامل التحديد (R²)", f"{r2:.2f}")
        st.markdown("**الخوارزمية:** Random Forest Regressor")
        st.markdown("**مدخلات النموذج من مجموعة البيانات:** اليوم، الشهر، شدة الطقس، مستوى أعمال الطرق، حجم المرور، وعدد الحوادث داخل وخارج المدينة.")
        st.caption("هذه المقاييس محسوبة على بيانات اصطناعية لعام 2024، ولا تعبّر عن دقة التنبؤ بحركة المرور الفعلية في شوارع جدة.")
