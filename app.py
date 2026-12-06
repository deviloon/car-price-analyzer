import streamlit as st
import pandas as pd
import os
import plotly.graph_objects as go
from datetime import datetime, date
from pathlib import Path
from src.shap_utils import get_shap
from src.feature_eng import create_features
from src.llm_parser import parse_car_description
from src.predict import DEFAULT_MODEL_PATH, load_model, load_interval_models, predict_price, load_market_coefficient, apply_market_coefficient

st.set_page_config(page_title='Оценка стоимости авто', page_icon="🚗", layout='wide')

# Типографика живёт в отдельном файле: удалите style.css, чтобы вернуть прежний вид.
_css_path = Path(__file__).resolve().parent / ".streamlit" / "style.css"
if _css_path.exists():
    st.markdown(f"<style>{_css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

@st.cache_resource
def init_model():
    return load_model(DEFAULT_MODEL_PATH)

@st.cache_resource
def init_interval_models():
    return load_interval_models()

try:
    model = init_model()
    interval_models = init_interval_models()
    market_coef = load_market_coefficient()
except FileNotFoundError as e:
    st.error(f'Ошибка: {e}')
    st.stop() # Останавливаем сайт, если модели нет

try:
    gigachat_credentials = st.secrets.get("GIGACHAT_CREDENTIALS", "")
except FileNotFoundError:
    # A fresh clone has no .streamlit/secrets.toml; AI parsing stays disabled.
    gigachat_credentials = ""
gigachat_credentials = gigachat_credentials or os.environ.get("GIGACHAT_CREDENTIALS", "")
if 'car_data' not in st.session_state:
    st.session_state.car_data = {}
if "llm_fields" not in st.session_state:
    st.session_state.llm_fields = [] # Здесь будем хранить ключи, которые нашел ИИ

# Unknown остаётся категорией модели, в интерфейсе показываем «Неизвестно».
UNKNOWN_UI = "Неизвестно"
UNKNOWN_MODEL = "Unknown"
_display_to_raw = {}

def show_value(value):
    """Показать значение с заглавной буквы, пустое и Unknown заменить на «Неизвестно»."""
    raw = "" if value is None else str(value)
    if raw.strip().lower() in ("", "unknown", "none", "null", "nan"):
        text = UNKNOWN_UI
    else:
        text = raw[:1].upper() + raw[1:]
    if text != raw:
        _display_to_raw[text] = raw
    return text

def raw_value(value):
    """Вернуть исходное значение поля, которое ушло бы в модель до показа."""
    return _display_to_raw.get(value, value)

# Функция для подсветки названий полей
def get_label(key, base_name):
    if key in st.session_state.car_data:
        val = st.session_state.car_data[key]
        
        # Список значений, которые считаются "ИИ ничего не нашел"
        invalid_values = [None, "", UNKNOWN_MODEL, "unknown", UNKNOWN_UI, "null", "nan", "None"]
        
        # Подсвечиваем ЗВЕЗДОЧКОЙ только если ИИ действительно нашел реальное значение
        if val not in invalid_values:
            return f"{base_name} ✨"
            
    return base_name

st.title('Оценка стоимости автомобиля')
st.write('Введите параметры автомобиля, чтобы узнать его примерную рыночную стоимость.')
st.markdown('<p class="disclaimer">Оценка ориентировочная. Диагностика и проверка истории всё равно нужны.</p>', unsafe_allow_html=True)

with st.expander('Шаг 1: Автозаполнение формы с помощью ИИ', expanded=True):
    user_description = st.text_area(
        'Введите описание автомобиля своими словами:',
        placeholder="Например: Продаю ладу гранту 15 года, 2 владельца, пробег 40к, механика, 87 сил"
    )
    if st.button('Распарсить через ИИ'):
        if not gigachat_credentials:
            st.error("Ключ GIGACHAT_CREDENTIALS не найден. Добавьте его в .streamlit/secrets.toml или в переменную окружения GIGACHAT_CREDENTIALS.")
        elif not user_description.strip():
            st.warning("Пожалуйста, введите описание автомобиля.")
        else:
            with st.status("Нейросеть извлекает характеристики...", expanded=True) as status:
                st.write("Подключение к GigaChat...")
                try:
                    st.write("Извлечение параметров автомобиля...")
                    parsed = parse_car_description(user_description, gigachat_credentials)
                    st.write("Заполнение формы...")
                    st.session_state.car_data = {str(k).lower(): v for k, v in parsed.items()}
                    st.session_state.llm_fields = list(st.session_state.car_data.keys())
                    status.update(label="Данные успешно распознаны! Проверьте форму ниже.", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="Произошла ошибка при обращении к ИИ", state="error", expanded=False)
                    st.error(f"Ошибка: {e}")

st.markdown("---")
st.subheader('Шаг 2: Проверка и корректировка параметров')
if st.session_state.llm_fields:
    st.info('Поля, которые заполнил искусственный интеллект, отмечены значком ✨. Проверьте их правильность!')
cd = st.session_state.car_data

col1, col2, col3, col4 = st.columns(4)

with col1:
    brand = st.text_input(get_label("brand", "Марка"), value=show_value(cd.get("brand", "lada")))
    car_name = st.text_input(get_label("car_name", "Название машины"), value=show_value(cd.get("car_name", "Лада Гранта")))
    
    init_year = int(cd.get("year", 2015)) if cd.get("year") else 2015
    year = st.number_input(get_label("year", "Год выпуска"), max_value=2025, value=init_year, step=1)
    if year < 1990:
        st.warning('Внимание! Модель плохо предсказывает цену автомобилей с таким годом выпуска. Будьте внимательны и учтите, что предсказанная цена будет менее точна, чем обычно.')
        
    init_mileage = int(cd.get("mileage", 40000)) if cd.get("mileage") else 40000
    mileage = st.number_input(get_label("mileage", "Пробег (км)"), min_value=0, value=init_mileage, step=1000)
    if mileage > 999999:
        st.warning('Внимание! Модель плохо предсказывает цену автомобилей с таким пробегом. Будьте внимательны и учтите, что предсказанная цена будет менее точна, чем обычно.')
        
    eng_types = ['бензин', 'дизель', 'электро', 'газ', 'газ/бензин', 'ГБО']
    eng_labels = ['Бензин', 'Дизель', 'Электро', 'Газ', 'Газ/Бензин', 'ГБО']
    parsed_eng = str(cd.get("engine_type", "бензин")).lower()
    eng_idx = eng_types.index(parsed_eng) if parsed_eng in eng_types else 0
    eng_label = st.selectbox(get_label("engine_type", "Тип двигателя"), eng_labels, index=eng_idx)
    engine_type = eng_types[eng_labels.index(eng_label)]

with col2:
    init_power = int(cd.get("power", 87)) if cd.get("power") else 87
    power = st.number_input(get_label("power", "Мощность (л.с.)"), min_value=0, value=init_power, step=1)
    
    init_vol = float(cd.get("engine_vol", 1.6)) if cd.get("engine_vol") else 1.6
    engine_vol = st.number_input(get_label("engine_vol", "Объем двигателя (л)"), min_value=0.0, value=init_vol, step=0.1)
    
    owner_types = ["Частное лицо", "Дилер/Салон"]
    parsed_owner = str(cd.get("owner", "Частное лицо")).lower()
    owner_idx = 1 if ("дилер" in parsed_owner or "салон" in parsed_owner or "фирма" in parsed_owner) else 0
    owner = st.selectbox(get_label("owner", "Владелец"), owner_types, index=owner_idx)

    init_rest = int(cd.get("restyling")) if cd.get("restyling") and str(cd.get("restyling")).isdigit() else 1
    restyling = st.number_input(get_label("restyling", "Рестайлинг"), value=init_rest, step=1, min_value=0, help="0 или 1. Если значение неизвестно, оставьте 1.")
    
    init_gen = int(cd.get("generation")) if cd.get("generation") and str(cd.get("generation")).isdigit() else 1
    generation = st.number_input(get_label("generation", "Поколение"), value=init_gen, step=1, min_value=0, help="Поколение модели. Редкие и несуществующие сочетания расширяют диапазон цены.")

with col3:
    trans_types = ['АКПП', 'МКПП', 'CVT', 'РКПП', 'редуктор']
    trans_labels = ['АКПП', 'МКПП', 'CVT', 'РКПП', 'Редуктор']
    parsed_trans = str(cd.get("transmission", "МКПП")).upper()
    if "АВТОМАТ" in parsed_trans: parsed_trans = "АКПП"
    elif "МЕХАНИКА" in parsed_trans: parsed_trans = "МКПП"
    elif "ВАРИАТОР" in parsed_trans: parsed_trans = "CVT"
    elif "РОБОТ" in parsed_trans: parsed_trans = "РКПП"
    trans_idx = trans_types.index(parsed_trans) if parsed_trans in trans_types else 0
    trans_label = st.selectbox(get_label("transmission", "Коробка передач"), trans_labels, index=trans_idx)
    transmission = trans_types[trans_labels.index(trans_label)]
    drive_types = ['передний', 'задний', '4WD', 'двигатель посередине (MID)']
    drive_labels = ['Передний', 'Задний', '4WD', 'Двигатель посередине (MID)']
    parsed_drive = str(cd.get("drive_type", "передний")).lower()
    if "полн" in parsed_drive or "4wd" in parsed_drive or "4x4" in parsed_drive:
        drive_idx = 2
    elif "задн" in parsed_drive:
        drive_idx = 1
    elif "сред" in parsed_drive or "mid" in parsed_drive:
        drive_idx = 3
    else:
        drive_idx = 0
    drive_label = st.selectbox(get_label("drive_type", "Привод"), drive_labels, index=drive_idx)
    drive_type = drive_types[drive_labels.index(drive_label)]
    
    equipment = st.text_input(get_label("equipment", "Комплектация"), value=show_value(cd.get("equipment", UNKNOWN_MODEL)))
    region = st.text_input(get_label("region", "Регион"), value=show_value(cd.get("region", UNKNOWN_MODEL)))
    special_marks = st.text_input(get_label("special_marks", "Особые отметки (негативные)"), value=show_value(cd.get("special_marks", 'нет')), help="Только повреждения и проблемы. Если их нет, оставьте «Нет».")

with col4:
    steering_types = ['левый', 'правый']
    steering_labels = ['Левый', 'Правый']
    parsed_wheel = str(cd.get("steering_wheel", "левый")).lower()
    wheel_idx = 1 if "прав" in parsed_wheel else 0
    wheel_label = st.selectbox(get_label("steering_wheel", "Руль"), steering_labels, index=wheel_idx)
    steering_wheel = steering_types[steering_labels.index(wheel_label)]

    parsed_color = str(cd.get("color", "черный")).replace("ё", "е").lower()
    color = st.text_input(get_label("color", "Цвет"), value=show_value(parsed_color))
    
    owners_list = ['1', '2', '3', '4 и более']
    parsed_owners = str(cd.get("owners_count", "1"))
    owners_idx = owners_list.index(parsed_owners) if parsed_owners in owners_list else 0
    owners_count = st.selectbox(get_label("owners_count", "Владельцы"), owners_list, index=owners_idx)

    init_date = date.today()
    if cd.get("ad_date"):
        try:
            init_date = datetime.strptime(str(cd.get("ad_date")), "%Y-%m-%d").date()
        except Exception:
            pass
    ad_date = st.date_input(get_label("ad_date", "Дата размещения объявления"), value=init_date, max_value=date.today(), min_value=date(1999, 1, 1), format="DD.MM.YYYY", help="Нужна только для справки. Модель видит фиксированный 2025 год, сдвиг рынка учитывается рыночной поправкой.")
    
    parsed_body = str(cd.get("body_type", "седан"))
    body_type = st.text_input(get_label("body_type", "Тип кузова"), value=show_value(parsed_body))
st.markdown("---")
st.subheader('Дополнительно (необязательно)')
user_role = st.radio("Кто вы:", ["Я покупатель", "Я продавец"], horizontal=True)
user_target_price = st.number_input(
    "Введите цену (например, из объявления) в рублях, чтобы проверить её на адекватность:",
    min_value = 0,
    value = 0,
    step = 50000
)



st.markdown("---")
if st.button("Рассчитать цену и влияние факторов", width='content', type="primary"):
    st.subheader("Шаг 3: Результат оценки")
    st.session_state.llm_fields = []
    raw_data = {
        "Марка": [raw_value(brand)],
        "Название машины": [raw_value(car_name)],
        "Год": [year],
        "Пробег": [mileage],
        "Тип двигателя": [raw_value(engine_type)],
        "Мощность": [power],
        "Объем двигателя": [engine_vol],
        "Владелец": [owner],
        "Рестайлинг": [restyling],
        "Поколение": [generation],
        "Коробка передач": [raw_value(transmission)],
        "Привод": [raw_value(drive_type)],
        "Комплектация": [raw_value(equipment)],
        "Регион": [raw_value(region)],
        "Особые отметки": [raw_value(special_marks)],
        "Руль": [raw_value(steering_wheel)],
        "Цвет": [raw_value(color)],
        "Владельцы": [owners_count],
        "Дата размещения объявления": [ad_date],
        "Тип кузова": [raw_value(body_type)]
    }
    df_raw = pd.DataFrame(raw_data)
    df_prepared = create_features(df_raw)
    result = predict_price(model, df_prepared, interval_models)
    if market_coef:
        result = apply_market_coefficient(result, market_coef)

    price_str = f"{result['price']:,}".replace(",", " ") + " ₽"
    st.success("Расчет успешно завершен!")
    with st.container(border=True):
        st.metric(label="Рекомендуемая цена", value=price_str)
        range_lower = f"{result['lower_bound']:,}".replace(",", " ")
        range_upper = f"{result['upper_bound']:,}".replace(",", " ")

        rel_width = (result['upper_bound'] - result['lower_bound']) / result['price']
        if rel_width < 0.45:
            tier_label = "Высокая"
            tier_text = "Похожие автомобили продаются по близким ценам, оценке можно доверять"
        elif rel_width <= 0.85:
            tier_label = "Средняя"
            tier_text = "Похожие автомобили продаются по заметно разным ценам, реальная цена может отличаться от оценки"
        else:
            tier_label = "Низкая"
            tier_text = "Похожие автомобили продаются по очень разным ценам, итог во многом решают состояние и осмотр"
        tier_class = {"Высокая": "tier-high", "Средняя": "tier-medium", "Низкая": "tier-low"}[tier_label]
        tier_detail = tier_text[:1].lower() + tier_text[1:]
        st.markdown(
            f'<p class="range-line"><b>Реалистичный диапазон ({result["coverage_percent"]}%):</b> '
            f'{range_lower} – {range_upper} ₽</p>'
            f'<p class="tier-line"><span class="tier-pill {tier_class}">Точность {tier_label.lower()}</span>'
            f': {tier_detail}</p>',
            unsafe_allow_html=True,
        )

    if result['price'] < 150000:
        st.warning(
            'Внимание! Прогноз ниже минимальной цены обучающих данных. Проверьте\n' \
            'правильность введённых данных. Если вы уверены в корректности ваших данных -\n' \
            'этот автомобиль сложно оценить автоматически.'
            )

    if user_target_price > 0:
        lower_str = f"{result['lower_bound']:,}".replace(",", " ")
        upper_str = f"{result['upper_bound']:,}".replace(",", " ")
        if user_target_price < result['lower_bound']:
            gap = f"{result['lower_bound'] - user_target_price:,}".replace(",", " ")
            if user_role == "Я покупатель":
                st.error(
                    f"**Цена заметно ниже рынка** — примерно {gap} ₽ под нижней границей диапазона.\n\n"
                    "Так бывает при скрученном пробеге, скрытых дефектах после ДТП, "
                    "проблемах с документами или срочной продаже. Проверяйте машину особенно "
                    "придирчиво: дешёвым просто так не бывает."
                )
            else:
                st.error(
                    f"**Цена заметно ниже рынка** — примерно {gap} ₽ под нижней границей диапазона.\n\n"
                    f"Объявление уйдёт очень быстро, но вы оставляете на столе около {gap} ₽. "
                    f"Если спешки нет — поднимайте цену ближе к {lower_str} ₽."
                )
        elif user_target_price > result['upper_bound']:
            gap = f"{user_target_price - result['upper_bound']:,}".replace(",", " ")
            if user_role == "Я покупатель":
                st.error(
                    f"**Цена выше рынка** — переплата около {gap} ₽ даже против верхней границы.\n\n"
                    f"Уместен жёсткий торг: обоснованная вилка начинается от {upper_str} ₽ и ниже."
                )
            else:
                st.error(
                    f"**Цена выше рынка** — примерно {gap} ₽ над верхней границей диапазона.\n\n"
                    "Покупатель уйдёт к аналогам, объявление рискует зависнуть. "
                    f"Либо закладывайте торг около {gap} ₽, либо ставьте цену ближе к {upper_str} ₽."
                )
        else:
            st.info(
                f"Введённая цена в пределах рыночной нормы ({lower_str}–{upper_str} ₽)."
            )

    st.markdown("---")
    st.subheader("Анализ факторов ценообразования (SHAP)")
    with st.spinner('Интерпретация модели...'):
        try:
            shap_data = get_shap(model, df_prepared)
            effects = shap_data["effects_list"]
    
            feature_groups = {
                "📊 Пробег, возраст и износ": ["Пробег", "Пробег за год", "Год", "Возраст", "Год размещения"],
                "⚙️ Двигатель и динамика": ["Мощность", "Объем двигателя", "Литровая мощность", "Тип двигателя", "Коробка передач", "Привод"],
                "📜 История и владельцы": ["Владельцы", "Тип продавца", "Особые отметки", "Владелец"],
                "🚘 Бренд и модель": ["Марка", "Модель", "Название машины", "Класс бренда"],
                "🎨 Кузов и комплектация": ["Тип кузова", "Цвет", "Рестайлинг", "Поколение", "Комплектация", "Руль"],
                "📍 Прочее (География и др.)": ["Регион"]
            }
            feat_to_group = {}
            for grp_name, feats in feature_groups.items():
                for f in feats:
                    feat_to_group[f] = grp_name
            grouped_effects = {}
            for item in effects:
                grp = feat_to_group.get(item['name'], '📍 Прочее (География и др.)')
                if grp not in grouped_effects:
                    grouped_effects[grp] = []
                grouped_effects[grp].append(item)

            group_totals = {}
            for grp_name, items in grouped_effects.items():
                group_totals[grp_name] = sum(i['effect_rubles'] for i in items)

            active_groups = {k: v for k, v in group_totals.items() if v != 0}
            # Укорачиваем названия групп для подписей оси X, чтобы красиво влезали
            short_labels = [k.split(" ", 1)[-1] for k in active_groups.keys()] # Убираем эмодзи для оси X

            x_labels = ["Базовая цена"] + short_labels + ["Итоговая цена"]
            y_values = [shap_data["base_rubles"]] + list(active_groups.values()) + [shap_data["pred_rubles"]]
            measures = ["absolute"] + ["relative"] * len(active_groups) + ["total"]
            fig = go.Figure(go.Waterfall(
                name="Влияние групп",
                orientation="v",
                measure=measures,
                x=x_labels,
                textposition="outside",
                text=[f"{v/1000:+.0f}k" if m == "relative" else f"{v/1000:.0f}k" for v, m in zip(y_values, measures)],
                y=y_values,
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                decreasing={"marker": {"color": "#FF4B4B"}},
                increasing={"marker": {"color": "#00CC96"}},
                totals={"marker": {"color": "#3b82f6"}}
            ))
            
            fig.update_layout(
                title="Формирование цены по категориям факторов",
                title_font_size=20,
                font=dict(size=15),
                showlegend=False,
                margin=dict(l=10, r=10, t=40, b=10),
                height=420
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.write("Детальный разбор по категориям:")

            def format_effect(item):
                sign = "🟢 +" if item["effect_rubles"] > 0 else "🔴 "
                val_str = str(item["value"]) if item["value"] is not None else "Не указано"
                return f"{sign}**{item['name']}** ({val_str}): **{item['effect_rubles']:,}** ₽".replace(",", " ")

            for grp_name, items in grouped_effects.items():
                # Считаем суммарное влияние всей группы
                grp_total = sum(i["effect_rubles"] for i in items)
                sign = "+" if grp_total > 0 else ""
                
                # Заголовок expander'а с суммой
                expander_title = f"{grp_name} ({sign}{grp_total:,} ₽)".replace(",", " ")
                
                with st.expander(expander_title, expanded=False):
                    for item in items:
                        st.write(format_effect(item))

        except Exception as e:
            st.warning(f"Не удалось построить график SHAP: {e}")








    with st.expander("Посмотреть сгенерированные признаки (для отладки)"):
        st.dataframe(df_prepared)
