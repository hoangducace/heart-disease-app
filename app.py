import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ============================================
# CẤU HÌNH TRANG WEB
# ============================================
st.set_page_config(page_title="Chẩn đoán Bệnh Tim AI", page_icon="❤️")

st.title("❤️ Bác sĩ AI: Dự đoán Bệnh Tim")
st.write("Nhập các chỉ số bên dưới để kiểm tra nguy cơ.")

# ============================================
# TẢI MÔ HÌNH (LƯU Ý ĐƯỜNG DẪN)
# ============================================
try:
    with open('heart_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('columns.pkl', 'rb') as f:
        model_columns = pickle.load(f)
except:
    st.error("Chưa thấy file mô hình. Hãy chạy phần huấn luyện trước!")
    st.stop()

# ============================================
# GIAO DIỆN NHẬP LIỆU
# ============================================
# Tạo 2 cột cho đẹp
col1, col2 = st.columns(2)

with col1:
    age = st.number_input('Tuổi', 20, 100, 50)
    sex = st.selectbox('Giới tính', ['Nam', 'Nữ'])
    trestbps = st.number_input('Huyết áp nghỉ (mm Hg)', 90, 200, 120)
    chol = st.number_input('Cholesterol (mg/dl)', 100, 600, 200)
    thalach = st.number_input('Nhịp tim tối đa', 60, 220, 150)
    oldpeak = st.number_input('Chỉ số Oldpeak', 0.0, 6.0, 1.0)

with col2:
    cp = st.selectbox('Loại đau ngực', ['0: Điển hình', '1: Không điển hình', '2: Không đau', '3: Không triệu chứng'])
    fbs = st.selectbox('Đường huyết > 120?', ['Không', 'Có'])
    exang = st.selectbox('Đau khi tập thể dục?', ['Không', 'Có'])
    restecg = st.selectbox('Điện tâm đồ', ['0: Bình thường', '1: Bất thường', '2: Phì đại thất'])
    slope = st.selectbox('Độ dốc ST', ['0: Dốc lên', '1: Bằng phẳng', '2: Dốc xuống'])
    ca = st.slider('Số mạch máu chính (CA)', 0, 4, 0)
    thal = st.selectbox('Thalassemia', ['0: Không rõ', '1: Lỗi cố định', '2: Bình thường', '3: Lỗi đảo ngược'])

# Xử lý dữ liệu nhập vào
sex = 1 if sex == 'Nam' else 0
fbs = 1 if fbs == 'Có' else 0
exang = 1 if exang == 'Có' else 0
cp = int(cp.split(':')[0])
restecg = int(restecg.split(':')[0])
slope = int(slope.split(':')[0])
thal = int(thal.split(':')[0])

# ============================================
# DỰ ĐOÁN
# ============================================
if st.button('🔍 KIỂM TRA NGAY'):
    # Tạo DataFrame từ input
    input_data = pd.DataFrame({
        'age': [age], 'sex': [sex], 'trestbps': [trestbps], 'chol': [chol],
        'fbs': [fbs], 'thalach': [thalach], 'exang': [exang], 'oldpeak': [oldpeak],
        'ca': [ca]
    })

    # Xử lý One-Hot (Thủ công cho khớp với model)
    # Tạo khung rỗng chuẩn
    processed_input = pd.DataFrame(columns=model_columns)
    # Điền các số cơ bản
    for col in input_data.columns:
        processed_input.loc[0, col] = input_data[col].values[0]

    # Điền One-hot
    processed_input = processed_input.fillna(0)
    if f'cp_{cp}' in processed_input.columns: processed_input.loc[0, f'cp_{cp}'] = 1
    if f'restecg_{restecg}' in processed_input.columns: processed_input.loc[0, f'restecg_{restecg}'] = 1
    if f'slope_{slope}' in processed_input.columns: processed_input.loc[0, f'slope_{slope}'] = 1
    if f'thal_{thal}' in processed_input.columns: processed_input.loc[0, f'thal_{thal}'] = 1

    # Chuẩn hóa
    cols_scale = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    processed_input[cols_scale] = scaler.transform(processed_input[cols_scale])

    # Dự báo
    pred = model.predict(processed_input)[0]
    prob = model.predict_proba(processed_input)[0][1]

    if pred == 1:
        st.error(f"⚠️ NGUY CƠ CAO! (Tỷ lệ: {prob:.1%})")
    else:
        st.success(f"✅ AN TOÀN (Tỷ lệ: {prob:.1%})")
