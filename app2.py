import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import pandas as pd

@st.cache_resource
def load_assets():
    try:
        model = tf.keras.models.load_model('language_model.h5')
        labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
                  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']
        return model, labels
    except Exception as e:
        st.error(f"🔴 Model dosyası yüklenemedi!")
        return None, None

model, labels = load_assets()

st.title("🤟 Profesyonel İşaret Dili Tercümanı")

uploaded_file = st.file_uploader("Bir el işareti fotoğrafı yükleyin...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Yüklenen Resim', width=300)

    # ÖN İŞLEME
    img_processed = ImageOps.grayscale(image).resize((28, 28))
    img_final = np.array(img_processed).astype('float32') / 255.0
    img_final = img_final.reshape(1, 28, 28, 1)

    # TAHMİN
    prediction = model.predict(img_final)
    
    # SIRALAMA
    chart_data = pd.DataFrame(prediction[0], index=labels, columns=['Güven'])
    sorted_data = chart_data.sort_values(by='Güven', ascending=False)
    
    # İlk iki aday
    ilk_aday = sorted_data.index[0]
    ikinci_aday = sorted_data.index[1]

    # SONUÇLARI GÖSTER (Yüzdesiz, doğrudan net cevaplar)
    st.divider()
    
    st.header(f"🧐 Tahminim: Bu harf ya **{ilk_aday}** ya da **{ikinci_aday}**")
    
    st.write("---")
    st.subheader(f"En Güçlü Aday: {ilk_aday}")
    st.subheader(f"Diğer İhtimal: {ikinci_aday}")

    # Kutlamalar (Eğer iki adaydan biri B ise balonlar uçsun)
    if ilk_aday == 'B' or ikinci_aday == 'B':
        st.balloons()

    # Grafik meraklıları için gizli kalsın
    with st.expander("Model Analiz Detayı"):
        st.bar_chart(sorted_data)