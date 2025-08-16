import streamlit as st
import pickle
import numpy as np
import joblib
import base64

# Load model + data
pipe = joblib.load("pipe3.pkl")
df = pickle.load(open('df.pkl','rb'))

# Function to set background
def add_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    /* Transparent card style */
    .block-container {{
        background: rgba(255, 255, 255, 0.75); /* semi-transparent white */
        padding: 2rem;
        border-radius: 12px;
    }}
    /* Titles and labels black */
    h1, h2, h3, h4, h5, h6, .stMarkdown p, label {{
        color: #000000 !important;
        font-weight: bold;
    }}
    /* Dropdown text white */
    div[data-baseweb="select"] span {{
        color: #ffffff !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# Call background function
add_bg_from_local("background.jpg")

# App title
st.title("💻 LapPredict \n")
st.title("Laptop Price Predictor")
st.write("Fill in your laptop specifications and get an estimated price instantly.")

# --- Layout for inputs ---
col1, col2 = st.columns(2)

with col1:
    company = st.selectbox('🏢 Brand', sorted(df['Company'].unique(), reverse=True))
    type = st.selectbox('💼 Type of Laptop', df['TypeName'].unique())
    ram = st.selectbox('💾 RAM (in GB)', [2,4,6,8,12,16,24,32,64])
    weight = st.number_input('⚖️ Weight of the Laptop (kg)', min_value=0.5, max_value=5.0, step=0.1)
    touchscreen = st.selectbox('🖐️ Touchscreen', ['No','Yes'])
    ips = st.selectbox('🖥️ IPS Display', ['No','Yes'])

with col2:
    screen_size = st.slider('📏 Screen Size (inches)', 10.0, 18.0, 13.0)
    resolution = st.selectbox('🔎 Screen Resolution',
                              ['1920x1080','1366x768','1600x900','3840x2160',
                               '3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'])
    cpu = st.selectbox('⚙️ CPU', df['Cpu brand'].unique())
    hdd = st.selectbox('💽 HDD (in GB)', [0,128,256,512,1024,2048])
    ssd = st.selectbox('🚀 SSD (in GB)', [0,8,128,256,512,1024])
    gpu = st.selectbox('🎮 GPU', df['Gpu brand'].unique())
    os = st.selectbox('🖥️ Operating System', df['os'].unique())

# --- Prediction ---
if st.button('🔮 Predict Price'):
    # query preparation
    touchscreen = 1 if touchscreen == 'Yes' else 0
    ips = 1 if ips == 'Yes' else 0
    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5 / screen_size

    query = np.array([company, type, ram, weight, touchscreen, ips, ppi, cpu, hdd, ssd, gpu, os])
    query = query.reshape(1, 12)

    # prediction
    predicted_price = int(np.exp(pipe.predict(query)[0]))

    # --- Styled output box ---
    st.markdown(
        f"""
        <div style="background-color: rgba(255, 255, 255, 0.75);
                    padding:20px;
                    border-radius:12px;
                    text-align:center;">
            <h2 style="color:#000000;">
                💰 Estimated Price: <span style="color:green;">₹ {predicted_price:,}</span>
            </h2>
        </div>
        """,
        unsafe_allow_html=True
    )

# --- Footer ---
st.markdown(
    """
    <hr style="border: 1px solid #ddd;">
    <div style="text-align: center; color: #000000; font-size: 16px; padding: 10px;">
        <p><b>Made by Hritik Nangliya</b></p>
        <p>📱 8239903044 | ✉️ 2022uec1659@mnit.ac.in</p>
    </div>
    """,
    unsafe_allow_html=True
)
