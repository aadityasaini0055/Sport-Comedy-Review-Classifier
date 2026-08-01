import streamlit as st
import re
import pandas as pd
import numpy as np
import joblib

def mycleaning(doc):
    return re.sub("[^a-zA-Z ]","",doc).lower()

model=joblib.load("sport_comedy.pkl")

st.set_page_config(layout='wide')
#st.image("sport_comedy_banner_transparent.png")

#Second image used in main screen but formate in html.
# with open("sport_comedy_banner (2).html", "r", encoding="utf-8") as f:
#     html = f.read()

# st.components.v1.html(html, height=400, scrolling=False)


st.markdown("""
<style>

.banner{
    width:100%;
    height:220px;
    border-radius:22px;
    overflow:hidden;
    position:relative;
    background:linear-gradient(135deg,#020617,#0f172a,#1d4ed8,#7c3aed);
    box-shadow:0 0 35px rgba(0,0,0,.55);
    border:1px solid rgba(255,255,255,.15);
}

/* Floating Emojis */

.e1,.e2,.e3,.e4,.e5,.e6,.e7,.e8{
    position:absolute;
    font-size:34px;
    animation:float 4s ease-in-out infinite alternate;
}

.e1{left:5%;top:20px;animation-delay:0s;}
.e2{left:18%;top:150px;animation-delay:.5s;}
.e3{left:32%;top:40px;animation-delay:1s;}
.e4{left:48%;top:160px;animation-delay:1.5s;}
.e5{left:64%;top:25px;animation-delay:2s;}
.e6{left:78%;top:145px;animation-delay:2.5s;}
.e7{left:90%;top:50px;animation-delay:3s;}
.e8{left:40%;top:90px;font-size:26px;animation-delay:3.5s;}

@keyframes float{
    0%{
        transform:translateY(0px) rotate(-8deg);
    }
    100%{
        transform:translateY(-18px) rotate(8deg);
    }
}

/* Title */

.title{
    position:absolute;
    width:100%;
    top:35%;
    text-align:center;
    color:white;
    animation:drop 1.4s ease;
}

.title h1{
    margin:0;
    font-size:36px;
    font-weight:900;
    letter-spacing:2px;
    text-shadow:0 0 18px cyan;
}

.title p{
    margin-top:8px;
    color:#dbeafe;
    font-size:18px;
    font-weight:600;
}

@keyframes drop{
    0%{
        transform:translateY(-120px);
        opacity:0;
    }
    100%{
        transform:translateY(0);
        opacity:1;
    }
}

/* Glowing Line */

.line{
    position:absolute;
    bottom:0;
    left:-100%;
    width:200%;
    height:4px;
    background:linear-gradient(90deg,
    transparent,#00f7ff,#ffffff,#ff00ff,transparent);
    animation:move 3s linear infinite;
}

@keyframes move{
    from{left:-100%;}
    to{left:100%;}
}

</style>

<div class="banner">

<div class="e1">⚽</div>
<div class="e2">🏏</div>
<div class="e3">🏀</div>
<div class="e4">🎾</div>
<div class="e5">😂</div>
<div class="e6">🎭</div>
<div class="e7">🎤</div>
<div class="e8">🤣</div>
 

<div class="title">
<h1>SPORT ⚡ COMEDY REVIEW CLASSIFIER</h1>
<p>AI • Powered By (NLP) • Machine Learning Prediction</p>
</div>

<div class="line"></div>

</div>

""", unsafe_allow_html=True)
st.sidebar.image("sport_sideimage.png")
#st.sidebar.image("sport_sideimg.png")

st.write("")
st.sidebar.title("About Project ⬇️")
st.sidebar.write("""This project uses Machine Learning and Natural Language Processing (NLP) to 
analyze input text and predict whether it belongs to the Sports⚽ or Comedy😂 category.

**Features**
- 🎥 Sport/Comedy Recommendations
- 🔍 Search And Predict
- 🤖 ML-Based Suggestions
- ⚡ Fast Predictions
- 📊 Interactive UI



""")

st.sidebar.title("Technologies Used🛠️")
st.sidebar.write("""
🐍 Python  
📊 Pandas  
🔢 NumPy  
📝 NLP  
🤖 Scikit-learn  
🎨 Streamlit
""")


st.sidebar.title("About Us👥")
st.sidebar.write("We are a group of AI Engineers at Ducat We are a team passionate about using Artificial Intelligence and Machine Learning to solve real-world problems. Our goal is to analyze customer opinions and understand their feedback using data-driven techniques.")


st.markdown("""
<style>
.msg-box{
    background:#1e293b;
    padding:15px;
    border-radius:12px;
    color:white;
    font-size:22px;
    font-weight:bold;
    text-align:left;
    display:inline-block;
}
</style>

<div class="msg-box">
 Enter Message ✍️
</div>
""", unsafe_allow_html=True)


# 1. Input Box (Pehle box me label daal sakte hain)
sample=st.text_input("")

# 2. Button click check
if st.button("🔍 Predict"):
    if sample.strip():  # Check karta hai ki user ne kuch likha hai ya nahi
        pred = model.predict([sample])
        
        # UI par result dikhane ke liye:
        st.success(f"Prediction: {pred[0]}")
    else:
        st.warning("Kripya pehle koi message enter karein!")

# st.write("#### Bulk prediction🔮") #replace here this to small code
st.markdown("""
<style>
.msg-box{
    background:#1e293b;
    padding:15px;
    border-radius:12px;
    color:white;
    font-size:22px;
    font-weight:bold;
    text-align:left;
    display:inline-block;
}
</style>

<div class="msg-box">
Bulk Prediction 🔮
</div>
""", unsafe_allow_html=True)

file=st.file_uploader("select file",type=["csv","txt"])
if file:
    df=pd.read_csv(file,names=["MSG"])   
    placeholder=st.empty()
    placeholder.dataframe(df)
    if st.button("🔍 Predict",key="b2"):
        corpus=df.MSG
        pred=model.predict(corpus)
        prob=np.max(model.predict_proba(corpus),axis=1)
        df['Msg Type']=pred
        df['Confidance']=prob
        placeholder.dataframe(df)