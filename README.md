# 🚨 ResQ-AI 3.0  
### Smart Accident & Health Detection System using Machine Learning  

> AI-powered real-time accident detection system that triggers alerts **only when a crash AND life-threatening condition are detected**.

---

## 🔥 Key Features

- 🚗 Real-time Vehicle Monitoring
- ❤️ Driver Health Analysis (Heart Rate Trends)
- 🤖 Machine Learning Accident Prediction (Random Forest)
- 📊 Ensemble Risk Scoring (RF + LSTM logic)
- 😴 Driver Drowsiness Detection (Simulated CV)
- 🌦️ Weather-based Risk Adjustment
- 🧠 Explainable AI (XAI) for decision transparency
- 📍 GPS Tracking with Emergency Alerts
- 🚑 Automatic Emergency Response Trigger
- 📈 Historical Analytics Dashboard

---

## 🧠 How It Works

1. Sensor data is continuously simulated:
   - Speed
   - Heart Rate
   - Engine Temperature
   - Smoke Level
   - Impact Detection

2. ML models analyze risk:
   - Random Forest → accident probability
   - LSTM logic → future risk trend

3. System triggers alert ONLY if:
   ✔ Crash detected  
   ✔ Driver is in life-threatening condition  

4. Emergency details are generated:
   - Driver info
   - Medical profile
   - GPS location
   - AI explanation (XAI)

---

## ⚙️ Tech Stack

- **Frontend**: Streamlit  
- **Backend**: Python  
- **ML Models**:  
  - Random Forest (Scikit-learn)  
  - LSTM (Conceptual)  
- **Data Handling**: Pandas, NumPy  

---

## 📊 ML Features

- Feature Importance Visualization  
- Ensemble Risk Calculation  
- Health Trend Detection  
- Explainable AI Reasoning  

---

## 🚀 How to Run Locally

```bash
# Clone the repository
git clone https://github.com/your-username/ResQ-AI-3.0.git

# Go into project folder
cd ResQ-AI-3.0

# Install dependencies
pip install -r requirements.txt

# Run the app

🎯 Use Cases
Smart Vehicles 🚗
Fleet Management Systems
Emergency Response Systems 🚑
Driver Safety Monitoring

⚠️ Note
This project uses simulated sensor data. Real-world implementation would require:
IoT sensors
Real-time APIs
Embedded systems integration

👩‍💻 Author
Supritha Y