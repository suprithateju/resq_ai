
"""
ResQ-AI 3.0 - Machine Learning Enhanced Version
Smart Accident & Health Detection System with Advanced ML & Feature Additions
Alerts ONLY when vehicle crashes AND person is in danger
"""

import streamlit as st
import random
import time
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ==================== HELPER CLASSES (RE-ADDED FOR COMPLETENESS) ====================

class HealthPredictor:
    """Detects rapid changes in driver's health data (Heart Rate)"""
    def __init__(self, window_size=10):
        self.heart_readings = []
        self.window_size = window_size

    def add_reading(self, heart_rate):
        self.heart_readings.append(heart_rate)
        if len(self.heart_readings) > self.window_size:
            self.heart_readings.pop(0)

    def detect_trend(self):
        if len(self.heart_readings) < 5:
            return "NORMAL", None
        
        current_window = np.array(self.heart_readings)
        
        # Trend detection logic (simplified)
        mean_rate = np.mean(current_window)
        std_dev = np.std(current_window)
        
        if std_dev > 15: # High variability/Stress
            return "HIGH_VARIABILITY", std_dev
        
        if len(current_window) >= 5:
            # Check for rapid increase
            start = np.mean(current_window[:3])
            end = np.mean(current_window[-3:])
            
            if end - start > 20: # 20 bpm increase over the short window
                return "RAPID_INCREASE", end
            if start - end > 20:
                return "RAPID_DECREASE", end

        return "STABLE", mean_rate

# ==================== ADVANCED ML MODEL INITIALIZATION (UPDATED) ====================

class AccidentPredictor:
    """Machine Learning model for accident prediction (Random Forest)"""
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.train_initial_model()
    
    def train_initial_model(self):
        """Train model with synthetic data"""
        np.random.seed(42)
        n_samples = 1000
        
        # Normal driving scenarios (no accident)
        normal_speed = np.random.normal(60, 20, n_samples//2)
        normal_temp = np.random.normal(75, 10, n_samples//2)
        normal_heart = np.random.normal(80, 10, n_samples//2)
        normal_smoke = np.random.normal(200, 50, n_samples//2)
        normal_impact = np.zeros(n_samples//2)
        normal_labels = np.zeros(n_samples//2)
        
        # Accident scenarios
        accident_speed = np.random.normal(90, 15, n_samples//2)
        accident_temp = np.random.normal(85, 15, n_samples//2)
        accident_heart = np.random.normal(130, 20, n_samples//2)
        accident_smoke = np.random.normal(400, 100, n_samples//2)
        accident_impact = np.random.binomial(1, 0.7, n_samples//2)
        accident_labels = np.ones(n_samples//2)
        
        # Combine data
        X = np.column_stack([
            np.concatenate([normal_speed, accident_speed]),
            np.concatenate([normal_temp, accident_temp]),
            np.concatenate([normal_heart, accident_heart]),
            np.concatenate([normal_smoke, accident_smoke]),
            np.concatenate([normal_impact, accident_impact])
        ])
        y = np.concatenate([normal_labels, accident_labels])
        
        # Train model
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
    
    def predict_accident_probability(self, speed, temp, heart, smoke, impact):
        """Predict probability of accident"""
        if not self.is_trained:
            return 0.0
        
        features = np.array([[speed, temp, heart, smoke, int(impact)]])
        features_scaled = self.scaler.transform(features)
        probability = self.model.predict_proba(features_scaled)[0][1]
        return probability
    
    def get_feature_importance(self):
        """Get importance of each feature"""
        if not self.is_trained:
            return {}
        
        features = ['Speed', 'Temperature', 'Heart Rate', 'Smoke', 'Impact']
        importance = dict(zip(features, self.model.feature_importances_))
        return importance

class LSTMForecaster:
    """[STUB] LSTM/RNN for time-series prediction of critical events"""
    def __init__(self):
        self.ready = True
    
    def predict_future_risk(self, speed_history):
        """Predicts risk based on speed/accel patterns (Placeholder for LSTM)"""
        if len(speed_history) < 5:
            return 0.0, "INSUFFICIENT_HISTORY"
        
        # Simple heuristic stub: high variance in speed means high risk
        speed_std = np.std(np.array(speed_history)[-5:])
        
        risk = min(speed_std * 0.05, 1.0)
        status = "Risk High" if risk > 0.4 else "Monitoring"
        return risk, status

class DrowsinessDetector:
    """[STUB] Computer Vision for Drowsiness Detection"""
    def __init__(self):
        self.ready = True
    
    def check_drowsiness(self):
        """Simulates computer vision output"""
        if random.random() < 0.02:
            return True, random.uniform(0.7, 0.9)
        return False, random.uniform(0.1, 0.3)

def get_xai_explanation(speed, temp, heart, smoke, impact, accident_prob):
    """[STUB] Generates Explainable AI reasoning based on current sensor inputs"""
    if accident_prob < 0.5:
        return "Low risk. No specific factors flagged."
    
    reasons = []
    
    if impact:
        reasons.append("Primary driver: Vehicle Impact Detected (Absolute Trigger)")
    if speed > 80 and not impact:
        reasons.append(f"High Speed ({speed} km/h) contributing to elevated risk.")
    if heart > 130:
        reasons.append(f"High Heart Rate ({heart} bpm) indicating acute distress/stress.")
    if smoke > 600:
        reasons.append(f"Significant Smoke Detected ({smoke}) introducing environmental hazard.")
    if temp > 100:
        reasons.append(f"Critical Engine Temperature ({temp}°C) suggesting mechanical failure risk.")
        
    if not reasons:
        return f"Model flagged elevated probability ({accident_prob:.1%}) based on complex feature interaction (Random Forest)."

    return "\n".join(reasons)

# ==================== NEW FEATURE ADDITIONS ====================

class RouteData:
    """Manages driver behavior and route scoring"""
    def __init__(self):
        self.harsh_braking_count = 0
        self.harsh_accel_count = 0
        self.previous_speed = 0
        self.score = 100 # Starting score
        self.route_safety_score = random.randint(60, 95) # Stub for historical route data
        self.last_update_time = time.time()
        
    def update_behavior(self, current_speed):
        """Tracks harsh events based on acceleration change"""
        delta_t = time.time() - self.last_update_time
        if delta_t == 0: delta_t = 1.0 # Avoid division by zero
        
        acceleration = (current_speed - self.previous_speed) / delta_t
        self.previous_speed = current_speed
        self.last_update_time = time.time()
        
        score_change = 0
        
        if acceleration > 25: # Harsh acceleration (stub value)
            self.harsh_accel_count += 1
            score_change = -1
        elif acceleration < -30: # Harsh braking (stub value)
            self.harsh_braking_count += 1
            score_change = -2
            
        self.score = max(0, min(100, self.score + score_change))
        
        return self.score

def get_weather_data(gps):
    """[STUB] Fetches current weather and road condition integration"""
    conditions = random.choice(["Clear", "Light Rain", "Fog", "Heavy Rain"])
    if conditions in ["Fog", "Heavy Rain"] and random.random() < 0.4:
        risk_factor = 1.2
    else:
        risk_factor = 1.0
        
    return conditions, risk_factor
    
# ==================== CORE LOGIC (RE-ADDED) ====================

def is_critical_emergency(speed, impact, temp, heart, smoke, thresholds):
    """Determines if a critical emergency (Crash AND Danger) is present."""
    
    # Condition 1: Crash Detection
    if not impact:
        return False, None, []

    crash_type = "High Speed Impact" if speed >= thresholds['accident_speed'] else "Low Speed Collision"

    # Condition 2: Danger Detection (Life-Threatening Risk)
    danger_reasons = []
    
    # High Heart Rate indicates severe stress/injury
    if heart >= thresholds['heart_max_critical']:
        danger_reasons.append(f"Critical High Heart Rate ({heart} bpm)")
    # Low Heart Rate indicates unconsciousness/shock
    if heart <= thresholds['heart_min_critical']:
        danger_reasons.append(f"Critical Low Heart Rate ({heart} bpm)")
    
    # Severe Smoke indicates fire/cabin hazard
    if smoke >= thresholds['smoke_critical']:
        danger_reasons.append(f"Critical Smoke Level ({smoke})")
        
    # Critical Engine Temperature (suggests fire risk, which is a life danger)
    if temp >= thresholds['temp_critical']:
        danger_reasons.append(f"Critical Engine Temperature ({temp}°C)")
        
    if danger_reasons:
        return True, crash_type, danger_reasons
    
    return False, crash_type, []

def get_monitoring_warnings(temp, heart, smoke, thresholds):
    """Generates non-critical warnings for display."""
    warnings = []
    
    if heart >= thresholds['heart_max_warning'] or heart <= thresholds['heart_min_warning']:
        warnings.append(f"Abnormal Heart Rate ({heart} bpm)")
    if temp >= thresholds['temp_warning'] and temp < thresholds['temp_critical']:
        warnings.append(f"High Engine Temp ({temp}°C)")
    if smoke >= thresholds['smoke_warning'] and smoke < thresholds['smoke_critical']:
        warnings.append(f"Elevated Smoke Level ({smoke})")
        
    return warnings

# ==================== SENSOR FUNCTIONS (UPDATED) ====================

def get_speed(route_data):
    """Generates speed with occasional harsh changes"""
    base_speed = route_data.previous_speed if route_data.previous_speed > 0 else 60
    
    if random.random() < 0.05: # Harsh brake/accel 
        if random.random() < 0.5:
            new_speed = max(0, base_speed + random.randint(15, 35)) # Accel
        else:
            new_speed = max(0, base_speed - random.randint(20, 40)) # Brake
    else:
        new_speed = base_speed + random.uniform(-5, 5)
        
    return int(max(0, min(120, new_speed)))

def get_impact():
    return random.random() < 0.08

def get_engine_temp():
    base = 70 + random.uniform(-5, 5)
    if random.random() < 0.05:
        base += random.uniform(25, 50)
    return round(base, 2)

def get_heart_rate():
    base = 80 + random.uniform(-15, 15)
    if random.random() < 0.05:
        base += random.uniform(40, 70)
    return round(base, 1)

def get_smoke_level():
    base = random.randint(50, 300)
    if random.random() < 0.03:
        base += random.randint(400, 700)
    return min(base, 1000)

def get_gps():
    lat = 15.0000 + random.uniform(-0.05, 0.05)
    lon = 75.0000 + random.uniform(-0.05, 0.05)
    return (round(lat, 5), round(lon, 5))

# ==================== ML INSIGHTS (MONITORING ONLY) (UPDATED) ====================

def get_ml_insights(speed, impact, temp, heart, smoke, accident_predictor, 
                    health_predictor, lstm_forecaster, drowsiness_detector, route_data):
    
    ml_insights = []
    
    # Random Forest Prediction
    accident_prob = accident_predictor.predict_accident_probability(
        speed, temp, heart, smoke, impact
    )
    
    # LSTM/RNN Prediction
    speed_history = [d['speed'] for d in st.session_state.sensor_data]
    lstm_risk, lstm_status = lstm_forecaster.predict_future_risk(speed_history)
    
    if lstm_risk > 0.4:
         ml_insights.append(f"🤖 LSTM Future Risk: {lstm_risk:.1%} ({lstm_status})")
    
    # Ensemble Logic (Conceptual Stub: combines RF and LSTM)
    ensemble_risk = (accident_prob * 0.7) + (lstm_risk * 0.3)
    
    if ensemble_risk > 0.75:
        ml_insights.append(f"🤖 ENSEMBLE High Risk Detected: {ensemble_risk:.1%}")
    elif ensemble_risk > 0.5:
        ml_insights.append(f"🤖 ENSEMBLE Elevated Risk: {ensemble_risk:.1%}")
    
    # Drowsiness Detection
    is_drowsy, drowsy_score = drowsiness_detector.check_drowsiness()
    if is_drowsy:
        ml_insights.append(f"🚨 CV: Driver Drowsiness Detected (Score: {drowsy_score:.2f})")
    
    # Health Trend (informational only)
    health_predictor.add_reading(heart)
    trend, value = health_predictor.detect_trend()
    
    if trend in ["RAPID_INCREASE", "RAPID_DECREASE", "HIGH_VARIABILITY"]:
        ml_insights.append(f"🤖 ML: Heart rate {trend.replace('_', ' ')}.")
        
    # XAI Explanation (only generated if risk is high)
    xai_reasoning = get_xai_explanation(speed, temp, heart, smoke, impact, ensemble_risk)
        
    return ml_insights, ensemble_risk, is_drowsy, xai_reasoning

# ==================== SESSION STATE (UPDATED) ====================

if 'emergency_alerts' not in st.session_state:
    st.session_state.emergency_alerts = []
if 'monitoring' not in st.session_state:
    st.session_state.monitoring = False
if 'sensor_data' not in st.session_state:
    st.session_state.sensor_data = []
if 'last_alert_time' not in st.session_state:
    st.session_state.last_alert_time = None
if 'vehicle_number' not in st.session_state:
    st.session_state.vehicle_number = "KA-01-AB-1234"
if 'driver_name' not in st.session_state:
    st.session_state.driver_name = "John Doe"
if 'medical_profile' not in st.session_state: # NEW: Medical Profile
    st.session_state.medical_profile = "O-Negative, Penicillin Allergy, Mild Hypertension"
if 'driver_phone' not in st.session_state:
    st.session_state.driver_phone = "+919876543210"
if 'emergency_contact1' not in st.session_state:
    st.session_state.emergency_contact1 = "+919876543211"
if 'emergency_contact2' not in st.session_state:
    st.session_state.emergency_contact2 = "+919876543212"
if 'accident_predictor' not in st.session_state:
    st.session_state.accident_predictor = AccidentPredictor()
if 'health_predictor' not in st.session_state:
    st.session_state.health_predictor = HealthPredictor()
if 'lstm_forecaster' not in st.session_state: # NEW: LSTM
    st.session_state.lstm_forecaster = LSTMForecaster()
if 'drowsiness_detector' not in st.session_state: # NEW: Drowsiness
    st.session_state.drowsiness_detector = DrowsinessDetector()
if 'route_data' not in st.session_state: # NEW: Route Data/Behavior
    st.session_state.route_data = RouteData()
if 'ml_predictions' not in st.session_state:
    st.session_state.ml_predictions = []
if 'dark_mode' not in st.session_state: # NEW: Dark Mode
    st.session_state.dark_mode = True
if 'test_emergency' not in st.session_state:
     st.session_state.test_emergency = False
if 'thresholds' not in st.session_state:
     st.session_state.thresholds = { # Set default thresholds here for consistency
        'accident_speed': 50, 'accident_speed_moderate': 30,
        'heart_min_critical': 40, 'heart_max_critical': 140,
        'heart_min_warning': 50, 'heart_max_warning': 120,
        'temp_warning': 90, 'temp_critical': 100,
        'smoke_warning': 600, 'smoke_critical': 700
    }

# ==================== EMERGENCY ALERT (UPDATED with XAI, Medical) ====================

def trigger_emergency_alert(crash_type, danger_reasons, gps, sensor_readings, 
                            vehicle_info, contact_info, ml_insights, xai_reasoning):
    """
    Sends emergency alerts ONLY when crash + danger detected
    """
    current_time = datetime.now()
    
    # Cooldown to prevent spam
    if st.session_state.last_alert_time:
        time_diff = (current_time - st.session_state.last_alert_time).total_seconds()
        if time_diff < 10:
            return False
    
    st.session_state.last_alert_time = current_time
    
    alert_entry = {
        'timestamp': current_time.strftime("%Y-%m-%d %H:%M:%S"),
        'severity': "CRITICAL",
        'crash_type': crash_type,
        'danger_reasons': danger_reasons,
        'vehicle': vehicle_info['number'],
        'driver': vehicle_info['name'],
        'driver_phone': contact_info['driver_phone'],
        'emergency_contact1': contact_info['contact1'],
        'emergency_contact2': contact_info['contact2'],
        'medical_profile': st.session_state.medical_profile, # NEW
        'speed': sensor_readings['speed'],
        'temp': sensor_readings['temp'],
        'heart': sensor_readings['heart'],
        'smoke': sensor_readings['smoke'],
        'impact': sensor_readings['impact'],
        'gps': f"{gps[0]}, {gps[1]}",
        'ml_insights': ml_insights,
        'xai_reasoning': xai_reasoning, # NEW
        'actions': "🚑 Ambulance, 🏥 Hospital, 🚓 Police Notified"
    }
    st.session_state.emergency_alerts.insert(0, alert_entry)
    
    # Voice Alert Stub
    st.session_state.voice_alert_triggered = True
    
    return True

# ==================== PAGE CONFIG & CUSTOM CSS ====================
st.set_page_config(
    page_title="ResQ-AI",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Function to apply the CSS based on the theme
def apply_custom_css(dark_mode):
    # Base CSS is the same as before
    css = """
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
    }
    .vehicle-info {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .ml-badge {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: bold;
        display: inline-block;
    }
    """
    
    # Dark Mode specific overrides
    if dark_mode:
        css += """
        /* Adjust Streamlit default colors for Dark Mode */
        .st-emotion-cache-f1g6ge { /* Main page background */
            background-color: #1a1a1a;
            color: #ffffff;
        }
        .st-emotion-cache-12fmw3r { /* Sidebar background */
            background-color: #2c2c2c;
            color: #ffffff;
        }
        h1, h2, h3, h4, .stMarkdown {
            color: #ffffff !important;
        }
        """
    
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ==================== MAIN APP (UPDATED) ====================

def main():
    
    # Apply dark mode setting immediately
    apply_custom_css(st.session_state.dark_mode)

    st.title("🚨 ResQ-AI - Accident Detection and Response System")
    st.markdown('<span class="ml-badge">ENHANCED WITH ENSEMBLE ML & XAI</span>', unsafe_allow_html=True)
    st.markdown("### AI monitors continuously | Alerts ONLY for crash + life-threatening danger")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Control Panel")
        
        # UI/UX: Dark Mode Toggle
        st.session_state.dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
        
        # Vehicle & Contact Information
        st.markdown("### 🚗 Vehicle & Driver Details")
        st.session_state.vehicle_number = st.text_input("Vehicle Number", value=st.session_state.vehicle_number)
        st.session_state.driver_name = st.text_input("Driver Name", value=st.session_state.driver_name)
        st.session_state.driver_phone = st.text_input("Driver Phone", value=st.session_state.driver_phone, placeholder="+919876543210")
        
        st.markdown("---")
        st.markdown("### 🩺 Medical Profile (NEW)")
        st.session_state.medical_profile = st.text_area("Medical Conditions / Allergies", value=st.session_state.medical_profile, height=70)

        st.markdown("---")
        st.markdown("### 📞 Emergency Contacts")
        st.session_state.emergency_contact1 = st.text_input("Emergency Contact 1", value=st.session_state.emergency_contact1, placeholder="+919876543211")
        st.session_state.emergency_contact2 = st.text_input("Emergency Contact 2", value=st.session_state.emergency_contact2, placeholder="+919876543212")
        
        st.markdown("---")
        
        if st.button("🟢 Start ML Monitoring" if not st.session_state.monitoring else "🔴 Stop Monitoring", use_container_width=True):
            st.session_state.monitoring = not st.session_state.monitoring
            st.rerun() # Use rerun to exit the while loop if needed
        
        st.markdown("---")
        
        # ML Model Status
        st.markdown("### 🤖 ML Models Status")
        st.success("✅ Random Forest (Ensemble)")
        st.success("✅ LSTM Forecaster: Active")
        st.success("✅ CV Drowsiness: Active")
        st.success("✅ Explainable AI: Active")
        
        if st.checkbox("Show RF Feature Importance"):
            importance = st.session_state.accident_predictor.get_feature_importance()
            st.bar_chart(importance)
        
        st.markdown("---")
        
        # Thresholds (Simplified for cleaner sidebar)
        st.markdown("### 🎚️ Detection Thresholds")
        if st.button("Show/Edit Thresholds"):
            st.session_state.show_thresholds = not st.session_state.get('show_thresholds', False)

        if st.session_state.get('show_thresholds', False):
             with st.expander("Edit Thresholds", expanded=True):
                st.session_state.thresholds['accident_speed'] = st.slider("Critical Speed (km/h)", 30, 100, st.session_state.thresholds['accident_speed'], 5)
                st.session_state.thresholds['heart_max_critical'] = st.slider("Critical High Heart (bpm)", 130, 160, st.session_state.thresholds['heart_max_critical'], 5)
                st.session_state.thresholds['temp_critical'] = st.slider("Critical Temp (°C)", 95, 120, st.session_state.thresholds['temp_critical'], 5)
                st.session_state.thresholds['smoke_critical'] = st.slider("Critical Smoke Level", 650, 900, st.session_state.thresholds['smoke_critical'], 50)
        
        st.markdown("---")
        
        st.subheader("🧪 Testing & Utilities")
        if st.button("⚠️ Simulate Crash + Danger", use_container_width=True):
            st.session_state.test_emergency = True
        
        if st.button("🗑️ Clear History & Models", use_container_width=True):
            # Re-initialize state to fully reset
            keys_to_reset = ['emergency_alerts', 'sensor_data', 'ml_predictions', 'route_data', 'last_alert_time']
            for key in keys_to_reset:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("History cleared!")
            st.rerun() 
        
    
    # Vehicle Info Banner
    st.markdown(f"""
        <div class="vehicle-info">
            🚗 {st.session_state.vehicle_number} | 👤 {st.session_state.driver_name} | 📱 {st.session_state.driver_phone} | 🩺 {st.session_state.medical_profile[:25]}...
        </div>
    """, unsafe_allow_html=True)
    
    # Main Layout Containers (for dynamic updates)
    metrics_placeholder = st.empty()
    ml_status_placeholder = st.empty()
    
    st.markdown("---")
    
    # UI/UX: Customizable Dashboard
    dashboard_layout = st.radio("Dashboard View", ["Real-time Monitoring", "Historical Analytics"], horizontal=True)
    
    if dashboard_layout == "Real-time Monitoring":
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📊 Sensor Time-Series & XAI")
            chart_placeholder = st.empty()
            warnings_placeholder = st.empty()
            xai_placeholder = st.empty() # NEW: Explainable AI
            
        with col2:
            st.subheader("🚨 Emergency Status & Behavior")
            emergency_status = st.empty()
            driver_behavior_placeholder = st.empty() # NEW: Driver Behavior
            st.markdown("---")
            st.subheader("📍 Location & Weather")
            gps_placeholder = st.empty()
            weather_placeholder = st.empty() # NEW: Weather
    
    else: # Historical Analytics Dashboard
        st.subheader("📈 Historical Analytics Dashboard")
        
        # UI/UX: Export Reports
        if st.session_state.emergency_alerts:
             alert_df = pd.DataFrame(st.session_state.emergency_alerts)
             st.download_button(
                 label="⬇️ Export Incident Reports (CSV)",
                 data=alert_df.to_csv(index=False),
                 file_name=f'ResQ-AI_Incidents_{datetime.now().strftime("%Y%m%d_%H%M")}.csv',
                 mime='text/csv',
                 key='export_csv_btn'
             )
        
        if len(st.session_state.sensor_data) > 1:
            historical_df = pd.DataFrame(st.session_state.sensor_data).set_index('time')
            
            st.markdown("#### Driver Performance Over Time")
            st.line_chart(historical_df[['speed', 'heart']], height=200)

            st.markdown("#### Environmental/Vehicle Trends")
            st.line_chart(historical_df[['temp', 'smoke']], height=200)

            # NOTE: Anomaly detector removed, so only use 'ml_predictions' if it exists and has accident_prob
            if st.session_state.ml_predictions:
                ml_df = pd.DataFrame(st.session_state.ml_predictions).set_index('time')
                if 'accident_prob' in ml_df.columns:
                    st.markdown("#### ML Risk Trend")
                    st.line_chart(ml_df['accident_prob'], height=200)
        else:
            st.info("No historical data yet. Start monitoring to generate analytics.")
            
        # Placeholders for Real-time view are hidden/unused in this view
        alerts_placeholder = st.empty() 

    st.markdown("---")
    st.subheader("🚑 Critical Emergency History")
    alerts_placeholder = st.empty() # Ensures this is available in both views

    # Contact Info for alert generation
    contact_info = {
        'driver_phone': st.session_state.driver_phone,
        'contact1': st.session_state.emergency_contact1,
        'contact2': st.session_state.emergency_contact2
    }
    
    # Monitoring Loop
    if st.session_state.monitoring:
        if st.session_state.get('voice_alert_triggered', False):
             st.info("🔊 **VOICE ALERT:** CRITICAL EMERGENCY. Contacting emergency services now!")
             del st.session_state.voice_alert_triggered
             
        while st.session_state.monitoring:
            
            # 1. Get all sensor and environmental data
            # Use the route_data object for better speed generation and driver behavior tracking
            speed = get_speed(st.session_state.route_data) 
            impact = get_impact()
            temp = get_engine_temp()
            heart = get_heart_rate()
            smoke = get_smoke_level()
            gps = get_gps()
            
            # Apply test emergency override
            if st.session_state.test_emergency:
                speed = 85
                impact = True
                heart = 150
                st.session_state.test_emergency = False
            
            # Update driver behavior metrics
            current_safety_score = st.session_state.route_data.update_behavior(speed)
            
            # Get environmental risk factors
            weather_conditions, weather_risk_factor = get_weather_data(gps)
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            sensor_readings = {'speed': speed, 'impact': impact, 'temp': temp, 'heart': heart, 'smoke': smoke}
            vehicle_info = {'number': st.session_state.vehicle_number, 'name': st.session_state.driver_name}
            
            # 2. Get ML insights (Ensemble risk, drowsiness, XAI) - Anomaly Detector is REMOVED
            ml_insights, ensemble_risk, is_drowsy, xai_reasoning = get_ml_insights(
                speed, impact, temp, heart, smoke,
                st.session_state.accident_predictor,
                st.session_state.health_predictor,
                st.session_state.lstm_forecaster,
                st.session_state.drowsiness_detector,
                st.session_state.route_data
            )

            # Store sensor data
            st.session_state.sensor_data.append({'time': timestamp, 'speed': speed, 'temp': temp, 'heart': heart, 'smoke': smoke})
            if len(st.session_state.sensor_data) > 50: st.session_state.sensor_data.pop(0)
            
            # Store ML predictions for analytics
            st.session_state.ml_predictions.append({'time': timestamp, 'accident_prob': ensemble_risk, 'drowsy': is_drowsy})
            if len(st.session_state.ml_predictions) > 50: st.session_state.ml_predictions.pop(0)


            # 3. Check for CRITICAL EMERGENCY (Crash AND Danger)
            is_emergency, crash_type, danger_reasons = is_critical_emergency(
                speed, impact, temp, heart, smoke, st.session_state.thresholds
            )
            warnings = get_monitoring_warnings(temp, heart, smoke, st.session_state.thresholds)
            
            # 4. Alert if needed (passes XAI reasoning)
            if is_emergency:
                trigger_emergency_alert(crash_type, danger_reasons, gps, sensor_readings, 
                                        vehicle_info, contact_info, ml_insights, xai_reasoning)
                
            # 5. Update UI (Only if Real-time Monitoring is selected)
            if dashboard_layout == "Real-time Monitoring":
                
                # --- Metrics ---
                with metrics_placeholder.container():
                    m1, m2, m3, m4, m5 = st.columns(5)
                    with m1: st.metric("Speed", f"{speed} km/h")
                    with m2: st.metric("Temperature", f"{temp}°C")
                    with m3: st.metric("Heart Rate", f"{heart} bpm")
                    with m4: st.metric("Smoke", f"{smoke}")
                    with m5: st.metric("Impact", "⚠️ YES" if impact else "✓ NO")
                
                # --- ML Status ---
                with ml_status_placeholder.container():
                    c1, c2, c3 = st.columns(3) # Only 3 columns now
                    with c1:
                        color = "🔴" if ensemble_risk > 0.75 else "🟡" if ensemble_risk > 0.5 else "🟢"
                        st.metric("🤖 Ensemble Risk", f"{color} {ensemble_risk:.1%}")
                    with c2:
                        st.metric("😴 Drowsiness", "🚨 HIGH" if is_drowsy else "✅ LOW")
                    with c3:
                        st.metric("📈 Health Trend", st.session_state.health_predictor.detect_trend()[0].replace("_", " "))
                        
                # --- Emergency Status (Right Column) ---
                with emergency_status.container():
                    if is_emergency:
                        st.error("### 🚨 CRITICAL EMERGENCY")
                        st.error(f"**⚠️ CRASH: {crash_type}**")
                        st.error(f"**❤️ DANGER:** {', '.join(danger_reasons)}")
                    else:
                        st.success("### ✅ System Safe")
                        st.info("No critical emergency detected.")

                # --- Driver Behavior ---
                with driver_behavior_placeholder.container():
                    st.markdown(f"**Route Safety Score:** {st.session_state.route_data.route_safety_score}/100")
                    st.markdown(f"**Driver Safety Score:** {current_safety_score}/100")
                    st.caption(f"Harsh Braking: {st.session_state.route_data.harsh_braking_count} | Harsh Accel: {st.session_state.route_data.harsh_accel_count}")

                # --- GPS & Weather ---
                with gps_placeholder.container():
                    st.code(f"Lat: {gps[0]}\nLon: {gps[1]}")
                with weather_placeholder.container():
                    st.metric("Current Weather", weather_conditions, delta=f"Risk: {weather_risk_factor:.1f}x")

                # --- Charts & Warnings ---
                with chart_placeholder.container():
                    if len(st.session_state.sensor_data) > 1:
                        df = pd.DataFrame(st.session_state.sensor_data)
                        st.line_chart(df.set_index('time')[['speed', 'temp', 'heart']], height=200)
                
                with warnings_placeholder.container():
                    if warnings:
                        st.warning("**⚠️ Abnormal Readings (Monitored):**\n" + "\n".join(f"- {w}" for w in warnings))
                    if ml_insights:
                         st.info("**🤖 ML Insights:**\n" + "\n".join(f"- {i}" for i in ml_insights))

                # --- XAI ---
                with xai_placeholder.container():
                    st.markdown("#### **Explainable AI (XAI) Reasoning:**")
                    if ensemble_risk > 0.5:
                        st.error(xai_reasoning)
                    else:
                        st.success(xai_reasoning)
                        
            # 6. Update Alert History (Runs regardless of dashboard view)
            with alerts_placeholder.container():
                if st.session_state.emergency_alerts:
                    st.markdown("**Critical Emergency Incidents:**")
                    for idx, alert in enumerate(st.session_state.emergency_alerts[:5]):
                        with st.expander(f"🔴 {alert['timestamp']} - {alert['vehicle']} - {alert['crash_type']}", expanded=(idx==0)):
                            st.markdown(f"""
                            **Crash Type:** {alert['crash_type']}  
                            **Danger Reasons:** {chr(10).join(f"- {reason}" for reason in alert['danger_reasons'])}
                            
                            ---
                            **Driver Medical Profile:** {alert['medical_profile']} (Priority Info for EMS)
                            **Emergency Contacts Notified:** {alert['emergency_contact1']} / {alert['emergency_contact2']}
                            
                            ---
                            **XAI Explanation:** **{alert['xai_reasoning']}**
                            **Sensor Snapshot:** Speed: {alert['speed']} km/h | Heart: {alert['heart']} bpm | Smoke: {alert['smoke']}
                            **Location:** {alert['gps']} [🗺️](https://www.google.com/maps?q={alert['gps']})
                            
                            **Actions Taken:** {alert['actions']}
                            """)
                else:
                    st.success("✅ No critical emergencies recorded")
            
            time.sleep(1.5)
            st.rerun() 
            
    else:
        # When monitoring is stopped, ensure placeholders show static info
        with metrics_placeholder.container():
            st.info("🔴 Monitoring stopped. Click 'Start ML Monitoring' to begin.")
        
        # Display static history when stopped
        with alerts_placeholder.container():
            if st.session_state.emergency_alerts:
                st.markdown("**Previous Critical Emergencies:**")
                for alert in st.session_state.emergency_alerts[:5]:
                     with st.expander(f"🔴 {alert['timestamp']} - {alert['vehicle']} - {alert['crash_type']}"):
                         st.markdown(f"""
                         **Crash Type:** {alert['crash_type']} 
                         **Danger Reasons:** {', '.join(alert['danger_reasons'])}
                         **Medical:** {alert['medical_profile']}
                         **XAI:** **{alert['xai_reasoning']}**
                         """)
            else:
                 st.success("✅ No critical emergencies recorded")

if __name__ == '__main__':
    main()