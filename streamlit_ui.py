"""
PySR Symbolic Regression Platform - Simple Streamlit Frontend
Simplified version for better web browser compatibility
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
from datetime import datetime
import time
from io import BytesIO

# Page configuration
st.set_page_config(
    page_title="PySR Platform",
    page_icon="🧮",
    layout="wide"
)

# Simple CSS styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .sub-title {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    
    .equation-box {
        background-color: #fff3cd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    
    .status-completed { color: #28a745; }
    .status-running { color: #ffc107; }
    .status-failed { color: #dc3545; }
    .status-pending { color: #6c757d; }
</style>
""", unsafe_allow_html=True)

# Configuration
API_BASE_URL = "http://localhost:8000"

# Session state initialization
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'token' not in st.session_state:
    st.session_state.token = None
if 'user_info' not in st.session_state:
    st.session_state.user_info = None

class APIClient:
    """Simple API client for backend communication"""
    
    @staticmethod
    def get_headers():
        if st.session_state.token:
            return {"Authorization": f"Bearer {st.session_state.token}"}
        return {}
    
    @staticmethod
    def login(username: str, password: str):
        try:
            response = requests.post(
                f"{API_BASE_URL}/auth/login",
                json={"username": username, "password": password},
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def register(username: str, email: str, password: str):
        try:
            response = requests.post(
                f"{API_BASE_URL}/auth/register",
                json={"username": username, "email": email, "password": password},
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def get_user_jobs(user_id: str):
        try:
            response = requests.get(
                f"{API_BASE_URL}/jobs/user/{user_id}",
                headers=APIClient.get_headers(),
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def create_job(name: str, description: str, config: dict):
        try:
            response = requests.post(
                f"{API_BASE_URL}/jobs/create",
                json={"name": name, "description": description, "config": config},
                headers=APIClient.get_headers(),
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def upload_file(job_id: str, file_data: bytes, filename: str):
        try:
            files = {"file": (filename, BytesIO(file_data), "application/octet-stream")}
            response = requests.post(
                f"{API_BASE_URL}/upload/{job_id}",
                files=files,
                headers=APIClient.get_headers(),
                timeout=30
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def submit_job(job_id: str):
        try:
            response = requests.post(
                f"{API_BASE_URL}/jobs/{job_id}/submit",
                headers=APIClient.get_headers(),
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def get_job_results(job_id: str):
        try:
            response = requests.get(
                f"{API_BASE_URL}/jobs/{job_id}/results",
                headers=APIClient.get_headers(),
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None
    
    @staticmethod
    def delete_job(job_id: str):
        try:
            response = requests.delete(
                f"{API_BASE_URL}/jobs/{job_id}",
                headers=APIClient.get_headers(),
                timeout=10
            )
            return response
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
            return None

def show_login_page():
    """Display login/register page"""
    st.markdown('<h1 class="main-title">🧮 PySR Symbolic Regression Platform</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Discover mathematical equations from your data using symbolic regression</p>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
    
    with tab1:
        st.subheader("Welcome Back!")
        
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        
        if st.button("Login", type="primary", use_container_width=True):
            if username and password:
                with st.spinner("Authenticating..."):
                    response = APIClient.login(username, password)
                    
                    if response and response.status_code == 200:
                        token_data = response.json()
                        st.session_state.token = token_data["access_token"]
                        st.session_state.authenticated = True
                        
                        # Get user info
                        try:
                            user_response = requests.get(
                                f"{API_BASE_URL}/auth/me",
                                headers=APIClient.get_headers(),
                                timeout=10
                            )
                            
                            if user_response.status_code == 200:
                                st.session_state.user_info = user_response.json()
                                st.success("✅ Login successful!")
                                st.rerun()
                            else:
                                st.error("Failed to get user information")
                        except Exception as e:
                            st.error(f"Error getting user info: {e}")
                    else:
                        st.error("❌ Invalid credentials")
            else:
                st.warning("Please fill in all fields")
    
    with tab2:
        st.subheader("Create New Account")
        
        reg_username = st.text_input("Username", key="reg_username")
        reg_email = st.text_input("Email", key="reg_email")
        reg_password = st.text_input("Password", type="password", key="reg_password")
        reg_confirm_password = st.text_input("Confirm Password", type="password", key="reg_confirm")
        
        if st.button("Register", type="primary", use_container_width=True):
            if reg_username and reg_email and reg_password and reg_confirm_password:
                if reg_password == reg_confirm_password:
                    with st.spinner("Creating account..."):
                        response = APIClient.register(reg_username, reg_email, reg_password)
                        
                        if response and response.status_code == 200:
                            st.success("✅ Account created successfully! Please login.")
                        else:
                            error_msg = response.text if response else "Unknown error"
                            st.error(f"❌ Registration failed: {error_msg}")
                else:
                    st.error("Passwords do not match")
            else:
                st.warning("Please fill in all fields")

def show_dashboard():
    """Display main dashboard"""
    user_name = st.session_state.user_info.get("username", "User")
    st.markdown(f'<h1 class="main-title">Welcome, {user_name}! 🎉</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Choose a page:",
            ["📊 Dashboard", "🚀 New Job", "📈 Results Viewer", "⚙️ Settings"]
        )
        
        st.markdown("---")
        if st.button("🚪 Logout"):
            for key in ['authenticated', 'token', 'user_info']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
    
    # Display selected page
    if page == "📊 Dashboard":
        show_jobs_dashboard()
    elif page == "🚀 New Job":
        show_new_job_page()
    elif page == "📈 Results Viewer":
        show_results_viewer()
    elif page == "⚙️ Settings":
        show_settings_page()

def show_jobs_dashboard():
    """Display jobs dashboard"""
    st.header("📊 Your Symbolic Regression Jobs")
    
    user_id = st.session_state.user_info["id"]
    response = APIClient.get_user_jobs(user_id)
    
    if response and response.status_code == 200:
        jobs = response.json()
        
        if jobs:
            # Job statistics
            total_jobs = len(jobs)
            completed_jobs = len([j for j in jobs if j["status"] == "completed"])
            running_jobs = len([j for j in jobs if j["status"] == "running"])
            failed_jobs = len([j for j in jobs if j["status"] == "failed"])
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-box">
                    <h3>📊 Total Jobs</h3>
                    <h2>{total_jobs}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="success-box">
                    <h3>✅ Completed</h3>
                    <h2>{completed_jobs}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-box">
                    <h3>⏳ Running</h3>
                    <h2>{running_jobs}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-box">
                    <h3>❌ Failed</h3>
                    <h2>{failed_jobs}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Jobs list
            st.subheader("Recent Jobs")
            
            for i, job in enumerate(jobs[:10]):
                with st.expander(f"📋 {job['name']} - {job['status'].upper()}", expanded=False):
                    col1, col2, col3 = st.columns([3, 2, 1])
                    
                    with col1:
                        st.write(f"**Description:** {job.get('description', 'No description')}")
                        st.write(f"**Created:** {job['created_at'][:19]}")
                        if job.get('completed_at'):
                            st.write(f"**Completed:** {job['completed_at'][:19]}")
                    
                    with col2:
                        status = job['status']
                        status_icons = {
                            "completed": "🟢",
                            "running": "🟡", 
                            "failed": "🔴",
                            "pending": "⚪"
                        }
                        st.write(f"**Status:** {status_icons.get(status, '⚪')} {status.title()}")
                    
                    with col3:
                        if job["status"] == "completed":
                            if st.button("📊 View Results", key=f"view_{i}"):
                                st.session_state.selected_job_id = job['id']
                                st.session_state.selected_job = job
                                st.success("Job selected! Go to Results Viewer to see details.")
                        
                        if st.button("🗑️ Delete", key=f"delete_{i}"):
                            with st.spinner("Deleting job..."):
                                delete_response = APIClient.delete_job(job['id'])
                                if delete_response and delete_response.status_code == 200:
                                    st.success("Job deleted successfully!")
                                    st.rerun()
                                else:
                                    st.error("Failed to delete job")
        else:
            st.info("🎯 No jobs found. Create your first symbolic regression job!")
            if st.button("🚀 Create New Job", use_container_width=True):
                st.info("Go to 'New Job' tab to create your first job!")
    else:
        st.error("Failed to fetch jobs. Please check if the backend server is running.")

def show_new_job_page():
    """Display new job creation page"""
    st.header("🚀 Create New Symbolic Regression Job")
    
    with st.form("new_job_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Job Details")
            job_name = st.text_input("Job Name", placeholder="My Analysis")
            job_description = st.text_area("Description", placeholder="Describe your goals...")
            
            # File upload
            uploaded_file = st.file_uploader(
                "Upload Dataset",
                type=["csv", "xlsx"],
                help="Upload CSV or Excel file"
            )
            
            if uploaded_file:
                try:
                    if uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(uploaded_file)
                    else:
                        df = pd.read_excel(uploaded_file)
                    
                    st.write("**Data Preview:**")
                    st.dataframe(df.head(), use_container_width=True)
                    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
                except Exception as e:
                    st.error(f"Error reading file: {e}")
                    df = None
            else:
                df = None
        
        with col2:
            st.subheader("⚙️ Configuration")
            
            if df is not None:
                target_column = st.selectbox(
                    "Target Column (what to predict)",
                    options=df.columns.tolist(),
                    index=len(df.columns)-1
                )
            else:
                target_column = st.text_input("Target Column", value="target")
            
            st.write("**Basic Parameters:**")
            niterations = st.slider("Training Iterations", 10, 100, 40)
            maxsize = st.slider("Max Equation Complexity", 10, 50, 20)
            populations = st.slider("Population Size", 5, 30, 15)
            
            st.write("**Data Split:**")
            test_size = st.slider("Test Size Ratio", 0.1, 0.4, 0.2)
            
            st.write("**Mathematical Operators:**")
            binary_ops = st.multiselect(
                "Binary Operators",
                options=["+", "-", "*", "/"],
                default=["+", "-", "*", "/"]
            )
            
            unary_ops = st.multiselect(
                "Unary Operators", 
                options=["cos", "sin", "exp", "log", "sqrt"],
                default=["cos", "sin", "exp"]
            )
            
            # Advanced options
            with st.expander("Advanced Options"):
                feature_selection_k = st.number_input("Feature Selection (0 = all features)", min_value=0, value=0)
                denoise = st.checkbox("Enable Data Denoising", value=False)
        
        # Submit button
        submitted = st.form_submit_button("🚀 Create & Submit Job", type="primary", use_container_width=True)
        
        if submitted:
            if job_name and uploaded_file and df is not None:
                with st.spinner("Creating and submitting job..."):
                    # Create configuration
                    config = {
                        "target_column": target_column,
                        "niterations": niterations,
                        "maxsize": maxsize,
                        "populations": populations,
                        "test_size": test_size,
                        "binary_operators": binary_ops,
                        "unary_operators": unary_ops,
                        "denoise": denoise
                    }
                    
                    if feature_selection_k > 0:
                        config["feature_selection_k"] = feature_selection_k
                    
                    # Create job
                    job_response = APIClient.create_job(job_name, job_description, config)
                    
                    if job_response and job_response.status_code == 200:
                        job_data = job_response.json()
                        job_id = job_data["id"]
                        
                        # Upload file
                        file_bytes = uploaded_file.getvalue()
                        upload_response = APIClient.upload_file(job_id, file_bytes, uploaded_file.name)
                        
                        if upload_response and upload_response.status_code == 200:
                            # Submit job
                            submit_response = APIClient.submit_job(job_id)
                            
                            if submit_response and submit_response.status_code == 200:
                                st.markdown(f"""
                                <div class="success-box">
                                    <h3>🎉 Job Submitted Successfully!</h3>
                                    <p><strong>Job ID:</strong> {job_id}</p>
                                    <p><strong>Status:</strong> Processing</p>
                                    <p>Your analysis is now running. Check the Dashboard for progress.</p>
                                </div>
                                """, unsafe_allow_html=True)
                                st.balloons()
                            else:
                                st.error("Failed to submit job for processing")
                        else:
                            st.error("Failed to upload file")
                    else:
                        error_msg = job_response.text if job_response else "Connection error"
                        st.error(f"Failed to create job: {error_msg}")
            else:
                st.warning("Please provide job name and upload a valid file")

def show_results_viewer():
    """Display results viewer"""
    st.header("📈 Results Viewer")
    
    # Check if a job was selected from dashboard
    if 'selected_job_id' in st.session_state:
        job_id = st.session_state.selected_job_id
        selected_job = st.session_state.get('selected_job', {})
        
        st.info(f"Showing results for: {selected_job.get('name', 'Selected Job')}")
        
        # Get results
        with st.spinner("Loading results..."):
            results_response = APIClient.get_job_results(job_id)
            
            if results_response and results_response.status_code == 200:
                results = results_response.json()
                
                # Best equation display
                st.markdown(f"""
                <div class="equation-box">
                    <h2>🏆 Best Equation Found</h2>
                    <h3 style="font-family: monospace; font-size: 1.4em;">
                        {results['best_equation']}
                    </h3>
                    <p><strong>Score:</strong> {results['best_score']:.6f} | 
                       <strong>Complexity:</strong> {results['best_complexity']} | 
                       <strong>Time:</strong> {results['processing_time']:.2f}s</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Performance metrics
                st.subheader("📊 Performance Metrics")
                
                if 'model_metrics' in results:
                    metrics = results['model_metrics']
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("R² Score", f"{metrics.get('r2', 0):.4f}")
                    with col2:
                        st.metric("RMSE", f"{metrics.get('rmse', 0):.4f}")
                    with col3:
                        st.metric("MAE", f"{metrics.get('mae', 0):.4f}")
                    with col4:
                        st.metric("Equations Found", metrics.get('total_equations_found', 0))
                
                # Equation formats
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🔤 Equation Formats")
                    
                    if results.get('best_equation_sympy'):
                        with st.expander("SymPy Format"):
                            st.code(results['best_equation_sympy'])
                    
                    if results.get('best_equation_latex'):
                        with st.expander("LaTeX Format"):
                            try:
                                st.latex(results['best_equation_latex'])
                            except:
                                st.code(results['best_equation_latex'])
                
                with col2:
                    st.subheader("📋 All Equations")
                    
                    if 'all_equations' in results and results['all_equations']:
                        equations_df = pd.DataFrame(results['all_equations'])
                        equations_df = equations_df.sort_values('loss')
                        
                        st.dataframe(equations_df, use_container_width=True)
                        
                        # Simple plot
                        if len(equations_df) > 1:
                            fig = px.scatter(
                                equations_df,
                                x="complexity",
                                y="loss",
                                title="Complexity vs Loss",
                                hover_data=["equation"]
                            )
                            st.plotly_chart(fig, use_container_width=True)
                
                # Feature importance
                if results.get('feature_importance'):
                    st.subheader("🎯 Feature Importance")
                    feature_df = pd.DataFrame([
                        {"Feature": k, "Importance": v} 
                        for k, v in results['feature_importance'].items()
                    ])
                    
                    fig = px.bar(feature_df, x="Feature", y="Importance", title="Feature Importance")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Download options
                st.subheader("💾 Download Results")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    results_json = json.dumps(results, indent=2)
                    st.download_button(
                        "📄 Download JSON",
                        data=results_json,
                        file_name=f"results_{job_id}.json",
                        mime="application/json"
                    )
                
                with col2:
                    if 'all_equations' in results and results['all_equations']:
                        equations_df = pd.DataFrame(results['all_equations'])
                        csv_data = equations_df.to_csv(index=False)
                        st.download_button(
                            "📊 Download CSV",
                            data=csv_data,
                            file_name=f"equations_{job_id}.csv",
                            mime="text/csv"
                        )
                
                with col3:
                    # Simple report
                    report = f"""# PySR Analysis Report

Job: {selected_job.get('name', 'Unknown')}
Created: {selected_job.get('created_at', 'Unknown')}

## Best Equation
{results['best_equation']}

## Metrics
- R² Score: {metrics.get('r2', 0):.4f}
- RMSE: {metrics.get('rmse', 0):.4f}
- Processing Time: {results['processing_time']:.2f}s
"""
                    
                    st.download_button(
                        "📋 Download Report",
                        data=report,
                        file_name=f"report_{job_id}.md",
                        mime="text/markdown"
                    )
                
            else:
                st.error("Failed to fetch results or no results available")
    else:
        st.info("👆 Select a completed job from the Dashboard to view results here")
        
        # Alternative: Show list of completed jobs
        user_id = st.session_state.user_info["id"]
        response = APIClient.get_user_jobs(user_id)
        
        if response and response.status_code == 200:
            jobs = response.json()
            completed_jobs = [j for j in jobs if j["status"] == "completed"]
            
            if completed_jobs:
                st.subheader("Or select a job here:")
                for i, job in enumerate(completed_jobs):
                    if st.button(f"📊 {job['name']} - {job['created_at'][:10]}", key=f"select_{i}"):
                        st.session_state.selected_job_id = job['id']
                        st.session_state.selected_job = job
                        st.rerun()

def show_settings_page():
    """Display settings page"""
    st.header("⚙️ Settings")
    
    user_info = st.session_state.user_info
    
    # User info
    st.subheader("👤 User Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.text_input("Username", value=user_info.get("username", ""), disabled=True)
        st.text_input("Email", value=user_info.get("email", ""), disabled=True)
    
    with col2:
        st.text_input("User ID", value=user_info.get("id", ""), disabled=True)
        created_at = user_info.get("created_at", "")[:10] if user_info.get("created_at") else ""
        st.text_input("Account Created", value=created_at, disabled=True)
    
    st.markdown("---")
    
    # API info
    st.subheader("🔧 API Configuration")
    st.text_input("API Base URL", value=API_BASE_URL, disabled=True)
    st.info("Contact administrator to change API settings.")
    
    st.markdown("---")
    
    # Simple preferences
    st.subheader("🎨 Preferences")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.selectbox("Chart Theme", ["plotly", "plotly_white", "plotly_dark"])
        st.checkbox("Auto-refresh enabled", value=True)
    
    with col2:
        st.slider("Results per page", 5, 50, 10)
        st.checkbox("Show advanced options", value=False)

def main():
    """Main application"""
    # Check backend connection
    if not st.session_state.get('connection_checked'):
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                st.session_state.connection_checked = True
            else:
                st.error("⚠️ Backend server is not responding. Please start the backend server.")
                st.stop()
        except Exception as e:
            st.error(f"⚠️ Cannot connect to backend server: {e}")
            st.info("Please make sure the backend server is running at http://localhost:8000")
            st.stop()
    
    # Main app logic
    if not st.session_state.authenticated:
        show_login_page()
    else:
        show_dashboard()

if __name__ == "__main__":
    main()