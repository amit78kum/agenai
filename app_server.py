"""
App Server - Backend API for PySR Symbolic Regression Platform
Handles user management, job lifecycle, and database operations
"""
import os
import uuid
import hashlib
import jwt
from datetime import datetime, timedelta
from typing import List, Optional
from pathlib import Path
import json
import requests
import aiofiles
import asyncio
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text, Float, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from sqlalchemy.dialects.postgresql import UUID
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:amit1199@localhost:5432/postgres")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your-super-secret-jwt-key-change-this-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24

# MCP Server configuration  
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001")

# File storage configuration
UPLOAD_DIRECTORY = Path("uploads")
UPLOAD_DIRECTORY.mkdir(exist_ok=True)

# Create FastAPI app
app = FastAPI(title="PySR App Server", version="1.0.0", description="Backend API for PySR Platform")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class User(Base):
    __tablename__ = "users"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    jobs = relationship("Job", back_populates="user")

class Job(Base):
    __tablename__ = "jobs"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text)
    status = Column(String, default="pending")  # pending, running, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    config = Column(Text)  # JSON configuration
    file_path = Column(String)
    
    user = relationship("User", back_populates="jobs")
    runs = relationship("JobRun", back_populates="job")
    files = relationship("FileStorage", back_populates="job")

class JobRun(Base):
    __tablename__ = "job_runs"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False)
    #run_id = Column(String, nullable=False)
    #run_id = Column(String, unique=True, nullable=False)
    status = Column(String, default="running")
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    results = Column(Text)  # JSON results from MCP server
    error_message = Column(Text, nullable=True)
    processing_time = Column(Float, nullable=True)
    
    job = relationship("Job", back_populates="runs")

class FileStorage(Base):
    __tablename__ = "file_storage"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False)
    filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    file_size = Column(Integer)
    content_type = Column(String)
    upload_date = Column(DateTime, default=datetime.utcnow)
    
    job = relationship("Job", back_populates="files")

# Create tables
Base.metadata.create_all(bind=engine)

# Pydantic Models
class UserCreate(BaseModel):
    username: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    created_at: datetime
    is_active: bool
    
    class Config:
        from_attributes = True

class JobCreate(BaseModel):
    name: str
    description: Optional[str] = None
    config: dict = {}

class JobUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    config: Optional[dict] = None

class JobResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    status: str
    created_at: datetime
    completed_at: Optional[datetime]
    config: dict
    
    class Config:
        from_attributes = True

class JobRunResponse(BaseModel):
    id: str
    job_id: str
    run_id: str
    status: str
    started_at: datetime
    completed_at: Optional[datetime]
    results: Optional[dict]
    error_message: Optional[str]
    processing_time: Optional[float]
    
    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str
    expires_at: datetime

# Dependencies
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

security = HTTPBearer()

def hash_password(password: str) -> str:
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against hash"""
    return hashlib.sha256(password.encode()).hexdigest() == password_hash

def create_access_token(user_id: str, username: str) -> dict:
    """Create JWT access token"""
    expire = datetime.utcnow() + timedelta(hours=JWT_EXPIRATION_HOURS)
    payload = {
        "user_id": user_id,
        "username": username,
        "exp": expire
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expire
    }

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    """Verify JWT token and return user info"""
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

def get_current_user(payload: dict = Depends(verify_token), db: Session = Depends(get_db)) -> User:
    """Get current user from token"""
    user = db.query(User).filter(User.id == payload["user_id"]).first()
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")
    return user

# API Endpoints

# Authentication
@app.post("/auth/register", response_model=UserResponse)
async def register(user_data: UserCreate, db: Session = Depends(get_db)):
    """Register a new user"""
    # Check if user already exists
    existing_user = db.query(User).filter(
        (User.username == user_data.username) | (User.email == user_data.email)
    ).first()
    
    if existing_user:
        raise HTTPException(status_code=400, detail="User already exists")
    
    # Create new user
    password_hash = hash_password(user_data.password)
    user = User(
        username=user_data.username,
        email=user_data.email,
        password_hash=password_hash
    )
    
    db.add(user)
    db.commit()
    db.refresh(user)
    
    logger.info(f"New user registered: {user.username}")
    return UserResponse(
        id=str(user.id),
        username=user.username,
        email=user.email,
        created_at=user.created_at,
        is_active=user.is_active
    )

@app.post("/auth/login", response_model=Token)
async def login(user_data: UserLogin, db: Session = Depends(get_db)):
    """Authenticate user and return token"""
    user = db.query(User).filter(User.username == user_data.username).first()
    
    if not user or not verify_password(user_data.password, user.password_hash):
        raise HTTPException(status_code=400, detail="Invalid credentials")
    
    if not user.is_active:
        raise HTTPException(status_code=400, detail="User account is inactive")
    
    token_data = create_access_token(str(user.id), user.username)
    logger.info(f"User logged in: {user.username}")
    return Token(**token_data)

@app.get("/auth/me", response_model=UserResponse)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user information"""
    return UserResponse(
        id=str(current_user.id),
        username=current_user.username,
        email=current_user.email,
        created_at=current_user.created_at,
        is_active=current_user.is_active
    )

# Jobs Management
@app.get("/jobs/user/{user_id}", response_model=List[JobResponse])
async def list_jobs_by_user(
    user_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """List all jobs for a user"""
    # Ensure user can only access their own jobs
    if str(current_user.id) != user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    
    jobs = db.query(Job).filter(Job.user_id == user_id).order_by(Job.created_at.desc()).all()
    
    return [
        JobResponse(
            id=str(job.id),
            name=job.name,
            description=job.description,
            status=job.status,
            created_at=job.created_at,
            completed_at=job.completed_at,
            config=json.loads(job.config) if job.config else {}
        )
        for job in jobs
    ]

@app.post("/jobs/create", response_model=JobResponse)
async def create_job(
    job_data: JobCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new job"""
    job = Job(
        user_id=current_user.id,
        name=job_data.name,
        description=job_data.description,
        config=json.dumps(job_data.config)
    )
    
    db.add(job)
    db.commit()
    db.refresh(job)
    
    logger.info(f"Job created: {job.name} by {current_user.username}")
    return JobResponse(
        id=str(job.id),
        name=job.name,
        description=job.description,
        status=job.status,
        created_at=job.created_at,
        completed_at=job.completed_at,
        config=json.loads(job.config) if job.config else {}
    )

@app.put("/jobs/{job_id}", response_model=JobResponse)
async def update_job(
    job_id: str,
    job_update: JobUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Update a job"""
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job_update.name is not None:
        job.name = job_update.name
    if job_update.description is not None:
        job.description = job_update.description
    if job_update.config is not None:
        job.config = json.dumps(job_update.config)
    
    db.commit()
    db.refresh(job)
    
    return JobResponse(
        id=str(job.id),
        name=job.name,
        description=job.description,
        status=job.status,
        created_at=job.created_at,
        completed_at=job.completed_at,
        config=json.loads(job.config) if job.config else {}
    )

@app.delete("/jobs/{job_id}")
async def delete_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Delete a job"""
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Delete associated files
    files = db.query(FileStorage).filter(FileStorage.job_id == job_id).all()
    for file_record in files:
        try:
            os.remove(file_record.file_path)
        except FileNotFoundError:
            pass
        db.delete(file_record)
    
    # Delete job runs
    runs = db.query(JobRun).filter(JobRun.job_id == job_id).all()
    for run in runs:
        db.delete(run)
    
    # Delete job
    db.delete(job)
    db.commit()
    
    logger.info(f"Job deleted: {job.name} by {current_user.username}")
    return {"message": "Job deleted successfully"}

@app.get("/jobs/{job_id}/status")
async def get_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get job status"""
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Get latest run
    latest_run = db.query(JobRun).filter(JobRun.job_id == job_id).order_by(JobRun.started_at.desc()).first()
    
    return {
        "job_id": str(job.id),
        "status": job.status,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
        "latest_run": {
            "run_id": latest_run.run_id,
            "status": latest_run.status,
            "started_at": latest_run.started_at,
            "completed_at": latest_run.completed_at,
            "processing_time": latest_run.processing_time
        } if latest_run else None
    }

@app.post("/upload/{job_id}")
async def upload_file(
    job_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Upload file for a job"""
    # Verify job ownership
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Create user directory
    user_dir = UPLOAD_DIRECTORY / str(current_user.id) / job_id
    user_dir.mkdir(parents=True, exist_ok=True)
    
    # Save file
    file_path = user_dir / file.filename
    async with aiofiles.open(file_path, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    # Store file metadata
    file_record = FileStorage(
        job_id=job.id,
        filename=file.filename,
        file_path=str(file_path),
        file_size=len(content),
        content_type=file.content_type
    )
    
    db.add(file_record)
    job.file_path = str(file_path)
    db.commit()
    
    logger.info(f"File uploaded: {file.filename} for job {job.name}")
    return {
        "message": "File uploaded successfully",
        "filename": file.filename,
        "file_size": len(content),
        "job_id": job_id
    }

@app.post("/jobs/{job_id}/submit")
async def submit_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Submit job for processing to MCP server"""
    # Verify job ownership
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if not job.file_path:
        raise HTTPException(status_code=400, detail="No file uploaded for this job")
    
    # Create job run record
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    job_run = JobRun(
        job_id=job.id,
        run_id=run_id,
        status="running"
    )
    
    db.add(job_run)
    job.status = "running"
    db.commit()
    db.refresh(job_run)
    
    # Submit to MCP server asynchronously
    asyncio.create_task(process_job_async(str(job.id), run_id, job.file_path, job.config or "{}"))
    
    logger.info(f"Job submitted: {job.name} (run: {run_id})")
    return {
        "message": "Job submitted for processing",
        "job_id": job_id,
        "run_id": run_id,
        "status": "running"
    }

async def process_job_async(job_id: str, run_id: str, file_path: str, config: str):
    """Process job asynchronously with MCP server"""
    db = SessionLocal()
    
    try:
        # Get job run
        job_run = db.query(JobRun).filter(JobRun.run_id == run_id).first()
        if not job_run:
            logger.error(f"Job run not found: {run_id}")
            return
        
        # Prepare request to MCP server
        config_dict = json.loads(config) if config else {}
        config_dict.update({
            "job_id": job_id,
            "run_id": run_id,
            "user_id": str(job_run.job.user_id)
        })
        
        # Send file to MCP server
        with open(file_path, 'rb') as f:
            files = {'file': (os.path.basename(file_path), f, 'application/octet-stream')}
            data = {'config': json.dumps(config_dict)}
            
            response = requests.post(
                f"{MCP_SERVER_URL}/process_symbolic_regression",
                files=files,
                data=data,
                timeout=3600  # 1 hour timeout
            )
        
        if response.status_code == 200:
            results = response.json()
            
            # Update job run with results
            job_run.status = "completed"
            job_run.completed_at = datetime.utcnow()
            job_run.results = json.dumps(results)
            job_run.processing_time = results.get('processing_time', 0)
            
            # Update job status
            job_run.job.status = "completed"
            job_run.job.completed_at = datetime.utcnow()
            
            logger.info(f"Job completed successfully: {job_id}")
        else:
            raise Exception(f"MCP server error: {response.text}")
            
    except Exception as e:
        logger.error(f"Error processing job {job_id}: {str(e)}")
        
        # Update job run with error
        if job_run:
            job_run.status = "failed"
            job_run.completed_at = datetime.utcnow()
            job_run.error_message = str(e)
            job_run.job.status = "failed"
    
    finally:
        db.commit()
        db.close()

@app.get("/jobs/{job_id}/runs/{run_id}", response_model=JobRunResponse)
async def get_job_run(
    job_id: str,
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get specific job run details"""
    # Verify job ownership
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job_run = db.query(JobRun).filter(JobRun.job_id == job_id, JobRun.run_id == run_id).first()
    if not job_run:
        raise HTTPException(status_code=404, detail="Job run not found")
    
    return JobRunResponse(
        id=str(job_run.id),
        job_id=str(job_run.job_id),
        run_id=job_run.run_id,
        status=job_run.status,
        started_at=job_run.started_at,
        completed_at=job_run.completed_at,
        results=json.loads(job_run.results) if job_run.results else None,
        error_message=job_run.error_message,
        processing_time=job_run.processing_time
    )

@app.get("/jobs/{job_id}/results")
async def get_job_results(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get job results from latest completed run"""
    # Verify job ownership
    job = db.query(Job).filter(Job.id == job_id, Job.user_id == current_user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Get latest completed run
    job_run = db.query(JobRun).filter(
        JobRun.job_id == job_id,
        JobRun.status == "completed"
    ).order_by(JobRun.completed_at.desc()).first()
    
    if not job_run or not job_run.results:
        raise HTTPException(status_code=404, detail="No completed results found")
    
    return json.loads(job_run.results)

# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "mcp_server_url": MCP_SERVER_URL
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "PySR App Server",
        "version": "1.0.0",
        "description": "Backend API for PySR Symbolic Regression Platform",
        "features": [
            "User Authentication",
            "Job Management",
            "File Upload/Storage", 
            "MCP Server Integration",
            "Results Management"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)