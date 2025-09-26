"""
PySR MCP Server - Symbolic Regression with 8 Integrated Tools
Single endpoint for complete symbolic regression pipeline
"""
import asyncio
import logging
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import traceback

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from pysr import PySRRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import sympy as sp
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PySR MCP Server", version="1.0.0")

class JobConfig(BaseModel):
    """Configuration for symbolic regression job"""
    job_id: str
    run_id: str
    user_id: str
    niterations: int = 40
    maxsize: int = 20
    populations: int = 15
    binary_operators: List[str] = ["+", "-", "*", "/"]
    unary_operators: List[str] = ["cos", "sin", "exp", "log", "sqrt"]
    complexity_of_operators: Optional[Dict[str, int]] = None
    use_frequency: bool = True
    target_column: str = "target"
    feature_selection_k: Optional[int] = None
    test_size: float = 0.2
    denoise: bool = False
    random_state: int = 42

class PySRResults(BaseModel):
    """Results from symbolic regression analysis"""
    job_id: str
    run_id: str
    status: str
    best_equation: str
    best_equation_sympy: str
    best_equation_latex: str
    best_score: float
    best_complexity: int
    all_equations: List[Dict[str, Any]]
    feature_importance: Dict[str, float]
    model_metrics: Dict[str, float]
    processing_time: float
    error_message: Optional[str] = None

class PySRToolkit:
    """
    8 Integrated PySR Tools:
    1. Training Engine
    2. Best Equation Finder  
    3. Equation Evaluator
    4. Model Complexity Analyzer
    5. Feature Selector
    6. Data Preprocessor
    7. Model Validator
    8. Equation Formatter
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.model = None
        
    def tool_1_training_engine(self, X: np.ndarray, y: np.ndarray, config: JobConfig) -> PySRRegressor:
        """Tool 1: Advanced PySR Training Engine"""
        logger.info(f"Tool 1: Starting training engine for job {config.job_id}")
        
        # Configure complexity weights
        complexity_dict = config.complexity_of_operators or {
            "+": 1, "-": 1, "*": 2, "/": 2,
            "cos": 3, "sin": 3, "exp": 3, "log": 3, "sqrt": 2
        }
        
        # Initialize PySR model with advanced configuration
        model = PySRRegressor(
            niterations=config.niterations,
            maxsize=config.maxsize,
            populations=config.populations,
            binary_operators=config.binary_operators,
            unary_operators=config.unary_operators,
            complexity_of_operators=complexity_dict,
            use_frequency=config.use_frequency,
            denoise=config.denoise,
            random_state=config.random_state,
            verbosity=1,
            progress=True,
            temp_equation_file=True,
            delete_tempfiles=True,
            update=True,
            loss="loss(prediction, target) = (prediction - target)^2",
            ncyclesperiteration=550,
            elementwise_loss="L2DistLoss()",
            parsimony=0.0032,
            adaptive_parsimony_scaling=20.0,
            alpha=0.1,
            annealing=True,
            fraction_replaced=0.000364,
            fraction_replaced_hof=0.035,
            weight_add_node=0.79,
            weight_delete_node=1.7,
            weight_do_nothing=0.21,
            weight_mutate_constant=0.048,
            weight_mutate_operator=0.47,
            weight_randomize=0.00023,
            weight_simplify=0.0020,
            crossover_probability=0.066,
            warmup_maxsize_by=0.0,
        )
        
        # Fit the model
        model.fit(X, y)
        self.model = model
        
        logger.info(f"Tool 1: Training completed for job {config.job_id}")
        return model
    
    def tool_2_best_equation_finder(self, model: PySRRegressor) -> Tuple[str, float, int]:
        """Tool 2: Find the best equation based on score and complexity trade-off"""
        logger.info("Tool 2: Finding best equation")
        
        if model.equations_ is None or len(model.equations_) == 0:
            raise ValueError("No equations found in model")
        
        equations_df = model.equations_
        
        # Find equation with best score (lowest loss with reasonable complexity)
        # Use Pareto frontier approach
        best_idx = 0
        best_score = float('inf')
        
        for idx, row in equations_df.iterrows():
            # Weighted score considering both loss and complexity
            weighted_score = row['loss'] + 0.01 * row['complexity']
            if weighted_score < best_score:
                best_score = weighted_score
                best_idx = idx
        
        best_equation = equations_df.iloc[best_idx]['equation']
        best_loss = equations_df.iloc[best_idx]['loss']
        best_complexity = equations_df.iloc[best_idx]['complexity']
        
        logger.info(f"Tool 2: Best equation found - {best_equation}")
        return str(best_equation), float(best_loss), int(best_complexity)
    
    def tool_3_equation_evaluator(self, model: PySRRegressor, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Tool 3: Comprehensive equation evaluation with multiple metrics"""
        logger.info("Tool 3: Evaluating equation performance")
        
        # Get predictions from best equation
        y_pred = model.predict(X_test)
        
        # Calculate comprehensive metrics
        metrics = {
            'mse': float(mean_squared_error(y_test, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
            'mae': float(mean_absolute_error(y_test, y_pred)),
            'r2': float(r2_score(y_test, y_pred)),
            'mean_residual': float(np.mean(y_test - y_pred)),
            'std_residual': float(np.std(y_test - y_pred)),
            'max_error': float(np.max(np.abs(y_test - y_pred))),
            'correlation': float(np.corrcoef(y_test, y_pred)[0, 1])
        }
        
        logger.info(f"Tool 3: Evaluation completed - R²: {metrics['r2']:.4f}")
        return metrics
    
    def tool_4_complexity_analyzer(self, model: PySRRegressor) -> Dict[str, Any]:
        """Tool 4: Analyze model complexity and interpretability"""
        logger.info("Tool 4: Analyzing model complexity")
        
        equations_df = model.equations_
        
        complexity_analysis = {
            'total_equations': len(equations_df),
            'complexity_range': {
                'min': int(equations_df['complexity'].min()),
                'max': int(equations_df['complexity'].max()),
                'mean': float(equations_df['complexity'].mean()),
                'std': float(equations_df['complexity'].std())
            },
            'loss_range': {
                'min': float(equations_df['loss'].min()),
                'max': float(equations_df['loss'].max()),
                'mean': float(equations_df['loss'].mean()),
                'std': float(equations_df['loss'].std())
            },
            'pareto_frontier': []
        }
        
        # Identify Pareto frontier equations
        for idx, row in equations_df.iterrows():
            complexity_analysis['pareto_frontier'].append({
                'equation': str(row['equation']),
                'complexity': int(row['complexity']),
                'loss': float(row['loss']),
                'score': float(row.get('score', 0))
            })
        
        logger.info("Tool 4: Complexity analysis completed")
        return complexity_analysis
    
    def tool_5_feature_selector(self, X: np.ndarray, y: np.ndarray, k_features: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        """Tool 5: Advanced feature selection using statistical methods"""
        logger.info("Tool 5: Performing feature selection")
        
        if k_features is None or k_features >= X.shape[1]:
            # Return all features with their importance scores
            selector = SelectKBest(score_func=f_regression, k='all')
            X_selected = selector.fit_transform(X, y)
            
            feature_scores = selector.scores_
            feature_importance = {
                f'feature_{i}': float(score) for i, score in enumerate(feature_scores)
            }
        else:
            # Select top k features
            selector = SelectKBest(score_func=f_regression, k=k_features)
            X_selected = selector.fit_transform(X, y)
            
            feature_scores = selector.scores_
            selected_features = selector.get_support(indices=True)
            
            feature_importance = {}
            for i, score in enumerate(feature_scores):
                feature_importance[f'feature_{i}'] = float(score)
        
        self.feature_selector = selector
        logger.info(f"Tool 5: Feature selection completed - Selected {X_selected.shape[1]} features")
        return X_selected, feature_importance
    
    def tool_6_data_preprocessor(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tool 6: Advanced data preprocessing and splitting"""
        logger.info("Tool 6: Preprocessing data")
        
        # Handle missing values
        if np.isnan(X).any():
            X = np.nan_to_num(X, nan=np.nanmean(X))
        
        if np.isnan(y).any():
            y = np.nan_to_num(y, nan=np.nanmean(y))
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42
        )
        
        logger.info(f"Tool 6: Data preprocessed - Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def tool_7_model_validator(self, model: PySRRegressor, X_train: np.ndarray, y_train: np.ndarray, 
                             X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Tool 7: Comprehensive model validation"""
        logger.info("Tool 7: Validating model")
        
        validation_results = {}
        
        # Training performance
        y_train_pred = model.predict(X_train)
        validation_results['train_metrics'] = {
            'r2': float(r2_score(y_train, y_train_pred)),
            'mse': float(mean_squared_error(y_train, y_train_pred)),
            'mae': float(mean_absolute_error(y_train, y_train_pred))
        }
        
        # Test performance
        y_test_pred = model.predict(X_test)
        validation_results['test_metrics'] = {
            'r2': float(r2_score(y_test, y_test_pred)),
            'mse': float(mean_squared_error(y_test, y_test_pred)),
            'mae': float(mean_absolute_error(y_test, y_test_pred))
        }
        
        # Overfitting check
        train_r2 = validation_results['train_metrics']['r2']
        test_r2 = validation_results['test_metrics']['r2']
        validation_results['overfitting_score'] = float(abs(train_r2 - test_r2))
        validation_results['is_overfitting'] = validation_results['overfitting_score'] > 0.1
        
        # Model stability (predictions variance)
        validation_results['prediction_stability'] = {
            'train_std': float(np.std(y_train_pred)),
            'test_std': float(np.std(y_test_pred)),
            'prediction_range': float(np.max(y_test_pred) - np.min(y_test_pred))
        }
        
        logger.info("Tool 7: Model validation completed")
        return validation_results
    
    def tool_8_equation_formatter(self, model: PySRRegressor, best_equation: str) -> Dict[str, str]:
        """Tool 8: Format equations in multiple representations"""
        logger.info("Tool 8: Formatting equations")
        
        formatted_equations = {}
        
        try:
            # SymPy format
            sympy_expr = model.sympy()
            formatted_equations['sympy'] = str(sympy_expr)
            
            # LaTeX format
            try:
                latex_expr = sp.latex(sympy_expr)
                formatted_equations['latex'] = latex_expr
            except:
                formatted_equations['latex'] = best_equation
            
            # JAX format (if available)
            try:
                jax_format = model.jax()
                formatted_equations['jax'] = str(jax_format)
            except:
                formatted_equations['jax'] = "JAX format not available"
            
            # PyTorch format (if available)
            try:
                torch_format = model.pytorch()
                formatted_equations['pytorch'] = str(torch_format)
            except:
                formatted_equations['pytorch'] = "PyTorch format not available"
            
            # Lambda format
            try:
                lambda_format = model.equations_.iloc[0]['lambda_format']
                formatted_equations['lambda'] = str(lambda_format)
            except:
                formatted_equations['lambda'] = best_equation
                
        except Exception as e:
            logger.warning(f"Tool 8: Formatting error: {e}")
            formatted_equations = {
                'sympy': best_equation,
                'latex': best_equation,
                'jax': best_equation,
                'pytorch': best_equation,
                'lambda': best_equation
            }
        
        logger.info("Tool 8: Equation formatting completed")
        return formatted_equations

# Global toolkit instance
toolkit = PySRToolkit()

@app.post("/process_symbolic_regression", response_model=PySRResults)
async def process_symbolic_regression(
    file: UploadFile = File(...),
    config: str = None
):
    """
    Single endpoint that processes uploaded data through all 8 PySR tools
    Returns comprehensive symbolic regression results
    """
    start_time = datetime.now()
    
    try:
        # Parse configuration
        if config:
            job_config = JobConfig(**json.loads(config))
        else:
            # Default config
            job_config = JobConfig(
                job_id=f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                run_id=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                user_id="default_user"
            )
        
        logger.info(f"Starting symbolic regression pipeline for job {job_config.job_id}")
        
        # Read uploaded data
        content = await file.read()
        
        # Handle different file formats
        if file.filename.endswith('.csv'):
            df = pd.read_csv(pd.io.common.StringIO(content.decode('utf-8')))
        elif file.filename.endswith('.xlsx'):
            df = pd.read_excel(pd.io.common.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
        
        # Prepare data
        if job_config.target_column not in df.columns:
            # Assume last column is target
            target_col = df.columns[-1]
        else:
            target_col = job_config.target_column
        
        X = df.drop(columns=[target_col]).values
        y = df[target_col].values
        
        # TOOL 6: Data Preprocessing
        X_train, X_test, y_train, y_test = toolkit.tool_6_data_preprocessor(X, y, job_config.test_size)
        
        # TOOL 5: Feature Selection
        if job_config.feature_selection_k:
            X_train, feature_importance = toolkit.tool_5_feature_selector(
                X_train, y_train, job_config.feature_selection_k
            )
            X_test = toolkit.feature_selector.transform(X_test)
        else:
            X_train, feature_importance = toolkit.tool_5_feature_selector(X_train, y_train)
        
        # TOOL 1: Training Engine
        model = toolkit.tool_1_training_engine(X_train, y_train, job_config)
        
        # TOOL 2: Best Equation Finder
        best_equation, best_score, best_complexity = toolkit.tool_2_best_equation_finder(model)
        
        # TOOL 3: Equation Evaluator
        model_metrics = toolkit.tool_3_equation_evaluator(model, X_test, y_test)
        
        # TOOL 4: Complexity Analyzer
        complexity_analysis = toolkit.tool_4_complexity_analyzer(model)
        
        # TOOL 7: Model Validator
        validation_results = toolkit.tool_7_model_validator(model, X_train, y_train, X_test, y_test)
        
        # TOOL 8: Equation Formatter
        formatted_equations = toolkit.tool_8_equation_formatter(model, best_equation)
        
        # Prepare all equations data
        all_equations = []
        for idx, row in model.equations_.iterrows():
            all_equations.append({
                'equation': str(row['equation']),
                'complexity': int(row['complexity']),
                'loss': float(row['loss']),
                'score': float(row.get('score', 0))
            })
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Combine all metrics
        combined_metrics = {
            **model_metrics,
            **validation_results['test_metrics'],
            'complexity_score': best_complexity,
            'overfitting_score': validation_results['overfitting_score'],
            'is_overfitting': validation_results['is_overfitting'],
            'total_equations_found': len(all_equations),
            'processing_time': processing_time
        }
        
        # Prepare results
        results = PySRResults(
            job_id=job_config.job_id,
            run_id=job_config.run_id,
            status="completed",
            best_equation=best_equation,
            best_equation_sympy=formatted_equations['sympy'],
            best_equation_latex=formatted_equations['latex'],
            best_score=best_score,
            best_complexity=best_complexity,
            all_equations=all_equations,
            feature_importance=feature_importance,
            model_metrics=combined_metrics,
            processing_time=processing_time
        )
        
        logger.info(f"Symbolic regression pipeline completed for job {job_config.job_id}")
        return results
        
    except Exception as e:
        logger.error(f"Error in symbolic regression pipeline: {traceback.format_exc()}")
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return PySRResults(
            job_id=job_config.job_id if 'job_config' in locals() else "unknown",
            run_id=job_config.run_id if 'job_config' in locals() else "unknown", 
            status="failed",
            best_equation="",
            best_equation_sympy="",
            best_equation_latex="",
            best_score=0.0,
            best_complexity=0,
            all_equations=[],
            feature_importance={},
            model_metrics={},
            processing_time=processing_time,
            error_message=str(e)
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "PySR MCP Server",
        "version": "1.0.0",
        "description": "Symbolic Regression with 8 Integrated Tools",
        "tools": [
            "1. Training Engine",
            "2. Best Equation Finder", 
            "3. Equation Evaluator",
            "4. Model Complexity Analyzer",
            "5. Feature Selector",
            "6. Data Preprocessor",
            "7. Model Validator",
            "8. Equation Formatter"
        ],
        "endpoint": "/process_symbolic_regression"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)