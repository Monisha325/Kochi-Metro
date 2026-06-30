from fastapi import FastAPI, HTTPException, Query, Body, UploadFile, File, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any, List, Union
import pulp
import json
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# optimizer.py prints unicode symbols (checkmarks, warning signs); on Windows
# the default console codepage isn't UTF-8 and print() crashes those requests.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Make sure optimizer can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from optimizer import MetroOptimizer
    from ml_trainer import OptimizationTrainer
    ML_AVAILABLE = True
except ImportError:
    print("Warning: Could not import MetroOptimizer or ML components. Some endpoints may not work.")
    ML_AVAILABLE = False

import auth

app = FastAPI(title="Kochi Metro Induction Planner API")

# Frontend pages are opened either via a local dev server (http://localhost:*)
# or directly as files (which send Origin: null). Both are allowed since this
# app has no public deployment target yet; allow_credentials is off because
# auth uses a Bearer token, not cookies.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths for data persistence
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OVERRIDES_PATH = os.path.normpath(os.path.join(CURRENT_DIR, "..", "data", "overrides.json"))
HISTORY_PATH = os.path.normpath(os.path.join(CURRENT_DIR, "..", "data", "optimization_history.csv"))
MODEL_PATH = os.path.normpath(os.path.join(CURRENT_DIR, "..", "models", "optimization_model.joblib"))
UNIFIED_JSON_PATH = os.path.normpath(os.path.join(CURRENT_DIR, "..", "data", "unified.json"))
TRAINS_JSON_PATH = os.path.normpath(os.path.join(CURRENT_DIR, "..", "data", "trains.json"))

# Global variables
ml_trainer = None
train_overrides = []

# --- Pydantic models ---
class LoginRequest(BaseModel):
    username: str
    password: str

class OptimizationRequest(BaseModel):
    required_trains: int
    branding_min_total: Optional[float] = None

class OverrideRequest(BaseModel):
    train_id: str
    action: str  # "service", "standby", "ibl"
    force: bool = False

class OutcomeUpdateRequest(BaseModel):
    optimization_id: str
    actual_service_trains: int
    actual_issues: List[str] = []
    punctuality_score: float

class MLRecommendationRequest(BaseModel):
    solution: Dict[str, Any]
    trains_required: int
    total_trains: int

class OptimizationResponse(BaseModel):
    status: str
    message: str
    solution: Optional[Dict[str, Any]] = None
    explanations: Optional[Dict[str, List[str]]] = None
    conflict_alert: Optional[List[str]] = None
    objective_value: Optional[float] = None
    optimization_id: Optional[str] = None

# --- Helper functions ---
def load_overrides_from_disk() -> List[Dict[str, Any]]:
    try:
        if os.path.exists(OVERRIDES_PATH):
            with open(OVERRIDES_PATH, "r") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
    except Exception as e:
        print(f"Warning: failed to load overrides from disk: {e}")
    return []

def save_overrides_to_disk(overrides: List[Dict[str, Any]]):
    try:
        os.makedirs(os.path.dirname(OVERRIDES_PATH), exist_ok=True)
        with open(OVERRIDES_PATH, "w") as f:
            json.dump(overrides, f, indent=2)
    except Exception as e:
        print(f"Warning: failed to save overrides to disk: {e}")

def initialize_ml_model():
    global ml_trainer, train_overrides
    if not ML_AVAILABLE:
        print("ML components not available - skipping model initialization")
        return False
        
    try:
        ml_trainer = OptimizationTrainer()
        if ml_trainer.load_model(MODEL_PATH):
            print("ML model loaded successfully on startup")
            return True
        else:
            print("No pre-trained ML model found on startup")
            return False
    except Exception as e:
        print(f"Error initializing ML model: {e}")
        return False

# Initialize on startup
train_overrides = load_overrides_from_disk()
initialize_ml_model()

# --- ML Functions ---
def log_optimization_result(request: OptimizationRequest, optimizer, result: Dict[str, Any]) -> str:
    """Log optimization results for ML training"""
    try:
        optimization_id = datetime.now().isoformat()
        fit_trains = [t for t in optimizer.trains if optimizer._is_fit_for_service(t)]
        
        record = {
            "optimization_id": optimization_id,
            "timestamp": optimization_id,
            "required_trains": request.required_trains,
            "available_trains": len(fit_trains),
            "unfit_trains": len(optimizer.trains) - len(fit_trains),
            "critical_jobs": sum(t['job_cards']['open_critical'] for t in optimizer.trains),
            "branding_priority_avg": sum(t['branding_priority'] for t in optimizer.trains) / len(optimizer.trains),
            "mileage_avg": sum(t['mileage'] for t in optimizer.trains) / len(optimizer.trains),
            "solution_service": len(result.get("solution", {}).get("service", [])),
            "solution_standby": len(result.get("solution", {}).get("standby", [])),
            "solution_ibl": len(result.get("solution", {}).get("ibl", [])),
            "objective_value": result.get("objective_value", 0),
            "conflict": result.get("conflict") is not None,
            "branding_weight": getattr(optimizer, 'ml_weights', {}).get('branding_weight', 1.0),
            "mileage_weight": getattr(optimizer, 'ml_weights', {}).get('mileage_weight', 0.0001),
            "stabling_weight": getattr(optimizer, 'ml_weights', {}).get('stabling_weight', 0.01),
            "success": None
        }
        
        new_record = pd.DataFrame([record])
        
        if os.path.exists(HISTORY_PATH):
            history = pd.read_csv(HISTORY_PATH)
            history = pd.concat([history, new_record], ignore_index=True)
        else:
            history = new_record
        
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        history.to_csv(HISTORY_PATH, index=False)
        
        return optimization_id
        
    except Exception as e:
        print(f"Error logging optimization results: {e}")
        return datetime.now().isoformat()

def update_optimization_outcome(optimization_id: str, outcomes: Dict[str, Any]):
    """Update optimization result with actual outcomes"""
    try:
        if not os.path.exists(HISTORY_PATH):
            return False, False
            
        history = pd.read_csv(HISTORY_PATH)
        
        if optimization_id not in history['optimization_id'].values:
            return False, False
            
        idx = history[history['optimization_id'] == optimization_id].index[0]
        
        history.at[idx, 'actual_service_trains'] = outcomes.get('actual_service_trains', 0)
        history.at[idx, 'issues'] = ", ".join(outcomes.get('actual_issues', []))
        history.at[idx, 'punctuality_score'] = outcomes.get('punctuality_score', 0)
        
        success = (outcomes.get('punctuality_score', 0) > 0.95 and 
                  len(outcomes.get('actual_issues', [])) == 0 and
                  abs(history.at[idx, 'solution_service'] - outcomes.get('actual_service_trains', 0)) <= 2)
        
        history.at[idx, 'success'] = success
        history.to_csv(HISTORY_PATH, index=False)
        
        return True, success
        
    except Exception as e:
        print(f"Error updating optimization outcome: {e}")
        return False, False

def retrain_model():
    """Retrain ML model with new data"""
    if not ML_AVAILABLE:
        return False
        
    try:
        trainer = OptimizationTrainer()
        if trainer.load_data(HISTORY_PATH):
            if trainer.prepare_data():
                if trainer.train_model():
                    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
                    trainer.save_model(MODEL_PATH)
                    print("ML model retrained successfully")
                    return True
    except Exception as e:
        print(f"Error retraining model: {e}")
    
    return False

def should_retrain_model() -> bool:
    """Check if we have enough successful data points to retrain"""
    try:
        if not os.path.exists(HISTORY_PATH):
            return False
            
        history = pd.read_csv(HISTORY_PATH)
        successful_optimizations = history[history['success'] == True]
        return len(successful_optimizations) % 10 == 0 and len(successful_optimizations) > 0
        
    except Exception as e:
        print(f"Error checking retrain condition: {e}")
        return False

# --- Schedule helpers ---
def _pos_to_bay(position: str) -> str:
    if not position:
        return "Bay5"
    p = str(position)
    if "IBL" in p.upper():
        return "Bay5"
    if "STB" in p.upper():
        return "Bay4"
    for ch in p:
        if ch.isalpha():
            idx = (ord(ch.upper()) - ord('A')) % 5 + 1
            return f"Bay{idx}"
    return "Bay5"

def _arrival_end_cost_for_service(trains_list, depot_layout):
    schedule = []
    movement_costs = depot_layout.get("movement_costs", {})
    for i, t in enumerate(trains_list):
        arrival = i * 4
        end = arrival + 10 + (t.get("mileage", 0) % 60)
        current_pos = t.get('current_stable_position', "")
        p = str(current_pos)
        if "IBL" in p.upper():
            zone = "IBL"
        elif "STB" in p.upper():
            zone = "Standby"
        else:
            zone = "Service"
        key = f"{zone}_to_Service"
        cost = movement_costs.get(key, 3)
        bp = int(t.get('branding_priority', 1))
        if bp >= 12:
            pr = 3
        elif bp >= 6:
            pr = 2
        else:
            pr = 1
        schedule.append({
            "train": t["id"],
            "bay": _pos_to_bay(current_pos),
            "path": f"{_pos_to_bay(current_pos)} → Service",
            "arrival": arrival,
            "end": end,
            "cost": cost,
            "priority": pr,
            "status": "Accepted"
        })
    return schedule

# --- Frontend Data Endpoints ---
@app.post("/upload-json")
async def upload_json(payload: dict = Body(...), current_user: dict = Depends(auth.get_current_user)):
    """Save JSON from frontend converter (PDF/CSV/Excel to JSON)"""
    try:
        os.makedirs(os.path.dirname(UNIFIED_JSON_PATH), exist_ok=True)
        with open(UNIFIED_JSON_PATH, "w") as f:
            json.dump(payload, f, indent=2)
        return {"status": "saved", "records": len(payload.get("data", []))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving JSON: {str(e)}")

@app.get("/unified")
def get_unified_json(current_user: dict = Depends(auth.get_current_user)):
    """Get the unified JSON for frontend (uploaded data)"""
    if not os.path.exists(UNIFIED_JSON_PATH):
        return {"error": "No JSON uploaded yet"}
    with open(UNIFIED_JSON_PATH, "r") as f:
        return json.load(f)

# --- Core Train Data Endpoints (ALWAYS uses trains.json) ---
@app.get("/")
async def root():
    return {"message": "Kochi Metro Induction Planner API"}

@app.get("/health")
async def health_check():
    ml_status = "loaded" if ml_trainer and ml_trainer.model else "not loaded"
    return {"status": "healthy", "service": "operational", "ml_model": ml_status}

@app.post("/login")
async def login(request: LoginRequest):
    """Authenticate a role login and issue a session token."""
    user = auth.authenticate(request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = auth.create_session(request.username.strip().lower(), user)
    return {
        "status": "success",
        "token": token,
        "role": user["role"],
        "name": user["name"],
        "dashboard": user["dashboard"],
    }

@app.post("/logout")
async def logout(authorization: Optional[str] = Header(None)):
    """Invalidate the caller's session token, if any."""
    if authorization and authorization.startswith("Bearer "):
        auth.destroy_session(authorization[len("Bearer "):])
    return {"status": "success", "message": "Logged out"}

@app.get("/trains")
async def get_trains(current_user: dict = Depends(auth.get_current_user)):
    """Get all train data from trains.json (for optimization)"""
    try:
        if not os.path.exists(TRAINS_JSON_PATH):
            raise HTTPException(status_code=404, detail="Train data file not found")
        
        with open(TRAINS_JSON_PATH, 'r') as file:
            data = json.load(file)
        
        return {"status": "success", "data": data}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Train data file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading train data: {str(e)}")

# --- Optimizer Endpoints (ALWAYS uses trains.json via MetroOptimizer) ---
@app.get("/schedule")
async def get_schedule(required_trains: int = Query(20, ge=1), current_user: dict = Depends(auth.get_current_user)):
    """Get schedule for frontend using optimizer"""
    try:
        optimizer = MetroOptimizer(overrides=train_overrides)
        if not getattr(optimizer, "trains", None):
            raise HTTPException(status_code=500, detail="Train data not loaded")

        max_trains = len(optimizer.trains)
        if required_trains < 1 or required_trains > max_trains:
            raise HTTPException(status_code=400, detail=f"required_trains must be between 1 and {max_trains}")

        result = optimizer.solve(required_trains)
        sol = result.get("solution", {})
        service = sol.get("service", []) or []
        standby = sol.get("standby", []) or []
        ibl = sol.get("ibl", []) or []

        schedule = _arrival_end_cost_for_service(service, optimizer.depot_layout)
        rejected = []
        conflicts = result.get("conflict") or []
        
        if isinstance(conflicts, list) and conflicts:
            for c in conflicts:
                rejected.append({
                    "train": "-",
                    "bay": "-",
                    "path": "-",
                    "arrival": "-",
                    "priority": "-",
                    "status": str(c)
                })

        return {
            "scheduled": schedule,
            "rejected": rejected,
            "raw_solution": sol,
            "explanations": result.get("explanations", {}),
            "conflicts": conflicts,
            "objective_value": result.get("objective_value")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/override")
async def apply_override(request: OverrideRequest, current_user: dict = Depends(auth.get_current_user)):
    """Apply or update a manual override"""
    global train_overrides
    try:
        if request.action not in {"service", "standby", "ibl"}:
            raise HTTPException(status_code=400, detail="Invalid action. Use 'service', 'standby' or 'ibl'.")

        train_overrides = [o for o in train_overrides if o.get('train_id') != request.train_id]
        train_overrides.append({
            'train_id': request.train_id,
            'action': request.action,
            'force': bool(request.force)
        })

        save_overrides_to_disk(train_overrides)
        return {"status": "success", "message": f"Override applied to {request.train_id}", "overrides": train_overrides}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error applying override: {str(e)}")

@app.delete("/override/{train_id}")
async def remove_override(train_id: str, current_user: dict = Depends(auth.get_current_user)):
    """Remove a manual override"""
    global train_overrides
    try:
        before = len(train_overrides)
        train_overrides = [o for o in train_overrides if o.get('train_id') != train_id]
        save_overrides_to_disk(train_overrides)
        after = len(train_overrides)
        return {"status": "success", "message": f"Removed override for {train_id}" if before != after else f"No override found for {train_id}", "overrides": train_overrides}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error removing override: {str(e)}")

@app.get("/overrides")
async def get_overrides(current_user: dict = Depends(auth.get_current_user)):
    """Get all current manual overrides"""
    return {"status": "success", "overrides": train_overrides}

@app.post("/optimize", response_model=OptimizationResponse)
async def optimize(request: OptimizationRequest, current_user: dict = Depends(auth.get_current_user)):
    """Run optimizer using trains.json data"""
    try:
        optimizer = MetroOptimizer(overrides=train_overrides)
        
        if not getattr(optimizer, "trains", None):
            return OptimizationResponse(
                status="error",
                message="Failed to load train data. Please check data files."
            )
        
        if request.required_trains < 1 or request.required_trains > len(optimizer.trains):
            return OptimizationResponse(
                status="error",
                message=f"Required trains must be between 1 and {len(optimizer.trains)}"
            )

        if request.branding_min_total is not None:
            try:
                if request.branding_min_total < 0:
                    return OptimizationResponse(
                        status="error",
                        message="branding_min_total must be non-negative if provided."
                    )
            except Exception:
                return OptimizationResponse(
                    status="error",
                    message="branding_min_total must be a number."
                )
        
        optimizer.branding_min_total = request.branding_min_total

        # Use ML model for weights if available
        if ml_trainer and ml_trainer.model:
            try:
                fit_trains = [t for t in optimizer.trains if optimizer._is_fit_for_service(t)]
                features = {
                    'required_trains': request.required_trains,
                    'available_trains': len(fit_trains),
                    'unfit_trains': len(optimizer.trains) - len(fit_trains),
                    'critical_jobs': sum(t['job_cards']['open_critical'] for t in optimizer.trains),
                    'branding_priority_avg': np.mean([t['branding_priority'] for t in optimizer.trains]) if optimizer.trains else 0,
                    'mileage_avg': np.mean([t['mileage'] for t in optimizer.trains]) if optimizer.trains else 0
                }
                
                ml_weights = ml_trainer.predict_weights(features)
                if ml_weights:
                    optimizer.ml_weights = ml_weights
                    print(f"Using ML-predicted weights: {ml_weights}")
            except Exception as e:
                print(f"Error using ML weights: {e}. Using default weights.")

        result = optimizer.solve(request.required_trains)
        optimization_id = log_optimization_result(request, optimizer, result)

        raw_conflict = result.get("conflict")
        if raw_conflict is None:
            conflict_list = None
        elif isinstance(raw_conflict, list):
            conflict_list = [str(x) for x in raw_conflict]
        else:
            conflict_list = [str(raw_conflict)]

        explanations = result.get("explanations", {})

        return OptimizationResponse(
            status="success",
            message=f"Optimized induction plan for {request.required_trains} service trains",
            solution=result.get("solution"),
            explanations=explanations,
            conflict_alert=conflict_list,
            objective_value=result.get("objective_value"),
            optimization_id=optimization_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- ML Endpoints ---
@app.post("/update-outcome")
async def update_outcome(request: OutcomeUpdateRequest, current_user: dict = Depends(auth.get_current_user)):
    """Update optimization result with actual outcomes"""
    try:
        success, was_successful = update_optimization_outcome(
            request.optimization_id,
            {
                "actual_service_trains": request.actual_service_trains,
                "actual_issues": request.actual_issues,
                "punctuality_score": request.punctuality_score
            }
        )
        
        if not success:
            return {"status": "error", "message": "Failed to update outcome"}
            
        if was_successful and should_retrain_model():
            retrain_success = retrain_model()
            if retrain_success:
                initialize_ml_model()
                return {"status": "success", "message": "Outcome updated and model retrained"}
            else:
                return {"status": "success", "message": "Outcome updated but model retraining failed"}
        
        return {"status": "success", "message": "Outcome updated successfully"}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating outcome: {str(e)}")

@app.post("/retrain-model")
async def trigger_retrain(current_user: dict = Depends(auth.get_current_user)):
    """Manually trigger model retraining"""
    try:
        if retrain_model():
            initialize_ml_model()
            return {"status": "success", "message": "Model retrained and reloaded successfully"}
        else:
            return {"status": "error", "message": "Model retraining failed"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retraining model: {str(e)}")

@app.post("/load-model")
async def load_ml_model_endpoint(current_user: dict = Depends(auth.get_current_user)):
    """Load the ML model manually"""
    try:
        success = initialize_ml_model()
        if success:
            return {"status": "success", "message": "ML model loaded successfully"}
        else:
            return {"status": "error", "message": "Failed to load ML model"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading ML model: {str(e)}")

@app.post("/ml-recommendations")
async def get_ml_recommendations(request: MLRecommendationRequest, current_user: dict = Depends(auth.get_current_user)):
    """Get ML recommendations for current optimization scenario"""
    try:
        if not ml_trainer or not ml_trainer.model:
            return {
                "status": "error", 
                "message": "ML model not available. Please train or load the model first."
            }
        
        solution = request.solution
        trains_required = request.trains_required
        total_trains = request.total_trains
        
        service_trains = solution.get("service", [])
        ibl_trains = solution.get("ibl", [])
        
        features = {
            'required_trains': trains_required,
            'available_trains': total_trains,
            'unfit_trains': len(ibl_trains),
            'critical_jobs': sum(t.get('job_cards', {}).get('open_critical', 0) for t in ibl_trains),
            'branding_priority_avg': np.mean([t.get('branding_priority', 0) for t in service_trains]) if service_trains else 0,
            'mileage_avg': np.mean([t.get('mileage', 0) for t in service_trains]) if service_trains else 0
        }
        
        weights = ml_trainer.predict_weights(features)
        
        required_ratio = f"{trains_required}/{total_trains}"
        critical_jobs_total = features['critical_jobs']
        confidence_score = min(0.95, 0.7 + (len(service_trains) / trains_required) * 0.25)
        
        training_data_points = 0
        if os.path.exists(HISTORY_PATH):
            try:
                history = pd.read_csv(HISTORY_PATH)
                training_data_points = len(history)
            except:
                pass
        
        return {
            "status": "success",
            "recommendations": {
                "predicted_weights": weights,
                "feature_analysis": {
                    "required_ratio": required_ratio,
                    "critical_jobs": critical_jobs_total
                },
                "confidence_score": confidence_score,
                "training_data_points": training_data_points
            }
        }
            
    except Exception as e:
        return {
            "status": "error",
            "message": f"Error generating ML recommendations: {str(e)}"
        }

@app.get("/ml-status")
async def get_ml_status(current_user: dict = Depends(auth.get_current_user)):
    """Get the current status of the ML model"""
    model_loaded = ml_trainer is not None and ml_trainer.model is not None
    training_data_available = os.path.exists(HISTORY_PATH)
    
    training_data_count = 0
    if training_data_available:
        try:
            history = pd.read_csv(HISTORY_PATH)
            training_data_count = len(history)
            successful_optimizations = len(history[history['success'] == True])
        except:
            successful_optimizations = 0
    else:
        successful_optimizations = 0
    
    return {
        "status": "success",
        "model_loaded": model_loaded,
        "training_data_available": training_data_available,
        "training_data_count": training_data_count,
        "successful_optimizations": successful_optimizations,
        "retrain_recommended": should_retrain_model()
    }

# --- Simple Optimizer Endpoint for Frontend ---
@app.get("/run-optimizer")
def run_optimizer_on_unified_json(current_user: dict = Depends(auth.get_current_user)):
    """Run optimizer using trains.json (NOT unified.json)"""
    try:
        # ALWAYS use trains.json for optimization
        if not os.path.exists(TRAINS_JSON_PATH):
            return {"error": "Train data file (trains.json) not found"}
        
        with open(TRAINS_JSON_PATH, 'r') as f:
            train_data = json.load(f)
        
        if not train_data:
            return {"error": "No train data found in trains.json"}
        
        # Run optimizer with default parameters
        optimizer = MetroOptimizer(overrides=[])
        result = optimizer.solve(required_trains=min(20, len(train_data)))
        
        return {
            "status": "success",
            "message": f"Optimized {len(train_data)} trains from trains.json",
            "result": result
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": f"Error running optimizer: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    print("Starting Kochi Metro Induction Planner API on http://0.0.0.0:3009")
    print(f"Using trains.json from: {TRAINS_JSON_PATH}")
    uvicorn.run(app, host="0.0.0.0", port=3009)
