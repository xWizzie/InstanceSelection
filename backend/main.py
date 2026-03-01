from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os

try:
    from algorithms.aib2 import AIB
    from algorithms.drhc4 import DRHC
    from algorithms.ib import IB1, IB2, IB3
    from algorithms.lwf import LocallyWeightedForgetting
    from algorithms.pecs import PECS
    from algorithms.twf import TWF
    from algorithms.Utils import test_then_train
    from algorithms.data import list_and_select_dat_files
except ImportError as e:
    print(f"Import Error: {e}")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Simplified for debugging
    allow_methods=["*"],
    allow_headers=["*"],
)

class AlgorithmRequest(BaseModel):
    algorithm: str
    dataset_index: int
    batch_size: int
    # All hyperparameters must have defaults to prevent 400 errors
    homogeneity_threshold: float = 0.9
    max_clusters: int = 15
    accept_conf: float = 0.9
    discard_conf: float = 0.75
    k_neighbors_lwf: int = 3
    decay_rate: float = 0.46
    deletion_threshold: float = 0.04
    k_neighbors_pecs: int = 5
    p_min: float = 0.6
    p_max: float = 0.4
    shift_register_length: int = 20
    forgetting_rate: float = 0.9
    twf_threshold: float = 0.02

@app.post("/api/run")
async def run_algorithm(req: AlgorithmRequest):
    # Fix pathing: ensure we point to the Datasets folder relative to the script
    datasets_path = os.path.join(os.path.dirname(__file__), "algorithms", "Datasets")
    try:
        data, labels, default_batch = list_and_select_dat_files(datasets_path, req.dataset_index)
        if data is None:
            raise ValueError(f"Dataset index {req.dataset_index} not found in {datasets_path}")
        
        active_batch_size = req.batch_size or default_batch
    except Exception as e:
        # Returning detail helps debug the 400/500 in the browser console
        raise HTTPException(status_code=400, detail=str(e))

    # Model selection logic
    alg = req.algorithm.lower()
    if alg == "aib":
        model = AIB()
    elif alg == "drhc":
        model = DRHC(homogeneity_threshold=req.homogeneity_threshold, max_clusters=req.max_clusters)
    elif alg == "ib1":
        model = IB1()
    elif alg == "ib2":
        model = IB2()
    elif alg == "ib3":
        model = IB3(accept_conf=req.accept_conf, discard_conf=req.discard_conf)
    elif alg == "lwf":
        model = LocallyWeightedForgetting(k=req.k_neighbors_lwf, decay_rate=req.decay_rate, deletion_threshold=req.deletion_threshold)
    elif alg == "pecs":
        model = PECS(k=req.k_neighbors_pecs, p_min=req.p_min, p_max=req.p_max, shift_register_length=req.shift_register_length)
    elif alg == "twf":
        model = TWF(forgetting_rate=req.forgetting_rate, threshold=req.twf_threshold)
    else:
        raise HTTPException(status_code=400, detail="Unknown algorithm")

    try:
        metrics, cpu_metrics = test_then_train(model, data, labels, batch_size=active_batch_size)
        
        return {
            "algorithm": req.algorithm,
            "cpu_time_ms": sum(m["CPU Time (ms)"] for m in cpu_metrics),
            "instances_selected": model.get_active_set_length(),
            "total_instances": len(data),
            "retention_rate": 1 - metrics[-1]["Reduction Rate"] if metrics else 0,
            "final_accuracy": metrics[-1]["Accuracy"] if metrics else 0,
            "batch_metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Runtime error: {str(e)}")