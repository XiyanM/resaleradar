from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import PredictRequest, PredictResponse
from backend.model import predict, find_block_profile
from backend.market import get_market_data
from backend.geocode import router as geocode_router

app = FastAPI(title="ResaleRadar API")
app.include_router(geocode_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://resaleradar-frontend.onrender.com"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/market-data")
def market_data_endpoint():
    try:
        return get_market_data()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/block-profile")
def block_profile_endpoint(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    blk: str = Query(..., min_length=1, max_length=10),
):
    try:
        profile = find_block_profile(lat, lon, blk)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    if profile is None:
        raise HTTPException(
            status_code=404,
            detail=f"No resale history for block {blk.strip().upper()} at this location",
        )
    return profile


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(request: PredictRequest):
    try:
        result = predict(request.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))