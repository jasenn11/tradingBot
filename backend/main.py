from fastapi import FastAPI, HTTPException, Depends, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime
import numpy as np
import pandas as pd
from typing import List, Dict
import asyncio
import json
from models.market_data import MarketData
from models.trade import Trade
from services.market_service import MarketService
from services.analysis_service import AnalysisService
from services.trade_service import TradeService
from config.settings import Settings

app = FastAPI(title="Trading Bot API")

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services
settings = Settings()
market_service = MarketService()
analysis_service = AnalysisService()
trade_service = TradeService()

@app.on_event("startup")
async def startup_event():
    """Initialize services and connections on startup"""
    # Initialize MongoDB connection
    app.mongodb_client = AsyncIOMotorClient(settings.mongodb_url)
    app.mongodb = app.mongodb_client[settings.mongodb_name]
    
    # Initialize services
    await market_service.initialize()
    await analysis_service.initialize()
    await trade_service.initialize()

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown"""
    app.mongodb_client.close()
    await market_service.cleanup()
    await analysis_service.cleanup()
    await trade_service.cleanup()

@app.get("/api/markets")
async def get_available_markets():
    """Get list of available markets/asset pairs"""
    return await market_service.get_available_markets()

@app.websocket("/ws/market-data/{symbol}")
async def websocket_market_data(websocket: WebSocket, symbol: str):
    """Stream real-time market data for a specific symbol"""
    await websocket.accept()
    try:
        while True:
            data = await market_service.get_live_data(symbol)
            await websocket.send_json(data)
            await asyncio.sleep(1)  # Adjust frequency as needed
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        await websocket.close()

@app.post("/api/analysis/signal")
async def get_trading_signal(symbol: str, timeframe: str):
    """Get AI-powered trading signals for a specific symbol"""
    try:
        signal = await analysis_service.generate_signal(symbol, timeframe)
        return signal
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/trades")
async def create_trade(trade: Trade):
    """Create a new trade"""
    return await trade_service.create_trade(trade)

@app.get("/api/trades")
async def get_trades(limit: int = 50):
    """Get historical trades"""
    return await trade_service.get_trades(limit)

@app.get("/api/performance")
async def get_performance_metrics():
    """Get trading performance metrics"""
    return await trade_service.get_performance_metrics()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)