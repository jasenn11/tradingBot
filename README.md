# AI-Powered Trading Bot

A sophisticated trading bot that analyzes asset pairs from brokers like Pocket Option and Expert Option, providing intelligent trade recommendations and automated execution capabilities.

## Project Structure

```
tradingBot/
├── backend/
│   ├── main.py               # FastAPI main server file
│   ├── requirements.txt      # Python dependencies
│   ├── models/
│   │   ├── market_data.py    # Market data models
│   │   └── trade.py         # Trade models
│   └── services/
│       ├── market_service.py    # Market data service
│       ├── analysis_service.py  # Trading analysis service
│       └── trade_service.py     # Trade execution service
├── frontend/
│   ├── app/
│   │   └── page.tsx         # Main dashboard page
│   ├── components/
│   │   ├── TradingChart.tsx      # Price chart component
│   │   ├── TradeHistory.tsx      # Trade history table
│   │   └── PerformanceDashboard.tsx # Performance metrics
│   ├── hooks/
│   │   └── useTradeData.ts       # Data fetching hooks
│   └── types/
│       └── trading.ts            # TypeScript interfaces
└── ml_models/                    # Machine learning models
```

## Features

1. **Real-time Market Analysis**
   - Live data streaming from brokers
   - Technical indicator calculations
   - Pattern recognition
   - AI-powered trade signal generation

2. **Smart Trade Management**
   - Automatic stop-loss and take-profit calculation
   - Risk management system
   - Position sizing recommendations
   - Trade duration optimization

3. **Performance Analytics**
   - Win rate tracking
   - Profit/loss analysis
   - Risk metrics
   - Trading history visualization

4. **User Interface**
   - Interactive price charts
   - Real-time trade signals
   - Performance dashboard
   - Trade history table

## Setup Instructions

1. Backend Setup
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

2. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

3. Environment Configuration
   - Create `.env` file in backend directory
   - Set up broker API credentials
   - Configure database connection

## Technologies Used

- **Frontend**
  - Next.js
  - TypeScript
  - TailwindCSS
  - Tremor UI Components
  - Lightweight Charts

- **Backend**
  - FastAPI
  - Python
  - scikit-learn
  - TensorFlow
  - MongoDB

- **Real-time Data**
  - WebSocket
  - SWR for data fetching

## API Endpoints

- `GET /api/markets` - List available markets
- `WS /ws/market-data/{symbol}` - Real-time market data
- `POST /api/analysis/signal` - Get trading signals
- `POST /api/trades` - Create new trade
- `GET /api/trades` - Get trade history
- `GET /api/performance` - Get performance metrics

## Security

- API authentication required
- Encrypted data transmission
- Secure credential storage
- Rate limiting implementation

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a pull request

## License

This project is licensed under the MIT License.