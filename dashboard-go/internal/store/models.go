package store

// CapitalState mirrors quant_tree_turnover.models.schemas.CapitalState.
type CapitalState struct {
	Timestamp                string  `json:"timestamp"`
	InitialCapital           float64 `json:"initial_capital"`
	FreeCapital              float64 `json:"free_capital"`
	LockedCapital            float64 `json:"locked_capital"`
	RealizedPnL              float64 `json:"realized_pnl"`
	TotalEquity              float64 `json:"total_equity"`
	UtilizationPct           float64 `json:"utilization_pct"`
	CumulativeVolumeDeployed float64 `json:"cumulative_volume_deployed"`
	TurnoverMultiple         float64 `json:"turnover_multiple"`
	OpenPositionsCount       int     `json:"open_positions_count"`
}

// ModelPrediction mirrors quant_tree_turnover.models.schemas.ModelPrediction.
type ModelPrediction struct {
	MarketID          string             `json:"market_id"`
	Timestamp         string             `json:"timestamp"`
	Regime            string             `json:"regime"`
	F0                float64            `json:"f0"`
	Eta               float64            `json:"eta"`
	TreeSum           float64            `json:"tree_sum"`
	RawLogOdds        float64            `json:"raw_log_odds"`
	RawPUp            float64            `json:"raw_p_up"`
	PUp               float64            `json:"p_up"`
	PDown             float64            `json:"p_down"`
	CalibrationMethod string             `json:"calibration_method"`
	TopFeatures       map[string]float64 `json:"top_features"`
}

// OpportunityScore mirrors quant_tree_turnover.models.schemas.OpportunityScore.
type OpportunityScore struct {
	MarketID          string  `json:"market_id"`
	Asset             string  `json:"asset"`
	Side              string  `json:"side"`
	PWin              float64 `json:"p_win"`
	Payoff            float64 `json:"payoff"`
	EntryPrice        float64 `json:"entry_price"`
	EntryCost         float64 `json:"entry_cost"`
	TauHours          float64 `json:"tau_hours"`
	Edge              float64 `json:"edge"`
	Score             float64 `json:"score"`
	Regime            string  `json:"regime"`
	Eligible          bool    `json:"eligible"`
	SkipReason        *string `json:"skip_reason"`
	AvailableDepthUSD float64 `json:"available_depth_usd"`
	SpreadBps         float64 `json:"spread_bps"`
	TimeRemainingSec  float64 `json:"time_remaining_sec"`
}

// AllocationDecision mirrors quant_tree_turnover.models.schemas.AllocationDecision.
type AllocationDecision struct {
	Opportunity   OpportunityScore `json:"opportunity"`
	AllocatedUSD  float64          `json:"allocated_usd"`
	Shares        float64          `json:"shares"`
	KellyFraction float64          `json:"kelly_fraction"`
	Status        string           `json:"status"`
	Reason        string           `json:"reason"`
}

// TradeRecord mirrors quant_tree_turnover.models.schemas.TradeRecord.
type TradeRecord struct {
	TradeID            string  `json:"trade_id"`
	MarketID           string  `json:"market_id"`
	Asset              string  `json:"asset"`
	Side               string  `json:"side"`
	EntryTime          string  `json:"entry_time"`
	CloseTime          string  `json:"close_time"`
	SettlementTime     string  `json:"settlement_time"`
	EntryPrice         float64 `json:"entry_price"`
	EntryCostPerShare  float64 `json:"entry_cost_per_share"`
	Shares             float64 `json:"shares"`
	TotalCost          float64 `json:"total_cost"`
	PayoffPerShare     float64 `json:"payoff_per_share"`
	PredictedProb      float64 `json:"predicted_prob"`
	ScoreAtEntry       float64 `json:"score_at_entry"`
	Regime             string  `json:"regime"`
	Status             string  `json:"status"`
	Outcome            *string `json:"outcome"`
	Payout             float64 `json:"payout"`
	RealizedPnL        float64 `json:"realized_pnl"`
	SettledAt          *string `json:"settled_at"`
}

// DecisionTrace mirrors quant_tree_turnover.models.schemas.DecisionTrace.
type DecisionTrace struct {
	CycleID         int64               `json:"cycle_id"`
	Timestamp       string              `json:"timestamp"`
	MarketID        string              `json:"market_id"`
	Asset           string              `json:"asset"`
	Regime          string              `json:"regime"`
	Prediction      ModelPrediction     `json:"prediction"`
	OpportunityUp   OpportunityScore    `json:"opportunity_up"`
	OpportunityDown OpportunityScore    `json:"opportunity_down"`
	SelectedSide    *string             `json:"selected_side"`
	Allocation      *AllocationDecision `json:"allocation"`
	CapitalAfter    CapitalState        `json:"capital_after"`
}

// DecisionTraceRow pairs SQLite row ID with flattened UI/API convenience fields.
type DecisionTraceRow struct {
	ID int64 `json:"id"`
	DecisionTrace
	SelectedScore float64 `json:"score"`
}

// RegimeMetrics mirrors quant_tree_turnover.models.schemas.RegimeMetrics.
type RegimeMetrics struct {
	Regime     string  `json:"regime"`
	Samples    int     `json:"samples"`
	BrierScore float64 `json:"brier_score"`
	LogLoss    float64 `json:"log_loss"`
	ECE        float64 `json:"ece"`
	Trades     int     `json:"trades"`
	WinRate    float64 `json:"win_rate"`
	TotalPnL   float64 `json:"total_pnl"`
	AvgScore   float64 `json:"avg_score"`
}

// ReliabilityBin holds one bin of the calibration reliability curve.
type ReliabilityBin struct {
	BinCenter float64 `json:"bin_center"`
	MeanPred  float64 `json:"mean_pred"`
	EmpFreq   float64 `json:"emp_freq"`
	Count     float64 `json:"count"`
}

// TrainingReport mirrors quant_tree_turnover.models.schemas.TrainingReport.
type TrainingReport struct {
	TrainedAt          string                   `json:"trained_at"`
	TotalSamples       int                      `json:"total_samples"`
	TrainSamples       int                      `json:"train_samples"`
	CalSamples         int                      `json:"cal_samples"`
	TestSamples        int                      `json:"test_samples"`
	F0                 float64                  `json:"f0"`
	Eta                float64                  `json:"eta"`
	NEstimators        int                      `json:"n_estimators"`
	RawBrier           float64                  `json:"raw_brier"`
	CalibratedBrier    float64                  `json:"calibrated_brier"`
	RawLogLoss         float64                  `json:"raw_log_loss"`
	CalibratedLogLoss  float64                  `json:"calibrated_log_loss"`
	RawECE             float64                  `json:"raw_ece"`
	CalibratedECE      float64                  `json:"calibrated_ece"`
	ReliabilityBins    []ReliabilityBin         `json:"reliability_bins"`
	FeatureImportances map[string]float64       `json:"feature_importances"`
	RegimeMetrics      map[string]RegimeMetrics `json:"regime_metrics"`
	ArtifactPath       string                   `json:"artifact_path"`
}

// BacktestReport mirrors quant_tree_turnover.models.schemas.BacktestReport.
type BacktestReport struct {
	RunID                   string                   `json:"run_id"`
	StartedAt               string                   `json:"started_at"`
	CompletedAt             string                   `json:"completed_at"`
	HoursSimulated          float64                  `json:"hours_simulated"`
	EvalCycles              int                      `json:"eval_cycles"`
	EvalsPerHour            float64                  `json:"evals_per_hour"`
	InitialCapital          float64                  `json:"initial_capital"`
	FinalEquity             float64                  `json:"final_equity"`
	TotalPnL                float64                  `json:"total_pnl"`
	ReturnPct               float64                  `json:"return_pct"`
	TotalTrades             int                      `json:"total_trades"`
	Wins                    int                      `json:"wins"`
	Losses                  int                      `json:"losses"`
	WinRate                 float64                  `json:"win_rate"`
	AvgTradePnL             float64                  `json:"avg_trade_pnl"`
	SharpeRatio             float64                  `json:"sharpe_ratio"`
	MaxDrawdownPct          float64                  `json:"max_drawdown_pct"`
	CapitalTurnoverMultiple float64                  `json:"capital_turnover_multiple"`
	AvgUtilizationPct       float64                  `json:"avg_utilization_pct"`
	RegimeBreakdown         map[string]RegimeMetrics `json:"regime_breakdown"`
}

// SummaryStats matches the JSON contract of /api/v1/summary.
type SummaryStats struct {
	Timestamp                string   `json:"timestamp"`
	InitialCapital           float64  `json:"initial_capital"`
	TotalEquity              float64  `json:"total_equity"`
	FreeCapital              float64  `json:"free_capital"`
	LockedCapital            float64  `json:"locked_capital"`
	RealizedPnL              float64  `json:"realized_pnl"`
	UtilizationPct           float64  `json:"utilization_pct"`
	CumulativeVolumeDeployed float64  `json:"cumulative_volume_deployed"`
	TurnoverMultiple         float64  `json:"turnover_multiple"`
	OpenPositionsCount       int      `json:"open_positions_count"`
	TotalTrades              int      `json:"total_trades"`
	SettledTrades            int      `json:"settled_trades"`
	Wins                     int      `json:"wins"`
	Losses                   int      `json:"losses"`
	WinRate                  float64  `json:"win_rate"`
	AvgTradePnL              float64  `json:"avg_trade_pnl"`
	EvalsPerHour             float64  `json:"evals_per_hour"`
	ActiveRegime             string   `json:"active_regime"`
	ModelBrier               *float64 `json:"model_brier"`
	ModelECE                 *float64 `json:"model_ece"`
}

// RegimeTradeStat aggregates live trade count, win rate, and PnL per volatility regime.
type RegimeTradeStat struct {
	Regime     string  `json:"regime"`
	Trades     int     `json:"trades"`
	Settled    int     `json:"settled"`
	Wins       int     `json:"wins"`
	WinRate    float64 `json:"win_rate"`
	TotalPnL   float64 `json:"total_pnl"`
	AvgScore   float64 `json:"avg_score"`
	Signals    int     `json:"signals"`
}

// CandlePoint represents one OHLC bar for Lightweight Charts CandlestickSeries.
type CandlePoint struct {
	Time  int64   `json:"time"`
	Open  float64 `json:"open"`
	High  float64 `json:"high"`
	Low   float64 `json:"low"`
	Close float64 `json:"close"`
}

// LinePoint represents one time/value point for LineSeries or AreaSeries.
type LinePoint struct {
	Time  int64   `json:"time"`
	Value float64 `json:"value"`
}

// VolumePoint represents one histogram bar with directional color.
type VolumePoint struct {
	Time  int64   `json:"time"`
	Value float64 `json:"value"`
	Color string  `json:"color"`
}

// ChartMarker represents an execution marker on Lightweight Charts.
type ChartMarker struct {
	Time     int64  `json:"time"`
	Position string `json:"position"`
	Color    string `json:"color"`
	Shape    string `json:"shape"`
	Text     string `json:"text"`
}

// ChartSeriesPayload bundles primary + overlay + marker data for one chart tab.
type ChartSeriesPayload struct {
	Tab            string        `json:"tab"`
	Candles        []CandlePoint `json:"candles"`
	VWAP           []LinePoint   `json:"vwap"`
	EMA20          []LinePoint   `json:"ema20"`
	Volume         []VolumePoint `json:"volume"`
	Markers        []ChartMarker `json:"markers"`
	InitialCapital float64       `json:"initial_capital"`
	LastPrice      float64       `json:"last_price"`
	ChangePct      float64       `json:"change_pct"`
	OpenVal        float64       `json:"open_val"`
	HighVal        float64       `json:"high_val"`
	LowVal         float64       `json:"low_val"`
	VolumeSum      float64       `json:"volume_sum"`
	SessionCurve   []LinePoint   `json:"session_curve"`
}
