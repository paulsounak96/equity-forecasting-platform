// Package fetcher provides concurrent HTTP fetching with exponential backoff,
// jitter, and token-bucket rate limiting.  It writes raw HTML and a JSON
// metadata sidecar for downstream inspection.
package fetcher

import (
	"crypto/sha1"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Config holds all tunable parameters for the fetch worker.
type Config struct {
	MaxWorkers        int
	MaxAttempts       int
	BaseDelaySeconds  float64
	MaxDelaySeconds   float64
	JitterRatio       float64
	TimeoutSeconds    float64
	RequestsPerSecond float64
	UserAgent         string
	RawHTMLDir        string
	RawMetadataDir    string
}

// DefaultConfig returns conservative defaults for the standalone fetcher.
func DefaultConfig() Config {
	return Config{
		MaxWorkers:        5,
		MaxAttempts:       6,
		BaseDelaySeconds:  1.0,
		MaxDelaySeconds:   30.0,
		JitterRatio:       0.25,
		TimeoutSeconds:    12.0,
		RequestsPerSecond: 0.5,
		UserAgent:         "equity-forecasting-platform/0.1",
		RawHTMLDir:        "data/raw/html",
		RawMetadataDir:    "data/raw/metadata",
	}
}

// Result is the outcome of fetching one URL.
type Result struct {
	URL        string `json:"url"`
	OK         bool   `json:"ok"`
	StatusCode int    `json:"status_code"`
	HTMLPath   string `json:"html_path,omitempty"`
	MetaPath   string `json:"meta_path,omitempty"`
	Attempts   int    `json:"attempts"`
	ElapsedMs  int64  `json:"elapsed_ms"`
	Error      string `json:"error,omitempty"`
}

var retryableCodes = map[int]bool{
	408: true, 425: true, 429: true,
	500: true, 502: true, 503: true, 504: true,
}

const maxResponseBytes = 10 << 20

// Worker is a rate-limited concurrent HTTP fetch pool.
type Worker struct {
	cfg    Config
	client *http.Client
	ticker *time.Ticker
	mu     sync.Mutex
}

// New creates a Worker from the given Config.
func New(cfg Config) (*Worker, error) {
	if cfg.MaxWorkers < 1 || cfg.MaxWorkers > 64 || cfg.MaxAttempts < 1 ||
		!finiteRange(cfg.RequestsPerSecond, 0, 1000) ||
		!finiteRange(cfg.TimeoutSeconds, 0, 120) ||
		!finiteRange(cfg.BaseDelaySeconds, 0, 120) ||
		!finiteRange(cfg.MaxDelaySeconds, 0, 120) ||
		!finiteRange(cfg.JitterRatio, -1, 1) || cfg.JitterRatio < 0 {
		return nil, fmt.Errorf("invalid fetcher configuration")
	}
	interval := time.Duration(float64(time.Second) / cfg.RequestsPerSecond)
	return &Worker{
		cfg:    cfg,
		client: &http.Client{Timeout: time.Duration(cfg.TimeoutSeconds * float64(time.Second))},
		ticker: time.NewTicker(interval),
	}, nil
}

func finiteRange(value, low, high float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0) && value > low && value <= high
}

func (w *Worker) Close() { w.ticker.Stop() }

// Run fetches all urls concurrently (up to MaxWorkers) and returns results in
// completion order (not input order).
func (w *Worker) Run(urls []string) []Result {
	jobs := make(chan string, len(urls))
	results := make(chan Result, len(urls))

	for i := 0; i < w.cfg.MaxWorkers; i++ {
		go func() {
			for u := range jobs {
				results <- w.FetchWithRetries(u)
			}
		}()
	}
	for _, u := range urls {
		jobs <- u
	}
	close(jobs)

	out := make([]Result, 0, len(urls))
	for range urls {
		out = append(out, <-results)
	}
	return out
}

func (w *Worker) acquireToken() {
	w.mu.Lock()
	defer w.mu.Unlock()
	<-w.ticker.C
}

// FetchWithRetries fetches a single URL with retry + backoff logic.
func (w *Worker) FetchWithRetries(rawURL string) Result {
	var lastErr string
	var lastStatus int

	for attempt := 1; attempt <= w.cfg.MaxAttempts; attempt++ {
		w.acquireToken()
		start := time.Now()

		req, err := http.NewRequest("GET", rawURL, nil)
		if err != nil {
			return Result{URL: rawURL, Error: fmt.Sprintf("invalid_url:%v", err)}
		}
		req.Header.Set("User-Agent", w.cfg.UserAgent)

		resp, err := w.client.Do(req)
		elapsed := time.Since(start).Milliseconds()

		if err != nil {
			lastErr = fmt.Sprintf("network_error:%v", err)
			log.Printf("attempt=%d url=%s error=%s", attempt, rawURL, lastErr)
			if attempt < w.cfg.MaxAttempts {
				time.Sleep(w.backoff(attempt))
			}
			continue
		}

		lastStatus = resp.StatusCode
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes+1))
		resp.Body.Close()
		if readErr != nil {
			lastErr = fmt.Sprintf("read_error:%v", readErr)
			continue
		}
		if len(body) > maxResponseBytes {
			return Result{URL: rawURL, StatusCode: resp.StatusCode, Attempts: attempt,
				ElapsedMs: elapsed, Error: "response_too_large"}
		}

		if retryableCodes[resp.StatusCode] {
			lastErr = fmt.Sprintf("retryable_status:%d", resp.StatusCode)
			log.Printf("attempt=%d url=%s status=%d — will retry", attempt, rawURL, resp.StatusCode)
			if attempt < w.cfg.MaxAttempts {
				time.Sleep(w.backoff(attempt))
			}
			continue
		}

		if resp.StatusCode >= 400 {
			return Result{
				URL: rawURL, OK: false, StatusCode: resp.StatusCode,
				Attempts: attempt, ElapsedMs: elapsed,
				Error: fmt.Sprintf("http_error:%d", resp.StatusCode),
			}
		}

		htmlPath, metaPath, saveErr := w.persist(rawURL, resp.StatusCode, body, elapsed, attempt)
		if saveErr != nil {
			return Result{URL: rawURL, Error: fmt.Sprintf("persist_error:%v", saveErr)}
		}
		log.Printf("ok url=%s status=%d attempts=%d elapsed_ms=%d", rawURL, resp.StatusCode, attempt, elapsed)
		return Result{
			URL: rawURL, OK: true, StatusCode: resp.StatusCode,
			HTMLPath: htmlPath, MetaPath: metaPath,
			Attempts: attempt, ElapsedMs: elapsed,
		}
	}

	return Result{
		URL: rawURL, OK: false, StatusCode: lastStatus,
		Attempts: w.cfg.MaxAttempts, Error: lastErr,
	}
}

func (w *Worker) backoff(attempt int) time.Duration {
	delay := w.cfg.BaseDelaySeconds * math.Pow(2, float64(attempt-1))
	if delay > w.cfg.MaxDelaySeconds {
		delay = w.cfg.MaxDelaySeconds
	}
	jitter := delay * w.cfg.JitterRatio * (2*rand.Float64() - 1)
	total := delay + jitter
	if total < 0 {
		total = 0
	}
	return time.Duration(total * float64(time.Second))
}

// URLStem builds the filename stem used by the Python persistence layer:
// {timestamp}_{host}_{sha1[:16]}
func URLStem(rawURL string) string {
	ts := time.Now().UTC().Format("20060102T150405Z")
	u, err := url.Parse(rawURL)
	host := "unknown-host"
	if err == nil {
		host = strings.ReplaceAll(u.Hostname(), ":", "_")
	}
	h := sha1.Sum([]byte(rawURL))
	hash := fmt.Sprintf("%x", h)[:16]
	return fmt.Sprintf("%s_%s_%s", ts, host, hash)
}

func (w *Worker) persist(rawURL string, status int, body []byte, elapsedMs int64, attempts int) (string, string, error) {
	for _, dir := range []string{w.cfg.RawHTMLDir, w.cfg.RawMetadataDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", "", err
		}
	}

	stem := URLStem(rawURL)
	htmlPath := filepath.Join(w.cfg.RawHTMLDir, stem+".html")
	metaPath := filepath.Join(w.cfg.RawMetadataDir, stem+".json")

	if err := os.WriteFile(htmlPath, body, 0o644); err != nil {
		return "", "", err
	}

	meta := map[string]any{
		"url":            rawURL,
		"status_code":    status,
		"elapsed_ms":     elapsedMs,
		"attempt_count":  attempts,
		"fetched_at_utc": time.Now().UTC().Format(time.RFC3339),
		"html_path":      htmlPath,
		"scraper":        "go-scraper",
	}
	b, _ := json.MarshalIndent(meta, "", "  ")
	if err := os.WriteFile(metaPath, b, 0o644); err != nil {
		return "", "", err
	}
	return htmlPath, metaPath, nil
}
