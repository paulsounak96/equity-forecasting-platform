package fetcher

import (
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

func TestRunRetriesAndPersistsResults(t *testing.T) {
	var attempts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/retry" && attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("fixture response"))
	}))
	defer server.Close()

	cfg := DefaultConfig()
	cfg.MaxWorkers = 2
	cfg.MaxAttempts = 2
	cfg.BaseDelaySeconds = 0.001
	cfg.JitterRatio = 0
	cfg.RequestsPerSecond = 100
	cfg.RawHTMLDir = filepath.Join(t.TempDir(), "html")
	cfg.RawMetadataDir = filepath.Join(t.TempDir(), "metadata")
	worker, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer worker.Close()

	results := worker.Run([]string{server.URL + "/ok", server.URL + "/retry"})
	if len(results) != 2 {
		t.Fatalf("got %d results, want 2", len(results))
	}
	for _, result := range results {
		if !result.OK || result.HTMLPath == "" || result.MetaPath == "" {
			t.Fatalf("unexpected result: %+v", result)
		}
	}
	if attempts.Load() != 2 {
		t.Fatalf("retry endpoint saw %d attempts, want 2", attempts.Load())
	}
}

func TestRunUsesConcurrentWorkers(t *testing.T) {
	var active atomic.Int32
	var peak atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		current := active.Add(1)
		for {
			prior := peak.Load()
			if current <= prior || peak.CompareAndSwap(prior, current) {
				break
			}
		}
		time.Sleep(80 * time.Millisecond)
		active.Add(-1)
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfg := DefaultConfig()
	cfg.MaxWorkers = 3
	cfg.MaxAttempts = 1
	cfg.RequestsPerSecond = 100
	cfg.RawHTMLDir = filepath.Join(t.TempDir(), "html")
	cfg.RawMetadataDir = filepath.Join(t.TempDir(), "metadata")
	worker, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer worker.Close()
	worker.Run([]string{server.URL + "/1", server.URL + "/2", server.URL + "/3"})
	if peak.Load() < 2 {
		t.Fatalf("peak concurrent requests = %d, want at least 2", peak.Load())
	}
}

func TestRunLimitsRequestStarts(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfg := DefaultConfig()
	cfg.MaxWorkers = 3
	cfg.MaxAttempts = 1
	cfg.RequestsPerSecond = 25
	cfg.RawHTMLDir = filepath.Join(t.TempDir(), "html")
	cfg.RawMetadataDir = filepath.Join(t.TempDir(), "metadata")
	worker, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer worker.Close()
	start := time.Now()
	worker.Run([]string{server.URL + "/1", server.URL + "/2", server.URL + "/3"})
	if elapsed := time.Since(start); elapsed < 80*time.Millisecond {
		t.Fatalf("three requests started too quickly: %s", elapsed)
	}
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	cfg := DefaultConfig()
	cfg.RequestsPerSecond = 0
	if _, err := New(cfg); err == nil {
		t.Fatal("expected error for zero request rate")
	}
	cfg = DefaultConfig()
	cfg.MaxWorkers = 0
	if _, err := New(cfg); err == nil {
		t.Fatal("expected error for zero workers")
	}
	cfg = DefaultConfig()
	cfg.RequestsPerSecond = math.NaN()
	if _, err := New(cfg); err == nil {
		t.Fatal("expected error for non-finite request rate")
	}
}
