// Command scraper: concurrent batch URL fetcher with rate limiting and retries.
//
// Usage:
//
//	scraper --urls-file sample_urls.txt [--workers 5] [--rps 0.5]
//	        [--html-dir data/raw/html] [--metadata-dir data/raw/metadata]
//
// Each URL is fetched with exponential backoff + jitter.  On success the raw
// HTML and a JSON metadata sidecar are written to disk in the same layout as
// the Python persistence layer.  A JSON summary is printed to stdout.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"equity-forecasting-platform/go-scraper/fetcher"
)

func main() {
	urlsFile := flag.String("urls-file", "", "Path to newline-delimited URL file (required)")
	workers := flag.Int("workers", 5, "Number of concurrent fetch workers")
	rps := flag.Float64("rps", 0.5, "Max requests per second across all workers")
	htmlDir := flag.String("html-dir", "data/raw/html", "Output directory for raw HTML")
	metaDir := flag.String("metadata-dir", "data/raw/metadata", "Output directory for metadata JSON")
	flag.Parse()

	if *urlsFile == "" {
		fmt.Fprintln(os.Stderr, "error: --urls-file is required")
		flag.Usage()
		os.Exit(2)
	}

	raw, err := os.ReadFile(*urlsFile)
	if err != nil {
		log.Fatalf("cannot read urls file: %v", err)
	}
	var urls []string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line != "" && !strings.HasPrefix(line, "#") {
			urls = append(urls, line)
		}
	}
	if len(urls) == 0 {
		log.Fatal("no URLs found in file")
	}
	log.Printf("loaded %d URL(s) from %s", len(urls), *urlsFile)

	cfg := fetcher.DefaultConfig()
	cfg.MaxWorkers = *workers
	cfg.RequestsPerSecond = *rps
	cfg.RawHTMLDir = *htmlDir
	cfg.RawMetadataDir = *metaDir
	if agent := os.Getenv("SEC_USER_AGENT"); agent != "" {
		cfg.UserAgent = agent
	}

	w := fetcher.New(cfg)
	results := w.Run(urls)

	ok, failed := 0, 0
	for _, r := range results {
		if r.OK {
			ok++
		} else {
			failed++
			log.Printf("failed url=%s error=%s", r.URL, r.Error)
		}
	}

	summary := map[string]any{
		"total":   len(results),
		"ok":      ok,
		"failed":  failed,
		"results": results,
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(summary)
}
