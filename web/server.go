// Package web serves the single-page visualization and its simulation API.
package web

import (
	"embed"
	"encoding/json"
	"io/fs"
	"net/http"

	"gpucache/sim"
	"gpucache/workload"
)

//go:embed static/*
var staticFS embed.FS

// Server holds HTTP handlers.
type Server struct {
	mux *http.ServeMux
}

// New builds the web server.
func New() *Server {
	s := &Server{mux: http.NewServeMux()}
	s.routes()
	return s
}

func (s *Server) routes() {
	sub, _ := fs.Sub(staticFS, "static")
	s.mux.Handle("GET /", http.FileServer(http.FS(sub)))
	s.mux.HandleFunc("GET /api/profiles", s.handleProfiles)
	s.mux.HandleFunc("POST /api/run", s.handleRun)
}

// Handler exposes the mux.
func (s *Server) Handler() http.Handler { return s.mux }

func (s *Server) handleProfiles(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, map[string]any{
		"profiles": workload.Profiles,
		"defaults": map[string]any{
			"seed": 42, "steps": 8, "streams": 4,
			"capacity_gib": 128, "process_cap_mib": 0,
			"max_cache_mib": 2048,
		},
	})
}

// runRequest is the POST body for /api/run.
type runRequest struct {
	Profile       string `json:"profile"`
	Seed          int64  `json:"seed"`
	Steps         int    `json:"steps"`
	Streams       int    `json:"streams"`
	CapacityGiB   int    `json:"capacity_gib"`
	ProcessCapMiB int    `json:"process_cap_mib"`
	MaxCacheMiB   int    `json:"max_cache_mib"`
}

func (s *Server) handleRun(w http.ResponseWriter, r *http.Request) {
	var req runRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
		return
	}
	if req.Steps <= 0 {
		req.Steps = 8
	}
	if req.Streams <= 0 {
		req.Streams = 4
	}
	if req.CapacityGiB <= 0 {
		req.CapacityGiB = 128
	}

	rc := sim.RunConfig{
		Profile:        workload.Profile(req.Profile),
		Seed:           req.Seed,
		Steps:          req.Steps,
		Streams:        req.Streams,
		DeviceCapacity: uint64(req.CapacityGiB) << 30,
		ProcessCap:     uint64(req.ProcessCapMiB) << 20,
		MaxCacheBytes:  uint64(req.MaxCacheMiB) << 20,
		MaxFrames:      220,
	}
	res, err := sim.Run(rc)
	if err != nil {
		http.Error(w, "simulation failed: "+err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, res)
}

func writeJSON(w http.ResponseWriter, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		http.Error(w, "encode error: "+err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(b)
}
