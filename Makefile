SHELL := /bin/bash
CARGO ?= cargo
OUT_MOVIE ?= /Users/adamclark/Desktop/coyote_vla_4k60.mp4

.PHONY: build prove film clean

build:
	$(CARGO) build --release --offline --bin coyote-vla --bin render-vla

prove: build
	bash tests/prove_vla_swarm.sh

film: prove
	mkdir -p build/film
	./target/release/render-vla "$(OUT_MOVIE)" 3840 2160 60 36

clean:
	$(CARGO) clean
	rm -rf build witness/vla_trace.bin witness/vla_flight_ledger.jsonl witness/vla_certificate.json
