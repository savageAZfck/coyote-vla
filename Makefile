SHELL := /bin/bash
CARGO ?= cargo
PREFIX ?= $(HOME)/.local
DESTDIR ?=
OUT_MOVIE ?= build/film/coyote_vla_4k60.mp4
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
HOST_TARGET := $(shell rustc -vV | sed -n 's/^host: //p')

.PHONY: build test fmt clippy verify prove px4-smoke px4-sitl-smoke check film package install clean

build:
	$(CARGO) build --release --bin coyote-vla --bin render-vla

test:
	$(CARGO) test --release

fmt:
	$(CARGO) fmt

clippy:
	$(CARGO) clippy --release --all-targets -- -D warnings

verify: build
	./target/release/coyote-vla verify .

prove: build
	bash tests/prove_vla_swarm.sh

px4-smoke: build
	bash tests/px4_sitl_smoke.sh

px4-sitl-smoke: build
	bash tests/px4_sitl_smoke.sh --launch

check:
	$(CARGO) fmt --check
	$(CARGO) clippy --release --all-targets -- -D warnings
	$(CARGO) test --release
	bash tests/prove_vla_swarm.sh

film: prove
	mkdir -p build/film
	./target/release/render-vla "$(OUT_MOVIE)" 3840 2160 60 36

package: build
	bash scripts/package.sh "$(VERSION)" "$(HOST_TARGET)"

install: build
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/share/coyote-vla/cy" "$(DESTDIR)$(PREFIX)/share/coyote-vla/film/fonts" "$(DESTDIR)$(PREFIX)/share/coyote-vla/docs"
	install -m 0755 target/release/coyote-vla target/release/render-vla "$(DESTDIR)$(PREFIX)/bin/"
	install -m 0644 cy/vla_policy.cy cy/vla_policy_weights.safetensors "$(DESTDIR)$(PREFIX)/share/coyote-vla/cy/"
	install -m 0644 film/fonts/*.bin.gz "$(DESTDIR)$(PREFIX)/share/coyote-vla/film/fonts/"
	install -m 0644 README.md PROP_LICENSE.txt THIRD_PARTY_NOTICES.md LIMITS.md SECURITY.md "$(DESTDIR)$(PREFIX)/share/coyote-vla/"
	install -m 0644 docs/PRODUCTION.md docs/RESEARCH.md "$(DESTDIR)$(PREFIX)/share/coyote-vla/docs/"
	@echo "Installed to $(DESTDIR)$(PREFIX)/bin and $(DESTDIR)$(PREFIX)/share/coyote-vla"

clean:
	$(CARGO) clean
	rm -rf build witness/vla_trace.bin witness/vla_flight_ledger.jsonl witness/vla_certificate.json dist
