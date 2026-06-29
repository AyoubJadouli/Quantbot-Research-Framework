LATEXMK := $(shell command -v latexmk 2>/dev/null)
TECTONIC := $(shell command -v tectonic 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
BIBTEX := $(shell command -v bibtex 2>/dev/null)

.PHONY: assets pdf clean check-tex

assets:
	../.venv/bin/python scripts/generate_publication_assets.py

check-tex:
	@if [ -z "$(LATEXMK)" ] && [ -z "$(TECTONIC)" ] && [ -z "$(PDFLATEX)" ]; then \
		echo "No LaTeX engine found. Install one of:"; \
		echo "  brew install --cask mactex-no-gui"; \
		echo "  brew install tectonic"; \
		echo "Then run: make pdf"; \
		exit 1; \
	fi

pdf: assets check-tex
	@if [ -n "$(LATEXMK)" ]; then \
		latexmk -pdf main.tex; \
	elif [ -n "$(TECTONIC)" ]; then \
		tectonic main.tex; \
	else \
		pdflatex main.tex; \
		if [ -n "$(BIBTEX)" ]; then bibtex main; fi; \
		pdflatex main.tex; \
		pdflatex main.tex; \
	fi

clean:
	rm -f main.aux main.bbl main.blg main.fdb_latexmk main.fls main.log main.out main.pdf main.synctex.gz
