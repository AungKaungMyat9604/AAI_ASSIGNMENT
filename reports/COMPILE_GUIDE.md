# How to Compile the LaTeX Report

## Prerequisites

Install a LaTeX distribution:

**macOS:**
```bash
brew install --cask mactex
# or for smaller installation
brew install --cask basictex
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install texlive-full
# or for smaller installation
sudo apt-get install texlive-latex-base texlive-latex-extra
```

**Windows:**
Download and install MiKTeX or TeX Live from:
- https://miktex.org/
- https://www.tug.org/texlive/

## Compilation

### Method 1: Using pdflatex (Recommended)

```bash
cd reports
pdflatex main.tex
bibtex main  # If you add bibliography entries
pdflatex main.tex
pdflatex main.tex  # Run twice for proper references
```

### Method 2: Using Overleaf (Online - Easiest)

1. Go to https://www.overleaf.com/
2. Create a new project
3. Upload `main.tex`
4. Click "Recompile" - it will automatically compile

### Method 3: Using VS Code

1. Install LaTeX Workshop extension
2. Open `main.tex` in VS Code
3. Press `Ctrl+Alt+B` (or `Cmd+Option+B` on Mac) to build
4. PDF will open automatically

## Notes

- The report uses IEEE Transactions template format
- Make sure to fill in individual contributions section
- Update author names in the document
- Add any additional references as needed
- The document is approximately 3000 words as required

## Troubleshooting

If compilation fails:
1. Check that all required packages are installed
2. Ensure you're using a complete LaTeX distribution
3. Check for syntax errors in the .tex file
4. Try compiling on Overleaf for easier debugging

