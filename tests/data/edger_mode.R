# Reference values for tests/test_edger_mode.py.
# Run with edgeR >= 4.99.15 (edgeR 5.0), e.g. Rscript edger_mode.R
# The counts were generated once by numpy (seed 2026) and saved as edger_mode_counts.csv.
suppressMessages(library(edgeR))
cat("edgeR", as.character(packageVersion("edgeR")), "\n")
y <- as.matrix(read.csv("edger_mode_counts.csv"))
batch <- factor(c(0,0,1,1,0,0,1,1)); group <- factor(c(0,0,0,0,1,1,1,1))
design <- model.matrix(~batch+group)
d <- DGEList(y, group=group)
d <- estimateDisp(d, design)
cat("design stored:", !is.null(d$design), "\n")
# glmQLFit without a design: edgeR 5.0 fits ~group, because the design was not stored
fit_implicit <- glmQLFit(d)
fit_explicit <- glmQLFit(d, design)
p_implicit <- glmQLFTest(fit_implicit)$table$PValue
p_explicit <- glmQLFTest(fit_explicit, coef=3)$table$PValue
fmt <- function(x) paste0("[", paste(sprintf("%.17g", x), collapse=", "), "]")
writeLines(c("{",
  sprintf('  "edgeR_version": "%s",', packageVersion("edgeR")),
  sprintf('  "design_stored": %s,', tolower(!is.null(d$design))),
  sprintf('  "common_dispersion": %.17g,', d$common.dispersion),
  sprintf('  "p_implicit": %s,', fmt(p_implicit)),
  sprintf('  "p_explicit": %s', fmt(p_explicit)),
  "}"), "edger_mode.json")
