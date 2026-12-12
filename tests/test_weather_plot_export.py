"""Regression for shared-axis conditional weather diagnostic exports."""

import shutil
import subprocess
from pathlib import Path

import pytest


def _weathergenr_available() -> bool:
    """Whether Rscript can load weathergenr, which the plot export calls."""
    if shutil.which("Rscript") is None:
        return False
    probe = "quit(status=as.integer(!requireNamespace('weathergenr', quietly=TRUE)))"
    result = subprocess.run(
        ["Rscript", "--vanilla", "-e", probe], capture_output=True, timeout=60
    )
    return result.returncode == 0


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is required")
def test_time_series_styling_builds_and_leaves_the_source_plot(tmp_path):
    """ggproto(NULL, layer) copies recursed without bound under ggplot2 4."""
    script = r"""
library(ggplot2)
source("blueearth_cst/weathergen/plot_style.R")
style <- yaml::read_yaml("config/plotting/style.yml")
tokens <- style$charts$time_series
dat <- data.frame(year=rep(2000:2009, 2), value=c(1:10, 2:11),
  series=rep(c("observed", "simulated"), each=10))
p <- ggplot(dat, aes(year, value, group=series)) +
  geom_line(data=dat[dat$series == "observed", ], colour="black") +
  geom_line(data=dat[dat$series == "simulated", ], colour="grey50",
    linetype="dashed") + geom_point()
before <- lapply(p$layers, function(layer) layer$aes_params)
styled <- style_cst_time_series(p, tokens, "black")
built <- ggplot_build(styled)
stopifnot(length(built$data) == 3L)
stopifnot(identical(lapply(p$layers, function(layer) layer$aes_params), before))
pt <- 25.4 / 72.27
traces <- yaml::read_yaml("config/plotting/weathergenr.yml")$traces
observed <- styled$layers[[3]]
stopifnot(observed$aes_params$linewidth == traces$observed_width * pt,
  observed$aes_params$colour == traces$observed_color,
  styled$layers[[1]]$aes_params$linetype == "solid",
  is.null(styled$layers[[1]]$aes_params$colour),
  !is.null(styled$layers[[1]]$mapping$colour))
ggsave(file.path(commandArgs(trailingOnly=TRUE)[[1]], "styled.png"), styled,
  width=80, height=50, units="mm", dpi=72)
"""
    source = tmp_path / "time_series.R"
    source.write_text(script, encoding="utf-8")
    result = subprocess.run(
        ["Rscript", "--vanilla", str(source), str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
