# Compare the baseline and perturbed ensembles of one stochastic scenario set.
#
# Reads the retained daily series and changes nothing in them. Members and
# labels are chosen by blueearth_cst/experiment/perturbation_figures.py, which
# writes the request this script takes as its only argument.
source("./blueearth_cst/weathergen/global.R")
source("./blueearth_cst/weathergen/member_helpers.R")
source("./blueearth_cst/weathergen/plot_style.R")

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("plot_perturbations.R expects 1 arg: <request_json>")
}
# JSON is YAML, so no further package is needed.
request <- yaml::read_yaml(args[[1]])
basin_cells <- utils::read.csv(request$basin_cells)

# One basin-mean series per member. weathergenr averages the cells first anyway,
# so handing it the mean as a single cell gives the same figures and keeps a
# large grid out of memory. Only basin cells count: the series also cover the
# climate grid's buffer around the basin.
dates <- NULL
read_basin_mean <- function(path) {
  nc <- weathergenr::read_netcdf(path, keep_leap_day = FALSE)
  if (is.null(dates)) {
    dates <<- nc$date
  } else if (!identical(dates, nc$date)) {
    stop("Scenario series do not share one daily axis: ", path)
  }
  cells <- subset_basin_cells(nc, basin_cells, source_label = path)$data
  variables <- intersect(c("precip", "temp", "temp_max"), names(cells[[1]]))
  means <- lapply(variables, function(variable) {
    rowMeans(do.call(cbind, lapply(cells, `[[`, variable)))
  })
  list(as.data.frame(stats::setNames(means, variables)))
}

baseline <- lapply(request$baseline, read_basin_mean)
style <- cst_perturbation_style()
dpi <- yaml::read_yaml("config/plotting/style.yml")$page$raster_dpi
dir.create(request$output_dir, recursive = TRUE, showWarnings = FALSE)

for (group in request$groups) {
  labels <- vapply(group$scenarios, `[[`, character(1), "label")
  log_row("Comparing ", length(labels), " ", group$axis, " level(s) with the baseline: ",
          gsub("\u00B0C", "degC", paste(labels, collapse = "; "), fixed = TRUE))
  scenarios <- lapply(group$scenarios, function(scenario) {
    lapply(scenario$series, read_basin_mean)
  })
  names(scenarios) <- labels
  plots <- withCallingHandlers(
    weathergenr::plot_perturbation_ensemble(baseline, scenarios, dates, plot_style = style),
    message = function(m) {
      log_row(trimws(conditionMessage(m)))
      invokeRestart("muffleMessage")
    }
  )
  for (id in names(plots)) {
    name <- sub("^perturbation_", paste0("perturbation_", group$axis, "_"), id)
    weathergenr::export_weather_plot(
      plots[[id]], file.path(request$output_dir, paste0(name, ".png")), dpi = dpi
    )
  }
}
log_row("Perturbation figures saved: ", request$output_dir)
