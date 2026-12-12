# Compare the baseline and perturbed ensembles of one stochastic scenario set.
#
# Reads the retained daily series and changes nothing in them. Members and
# labels are chosen by blueearth_cst/experiment/perturbation_figures.py, which
# writes the request this script takes as its only argument.
#
# weathergenr draws precipitation and temperature side by side for one set of
# scenarios. Each figure here shows the precipitation levels in panel a) and
# the temperature levels in panel b), so it joins panel a) of the
# precipitation draw to panel b) of the temperature draw.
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

# Keep one variable's panel of a weathergenr figure. weathergenr places the
# legend from the precipitation values, so it is placed again from this
# variable's values (an internal of the pinned weathergenr 2.2.1).
one_panel <- function(plot, variable, log_x) {
  keep <- function(data) {
    if (!is.data.frame(data) || is.null(data$variable)) {
      return(data)
    }
    data <- data[data$variable == variable, , drop = FALSE]
    data$variable <- droplevels(data$variable)
    data
  }
  layers <- lapply(plot$layers, function(layer) {
    copy <- ggplot2::ggproto(NULL, layer)
    copy$data <- keep(layer$data)
    copy
  })
  # The old headroom row belongs to the precipitation legend.
  plot$layers <- Filter(function(layer) !inherits(layer$geom, "GeomBlank"), layers)
  plot$data <- keep(plot$data)
  legend_data <- plot$data
  legend_data$variable <- factor("precip")
  legend <- weathergenr:::.perturbation_inside_legend(legend_data, 90, log_x = log_x)
  # A crowded corner adds a blank headroom row, labelled "precip" like the data
  # it came from; label it back so it extends this panel instead of adding one.
  if (!is.null(legend[[1L]])) {
    legend[[1L]]$data$variable <- factor(variable)
  }
  plot + legend
}

# Scenario colours from the diverging change-map palettes (colors.yml): no
# change at the pale centre, the group's largest change at the palette end.
# The four palest classes on each side are skipped so that the smallest change
# still reads against white. A request without changes keeps the defaults.
change_colors <- function(axis, changes) {
  if (!any(changes != 0)) {
    return(NULL)
  }
  palette <- unlist(yaml::read_yaml("config/plotting/colors.yml")$ipcc_ar6_diverging[[axis]])
  centre <- (length(palette) + 1L) / 2
  skip <- 4L
  steps <- skip + round((centre - 1L - skip) * abs(changes) / max(abs(changes)))
  palette[centre + sign(changes) * steps]
}

baseline <- lapply(request$baseline, read_basin_mean)
style <- cst_perturbation_style()
dpi <- yaml::read_yaml("config/plotting/style.yml")$page$raster_dpi
dir.create(request$output_dir, recursive = TRUE, showWarnings = FALSE)

drawn <- list()
for (group in request$groups) {
  labels <- vapply(group$scenarios, `[[`, character(1), "label")
  log_row("Comparing ", length(labels), " ", group$axis, " level(s) with the baseline: ",
          gsub("°C", "degC", paste(labels, collapse = "; "), fixed = TRUE))
  scenarios <- lapply(group$scenarios, function(scenario) {
    lapply(scenario$series, read_basin_mean)
  })
  names(scenarios) <- labels
  changes <- vapply(group$scenarios, function(scenario) {
    if (is.null(scenario$change)) 0 else as.numeric(scenario$change)
  }, numeric(1))
  group_style <- style
  group_style$ensemble_palette <- change_colors(group$axis, changes)
  drawn[[group$axis]] <- withCallingHandlers(
    weathergenr::plot_perturbation_ensemble(baseline, scenarios, dates, plot_style = group_style),
    message = function(m) {
      log_row(trimws(conditionMessage(m)))
      invokeRestart("muffleMessage")
    }
  )
}

# Both draws share the baseline, so both panels show the same realization. An
# axis without levels leaves its panel out.
axes <- intersect(c("precip", "temp"), names(drawn))
for (id in unique(unlist(lapply(drawn, names)))) {
  panels <- Filter(Negate(is.null), lapply(axes, function(axis) {
    plot <- drawn[[axis]][[id]]
    if (!is.null(plot)) one_panel(plot, axis, log_x = id == "perturbation_return_levels")
  }))
  figure <- patchwork::wrap_plots(panels, nrow = 1L)
  attr(figure, "weathergenr_text_size") <- attr(panels[[1]], "weathergenr_text_size")
  weathergenr::export_weather_plot(
    figure, file.path(request$output_dir, paste0(id, ".png")),
    width = 90 * length(panels), height = 80, dpi = dpi
  )
}
log_row("Perturbation figures saved: ", request$output_dir)
