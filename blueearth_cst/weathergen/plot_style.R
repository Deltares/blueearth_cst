# Translate presentation tokens after scientific identity resolution.
read_cst_weather_style <- function(root = "config/plotting") {
  style <- yaml::read_yaml(file.path(root, "style.yml"))
  colors <- yaml::read_yaml(file.path(root, "colors.yml"))
  weather <- yaml::read_yaml(file.path(root, "weathergenr.yml"))
  fonts <- style$charts$fonts
  list(
    theme = ggplot2::theme(
      text = ggplot2::element_text(size = fonts$label,
        family = style$charts$rcparams[["font.family"]]),
      axis.title = ggplot2::element_text(size = fonts$label,
        colour = colors$neutral$ink),
      axis.text = ggplot2::element_text(size = fonts$tick,
        colour = colors$neutral$muted),
      strip.text = ggplot2::element_text(size = fonts$label),
      plot.title = ggplot2::element_blank(),
      plot.subtitle = ggplot2::element_blank(),
      legend.text = ggplot2::element_text(size = fonts$note),
      panel.grid.major = ggplot2::element_line(colour = colors$neutral$grid),
      panel.grid.major.y = ggplot2::element_line(colour = colors$neutral$grid),
      panel.grid.minor = ggplot2::element_blank(),
      axis.ticks = ggplot2::element_line(colour = colors$neutral$axis)
    ),
    colors = c(observed = colors$default_cycle[[colors$evaluation$observed]],
      simulated = weather$colors$simulated, reference = weather$colors$reference)
  )
}

export_cst_weather_plots <- function(run, output_dir, root = "config/plotting") {
  style <- yaml::read_yaml(file.path(root, "style.yml"))
  weather <- yaml::read_yaml(file.path(root, "weathergenr.yml"))
  plot_style <- read_cst_weather_style(root)
  plots <- c(run$gen_output$plots, unclass(run$evaluation))
  if (length(plots) == 0L || is.null(names(plots)) || anyDuplicated(names(plots))) {
    stop("Weather diagnostics must have nonempty, unique plot IDs.")
  }
  filenames <- c(crossgrid = "crossgrid_correlations",
    intergrid = "intergrid_correlations",
    precip_cond_cor = "precip_conditional_correlations")
  layout <- weather$panel_layout
  layout$preferred_columns <- as.integer(unlist(layout$preferred_columns))
  layout$dpi <- style$page$raster_dpi
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  for (id in names(plots)) {
    effective <- plot_style
    temporal <- id %in% c("annual_precip", "warm_annual_precip", "monthly_cycle")
    if (temporal) {
      effective$colors[["observed"]] <- yaml::read_yaml(
        file.path(root, "colors.yml"))$neutral$time_series_observed
    }
    # Drawn over a gray band, so it takes the darker colour of the annual traces.
    if (id == "monthly_cycle") {
      effective$colors[["observed"]] <- weather$traces$observed_color
    }
    if (id == "obs_power_spectra") {
      effective$colors[["observed"]] <- weather$colors$wavelet_observed
    }
    # A two-panel figure takes the wide figures' canvas (weathergenr.yml).
    panels <- nrow(attr(plots[[id]], "weathergenr_panel_layout")$cells)
    effective_layout <- layout
    if (identical(panels, 2L)) {
      effective_layout[names(weather$two_panel_layout)] <- weather$two_panel_layout
    }
    p <- weathergenr::style_weather_plot(plots[[id]], id,
      plot_style = effective, panel_layout = effective_layout)
    if (temporal) {
      p <- style_cst_time_series(p, style$charts$time_series,
        effective$colors[["observed"]], root)
    }
    stem <- if (id %in% names(filenames)) filenames[[id]] else id
    # The page of the component maps follows from the shape of the domain.
    native <- !is.null(attr(p, "weathergenr_panel_layout")) || id == "warm_annual_components"
    height <- style$charts$heights$single
    weathergenr::export_weather_plot(p,
      file.path(output_dir, paste0(stem, ".png")),
      # The wavelet field and its spectrum read best narrower than the page.
      width = if (native) NULL else if (id == "obs_power_spectra") style$charts$widths$mid else style$page$figure_width_mm,
      height = if (native) NULL else height,
      dpi = style$page$raster_dpi)
    plots[[id]] <- p
  }
  invisible(plots)
}

# Apply the shared template after native styling; keep the data.
style_cst_time_series <- function(plot, tokens, observed_color,
                                  root = "config/plotting") {
  pt_to_mm <- 25.4 / 72.27
  if (inherits(plot, "patchwork")) {
    plot$patches$plots <- lapply(plot$patches$plots, function(panel) {
      style_cst_time_series(panel, tokens, observed_color, root)
    })
  }
  # Each stochastic trace takes its own categorical colour; the historical
  # record is drawn darker and heavier above them (weathergenr.yml traces).
  traces <- yaml::read_yaml(file.path(root, "weathergenr.yml"))$traces
  cycle <- yaml::read_yaml(file.path(root, "colors.yml"))$default_cycle
  palette <- unname(unlist(cycle[unlist(traces$palette)]))
  on_top <- logical(length(plot$layers))
  labelled <- FALSE
  for (i in seq_along(plot$layers)) {
    # Copy the layer so the source plot keeps its styling. A ggproto(NULL, layer)
    # child recurses without bound when ggplot2 4 (S7) builds the plot.
    source_layer <- plot$layers[[i]]
    layer <- rlang::env_clone(source_layer)
    class(layer) <- class(source_layer)
    if (inherits(layer$geom, "GeomLine")) {
      # A legend names its lines with a constant, such as aes(colour = "Observed").
      label <- layer$mapping$colour
      if (rlang::is_quosure(label)) label <- rlang::quo_get_expr(label)
      labelled <- labelled || is.character(label)
      observed <- identical(layer$aes_params$colour, observed_color) ||
        identical(label, "Observed")
      layer$mapping$linetype <- NULL
      layer$aes_params$linetype <- "solid"
      layer$aes_params$linewidth <- pt_to_mm * if (observed) {
        traces$observed_width
      } else {
        tokens$line_width
      }
      on_top[[i]] <- observed
      # A labelled line keeps the figure's own scale, so that its legend agrees.
      if (observed && !is.character(label)) {
        layer$aes_params$colour <- traces$observed_color
      } else if (!is.null(label) && !is.character(label)) {
        layer$aes_params$alpha <- traces$opacity
      }
    } else if (inherits(layer$geom, "GeomPoint")) {
      layer$aes_params$size <- tokens$marker_size * pt_to_mm
    }
    plot$layers[[i]] <- layer
  }
  plot$layers <- c(plot$layers[!on_top], plot$layers[on_top])
  colors <- yaml::read_yaml(file.path(root, "colors.yml"))$neutral
  if (!labelled) {
    plot <- suppressMessages(plot + ggplot2::scale_colour_manual(
      values = rep_len(palette, 64L), guide = "none"))
  }
  plot + ggplot2::theme(
    panel.grid.major.x = ggplot2::element_blank(),
    panel.grid.minor = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_line(
      colour = grDevices::adjustcolor(colors$time_series_grid,
        alpha.f = tokens$grid_alpha),
      linewidth = tokens$grid_width * pt_to_mm)
  )
}

# The shared weather theme for weathergenr's perturbation comparisons. Their
# lines, bands and scenario colours stay native: the baseline's white edge and
# heavier line keep it readable above up to eight scenarios.
cst_perturbation_style <- function(root = "config/plotting") {
  tokens <- yaml::read_yaml(file.path(root, "style.yml"))$charts$time_series
  colors <- yaml::read_yaml(file.path(root, "colors.yml"))$neutral
  style <- read_cst_weather_style(root)
  style$theme <- style$theme + ggplot2::theme(
    panel.grid.major.x = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_line(
      colour = grDevices::adjustcolor(colors$time_series_grid, alpha.f = tokens$grid_alpha),
      linewidth = tokens$grid_width * 25.4 / 72.27)
  )
  style
}
