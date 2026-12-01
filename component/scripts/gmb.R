# Geostatistical model-based estimation of biomass (Hunka et al. 2025, Remote Sens. Environ. 318, 114557), after
# Hunka & May's notebooks for Mexico (doi:10.5281/zenodo.14003423, Apache 2.0):
#
#   sqrt(AGBD(s)) = (a + a~(s)) + sum_j (b_j + b~_j(s)) x_j(s) + e(s)
#
# with the intercept and, optionally, every covariate's coefficient varying in space as a Matern field, fitted with
# R-INLA's SPDE approach over a mesh of the region.
#
#   Rscript gmb.R fit <dir>       settings.json, plots.csv (holdout 0/1), boundary.wkt -> model.rds, fit.json
#   Rscript gmb.R predict <dir>   model.rds, grid.csv, members.csv -> points.csv, areas.csv
#
# Coordinates are in metres of an equal-area projection. Predictions are posterior samples on the square-root scale,
# observation noise included, truncated at zero and squared back to Mg/ha.

user_library <- Sys.getenv("R_LIBS_USER")
if (nzchar(user_library) && dir.exists(user_library)) .libPaths(c(user_library, .libPaths()))
suppressPackageStartupMessages({
  library(INLA)
  library(fmesher)
  library(Matrix)
  library(jsonlite)
  library(sf)
})

CHUNK <- 20000

main <- function(args) {
  mode <- args[1]
  directory <- args[2]
  settings <- fromJSON(file.path(directory, "settings.json"))
  set.seed(settings$seed)
  if (mode == "fit") fit_model(directory, settings) else if (mode == "predict") predict_grid(directory, settings)
  else stop("Unknown mode ", mode)
}

fit_model <- function(directory, settings) {
  plots <- read.csv(file.path(directory, "plots.csv"))
  covariates <- settings$covariates
  boundary <- st_as_sfc(readLines(file.path(directory, "boundary.wkt")))
  max_edge <- settings$max_edge
  mesh <- fm_mesh_2d_inla(boundary = list(boundary, st_buffer(boundary, 5 * max_edge)),
                          max.edge = c(max_edge, 3 * max_edge), cutoff = 2 * max_edge / 3,
                          offset = c(max_edge, 5 * max_edge))
  held <- plots$holdout == 1
  training <- plots[!held, ]
  model <- inla_fit(training, covariates, mesh, settings)
  samples <- inla.posterior.sample(settings$samples, model, add.names = FALSE)
  test <- plots[held, ]
  holdout <- if (nrow(test)) holdout_scores(draw(samples, mesh, test, covariates, settings$varying), test$agbd)
  saveRDS(list(model = model, mesh = mesh, covariates = covariates, varying = settings$varying),
          file.path(directory, "model.rds"))
  write_json(summarise(model, mesh, training, test, holdout), file.path(directory, "fit.json"), auto_unbox = TRUE,
             digits = NA, null = "null")
}

inla_fit <- function(training, covariates, mesh, settings) {
  k <- mesh$n
  range <- settings$prior_range
  intercept_field <- inla.spde2.pcmatern(mesh, prior.range = c(range, 0.01), prior.sigma = settings$prior_intercept)
  slope_field <- inla.spde2.pcmatern(mesh, prior.range = c(range, 0.01), prior.sigma = settings$prior_slope)
  A <- fm_basis(mesh, loc = as.matrix(training[, c("x", "y")]))
  fields <- if (settings$varying) covariates else character(0)
  terms <- c("-1", "intercept", covariates, "f(alpha.spat, model = intercept_field)",
             sprintf("f(%s.spat, model = slope_field)", fields))
  formula <- as.formula(paste("response ~", paste(terms, collapse = " + ")))
  projections <- c(list(1), rep(list(1), length(covariates)), list(A),
                   lapply(fields, function(name) Diagonal(x = training[[name]]) %*% A))
  effects <- c(list(intercept = rep(1, nrow(training))), as.list(training[covariates]), list(alpha.spat = 1:k),
               setNames(rep(list(1:k), length(fields)), sprintf("%s.spat", fields)))
  stack <- inla.stack(data = list(response = sqrt(training$agbd)), A = projections, effects = effects)
  environment(formula) <- environment()
  inla(formula, family = "gaussian", data = inla.stack.data(stack),
       control.predictor = list(A = inla.stack.A(stack)),
       control.compute = list(config = TRUE, dic = TRUE, waic = TRUE, cpo = TRUE),
       control.inla = list(int.strategy = "eb"))
}

predict_grid <- function(directory, settings) {
  fitted <- readRDS(file.path(directory, "model.rds"))
  grid <- read.csv(file.path(directory, "grid.csv"))
  members <- read.csv(file.path(directory, "members.csv"))
  areas <- max(members$area)
  membership <- sparseMatrix(i = members$area, j = members$point, x = 1, dims = c(areas, nrow(grid)))
  samples <- inla.posterior.sample(settings$samples, fitted$model, add.names = FALSE)
  area_sums <- matrix(0, areas, length(samples))
  points <- data.frame(mean = numeric(nrow(grid)), sd = numeric(nrow(grid)))
  for (start in seq(1, nrow(grid), by = CHUNK)) {
    rows <- start:min(start + CHUNK - 1, nrow(grid))
    agbd <- draw(samples, fitted$mesh, grid[rows, ], fitted$covariates, fitted$varying)
    points$mean[rows] <- rowMeans(agbd)
    points$sd[rows] <- apply(agbd, 1, sd)
    area_sums <- area_sums + as.matrix(membership[, rows, drop = FALSE] %*% agbd)
  }
  area_means <- area_sums / Matrix::rowSums(membership)
  write.csv(points, file.path(directory, "points.csv"), row.names = FALSE)
  write.csv(data.frame(area = seq_len(areas), points = Matrix::rowSums(membership), mean = rowMeans(area_means),
                       sd = apply(area_means, 1, sd), q025 = apply(area_means, 1, quantile, 0.025),
                       q975 = apply(area_means, 1, quantile, 0.975)),
            file.path(directory, "areas.csv"), row.names = FALSE)
}

# Posterior samples of AGBD (Mg/ha) at the rows of `at`, one column per sample of the model.
draw <- function(samples, mesh, at, covariates, varying) {
  A <- fm_basis(mesh, loc = as.matrix(at[, c("x", "y")]))
  names <- rownames(samples[[1]]$latent)
  latent <- vapply(samples, function(s) s$latent[, 1], numeric(length(names)))
  pick <- function(effect) latent[startsWith(names, paste0(effect, ":")), , drop = FALSE]
  n <- nrow(at)
  eta <- matrix(pick("intercept"), n, length(samples), byrow = TRUE) + as.matrix(A %*% pick("alpha.spat"))
  for (name in covariates) {
    x <- at[[name]]
    eta <- eta + outer(x, pick(name)[1, ])
    if (varying) eta <- eta + x * as.matrix(A %*% pick(paste0(name, ".spat")))
  }
  precision <- vapply(samples, function(s) s$hyperpar[["Precision for the Gaussian observations"]], numeric(1))
  eta <- eta + matrix(rnorm(length(eta), sd = rep(1 / sqrt(precision), each = n)), n)
  pmax(eta, 0)^2
}

holdout_scores <- function(agbd, observed) {
  predicted <- rowMeans(agbd)
  lower <- apply(agbd, 1, quantile, 0.025)
  upper <- apply(agbd, 1, quantile, 0.975)
  list(plots = length(observed),
       r2 = 1 - sum((predicted - observed)^2) / sum((observed - mean(observed))^2),
       rmse = sqrt(mean((predicted - observed)^2)),
       bias = mean(predicted - observed),
       coverage = mean(observed >= lower & observed <= upper),
       predicted = predicted, lower = lower, upper = upper)
}

summarise <- function(model, mesh, training, test, holdout) {
  rows <- function(summary) {
    data.frame(name = rownames(summary), mean = summary$mean, sd = summary$sd,
               q025 = summary$`0.025quant`, q975 = summary$`0.975quant`, row.names = NULL)
  }
  pit <- model$cpo$pit[seq_len(nrow(training))]
  list(training = nrow(training), holdout_plots = nrow(test), mesh_nodes = mesh$n,
       fixed = rows(model$summary.fixed), hyperparameters = rows(model$summary.hyperpar),
       dic = model$dic$dic, waic = model$waic$waic,
       pit = as.integer(table(cut(pit, seq(0, 1, 0.1), include.lowest = TRUE))),
       holdout = holdout)
}

main(commandArgs(trailingOnly = TRUE))
