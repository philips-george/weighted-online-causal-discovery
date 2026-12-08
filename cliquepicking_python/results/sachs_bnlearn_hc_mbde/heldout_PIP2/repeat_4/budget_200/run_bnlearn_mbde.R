
suppressPackageStartupMessages(library(bnlearn))

parse_args <- function(args) {
  out <- list()
  for (arg in args) {
    if (grepl("^--", arg)) {
      parts <- strsplit(sub("^--", "", arg), "=", fixed = FALSE)[[1]]
      key <- parts[1]
      value <- paste(parts[-1], collapse = "=")
      out[[key]] <- value
    }
  }
  out
}

get_arg <- function(args, key, default = NULL) {
  if (!is.null(args[[key]])) {
    args[[key]]
  } else {
    default
  }
}

parse_int_map <- function(s) {
  out <- list()

  if (is.null(s) || nchar(s) == 0) {
    return(out)
  }

  pieces <- strsplit(s, ",", fixed = TRUE)[[1]]

  for (piece in pieces) {
    kv <- strsplit(piece, ":", fixed = TRUE)[[1]]

    if (length(kv) != 2) {
      stop(paste("Bad int_map entry:", piece))
    }

    out[[kv[1]]] <- kv[2]
  }

  out
}

args <- parse_args(commandArgs(trailingOnly = TRUE))

train_csv <- get_arg(args, "train_csv")
arcs_csv <- get_arg(args, "arcs_csv")
meta_csv <- get_arg(args, "meta_csv", "")
nodes_arg <- get_arg(args, "nodes")
int_map_arg <- get_arg(args, "int_map")

iss <- as.numeric(get_arg(args, "iss", "1"))
tabu_len <- as.integer(get_arg(args, "tabu", "50"))
maxp <- as.integer(get_arg(args, "maxp", "3"))
seed <- as.integer(get_arg(args, "seed", "1"))
algorithm <- get_arg(args, "algorithm", "hc")

if (is.null(train_csv) || is.null(arcs_csv) || is.null(nodes_arg)) {
  stop("Required arguments: --train_csv=..., --arcs_csv=..., --nodes=...")
}

nodes <- strsplit(nodes_arg, ",", fixed = TRUE)[[1]]
int_map <- parse_int_map(int_map_arg)

train_df <- read.csv(train_csv, stringsAsFactors = FALSE, check.names = FALSE)

missing_nodes <- setdiff(nodes, names(train_df))
if (length(missing_nodes) > 0) {
  stop(paste("Training CSV is missing nodes:", paste(missing_nodes, collapse = ",")))
}

if (!("INT" %in% names(train_df))) {
  stop("Training CSV must contain an INT column.")
}

if (nrow(train_df) == 0) {
  stop("Training CSV has zero rows.")
}

# Sachs variables are three-level discretisations in the bnlearn file.
# Using fixed levels keeps factors consistent across budgets and folds.
for (node in nodes) {
  train_df[[node]] <- factor(train_df[[node]], levels = c(1, 2, 3))
}

train_df$INT <- as.integer(train_df$INT)

EXP_FULL <- vector("list", length(nodes))
names(EXP_FULL) <- nodes

for (node in nodes) {
  EXP_FULL[[node]] <- integer(0)
}

for (code in names(int_map)) {
  node <- int_map[[code]]

  if (node %in% nodes) {
    EXP_FULL[[node]] <- which(train_df$INT == as.integer(code))
  }
}

exp_counts <- sapply(EXP_FULL, length)

# Critical: pass only nonempty entries to bnlearn.
EXP <- EXP_FULL[exp_counts > 0]

num_exp_rows <- length(unique(unlist(EXP, use.names = FALSE)))

if (!is.null(meta_csv) && nchar(meta_csv) > 0) {
  diag_csv <- sub("\\.csv$", "_diagnostics.csv", meta_csv)

  diag_df <- data.frame(
    node = names(exp_counts),
    num_exp_rows = as.integer(exp_counts)
  )

  write.csv(diag_df, diag_csv, row.names = FALSE)
}

message("num_train_rows = ", nrow(train_df))
message("num_exp_rows = ", num_exp_rows)
message("num_active_exp_nodes = ", length(EXP))
message("algorithm = ", algorithm)
message("score candidate = ", ifelse(num_exp_rows > 0, "mbde", "bde"))
message("exp counts:")
print(data.frame(node = names(exp_counts), num_exp_rows = as.integer(exp_counts)))

set.seed(seed)

if (num_exp_rows > 0 && length(EXP) > 0) {
  score_used <- "mbde"

  if (algorithm == "tabu") {
    fit <- tabu(
      train_df[, nodes, drop = FALSE],
      score = "mbde",
      exp = EXP,
      iss = iss,
      tabu = tabu_len,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else if (algorithm == "hc") {
    fit <- hc(
      train_df[, nodes, drop = FALSE],
      score = "mbde",
      exp = EXP,
      iss = iss,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else {
    stop(paste("Unknown algorithm:", algorithm))
  }

} else {
  score_used <- "bde"

  if (algorithm == "tabu") {
    fit <- tabu(
      train_df[, nodes, drop = FALSE],
      score = "bde",
      iss = iss,
      tabu = tabu_len,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else if (algorithm == "hc") {
    fit <- hc(
      train_df[, nodes, drop = FALSE],
      score = "bde",
      iss = iss,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else {
    stop(paste("Unknown algorithm:", algorithm))
  }
}

a <- arcs(fit)

if (is.null(a) || length(a) == 0) {
  a_df <- data.frame(from = character(0), to = character(0))
} else {
  a_df <- as.data.frame(a, stringsAsFactors = FALSE)
  names(a_df) <- c("from", "to")
}

write.csv(a_df, arcs_csv, row.names = FALSE)

if (!is.null(meta_csv) && nchar(meta_csv) > 0) {
  meta_df <- data.frame(
    num_train_rows = nrow(train_df),
    num_experimental_rows = num_exp_rows,
    num_active_exp_nodes = length(EXP),
    score_used = score_used,
    algorithm = algorithm,
    num_arcs = nrow(a_df),
    iss = iss,
    tabu = tabu_len,
    maxp = maxp,
    seed = seed
  )

  write.csv(meta_df, meta_csv, row.names = FALSE)

  exp_counts_df <- data.frame(
    node = names(exp_counts),
    num_exp_rows = as.integer(exp_counts)
  )

  write.csv(
    exp_counts_df,
    sub("\\.csv$", "_exp_counts.csv", meta_csv),
    row.names = FALSE
  )
}
