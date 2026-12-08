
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
  if (!is.null(args[[key]])) args[[key]] else default
}

args <- parse_args(commandArgs(trailingOnly = TRUE))

data_csv <- get_arg(args, "data_csv")
out_csv <- get_arg(args, "out_csv")
n <- as.integer(get_arg(args, "n"))
k <- as.integer(get_arg(args, "k"))
maxp <- as.integer(get_arg(args, "maxp", as.character(k)))
optimized <- as.logical(get_arg(args, "optimized", "TRUE"))

if (is.null(data_csv) || is.null(out_csv) || is.na(n) || is.na(k)) {
  stop("Required arguments: --data_csv, --out_csv, --n, --k")
}

t0 <- proc.time()[["elapsed"]]

df <- read.csv(data_csv, check.names = FALSE)

t_read <- proc.time()[["elapsed"]]

nodes <- names(df)

if (length(nodes) != n) {
  stop(paste("Expected", n, "columns but found", length(nodes)))
}

# Construct blacklist: all ordered pairs except self-pairs and edges in
# the k-th power path skeleton. This gives bnlearn the same skeleton-level
# restriction as the CPDAG supplied to RWM.
from_idx <- rep(seq_len(n), each = n)
to_idx <- rep(seq_len(n), times = n)

is_self <- from_idx == to_idx
is_allowed_skeleton_arc <- abs(from_idx - to_idx) <= k & !is_self

black_idx <- which(!is_self & !is_allowed_skeleton_arc)

blacklist <- data.frame(
  from = nodes[from_idx[black_idx]],
  to = nodes[to_idx[black_idx]],
  stringsAsFactors = FALSE
)

t_blacklist <- proc.time()[["elapsed"]]

fit <- hc(
  df,
  score = "bic-g",
  blacklist = blacklist,
  maxp = maxp,
  optimized = optimized,
  debug = FALSE
)

t_hc <- proc.time()[["elapsed"]]

a <- arcs(fit)
num_arcs <- ifelse(is.null(a), 0, nrow(a))

out <- data.frame(
  status = "ok",
  n = n,
  k = k,
  num_rows = nrow(df),
  num_blacklist_arcs = nrow(blacklist),
  num_learned_arcs = num_arcs,
  read_data_sec = t_read - t0,
  blacklist_sec = t_blacklist - t_read,
  hc_fit_sec = t_hc - t_blacklist,
  total_bnlearn_sec = t_hc - t0,
  optimized = optimized,
  maxp = maxp
)

write.csv(out, out_csv, row.names = FALSE)
