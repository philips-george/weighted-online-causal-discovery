
suppressPackageStartupMessages(library(bnlearn))

dag <- model2network(
  paste0(
    "[PKC]",
    "[PKA|PKC]",
    "[Raf|PKC:PKA]",
    "[Mek|PKC:PKA:Raf]",
    "[Erk|Mek:PKA]",
    "[Akt|Erk:PKA]",
    "[P38|PKC:PKA]",
    "[Jnk|PKC:PKA]",
    "[Plcg]",
    "[PIP3|Plcg]",
    "[PIP2|Plcg:PIP3]"
  )
)

cp <- cpdag(dag)

directed <- directed.arcs(cp)
undirected <- undirected.arcs(cp)

make_arc_df <- function(a, type) {
  if (is.null(a) || length(a) == 0) {
    return(data.frame(from=character(0), to=character(0), type=character(0)))
  }

  a <- as.data.frame(a, stringsAsFactors = FALSE)
  names(a) <- c("from", "to")
  a$type <- type
  a
}

df <- rbind(
  make_arc_df(directed, "directed"),
  make_arc_df(undirected, "undirected")
)

write.csv(df, "results/sachs_reference_cpdag_edges.csv", row.names = FALSE)

cat("Directed arcs:\n")
print(directed)
cat("\nUndirected arcs:\n")
print(undirected)
