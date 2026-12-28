/-
# algo_udf

Models and proofs for the `algo.*` procedures (`graph/src/runtime/functions/algo_procedures.rs`)
and the JavaScript UDF layer (`graph/src/udf/`).
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import AlgoUdf.Value
import AlgoUdf.Config
import AlgoUdf.Compact
import AlgoUdf.Paths
import AlgoUdf.MsfFlow
import AlgoUdf.Marshal
import AlgoUdf.MarshalThm
import AlgoUdf.MarshalCap
import AlgoUdf.Repo
import AlgoUdf.Neighbors
import AlgoUdf.Graph
import AlgoUdf.DijkstraModel
import AlgoUdf.DijkstraInv
import AlgoUdf.Dijkstra
import AlgoUdf.BfsModel
import AlgoUdf.BfsBound
import AlgoUdf.Dfs
import AlgoUdf.DfsSound
import AlgoUdf.DfsComplete
import AlgoUdf.DfsExplore
import AlgoUdf.DfsResult
import AlgoUdf.PathDispatch
import AlgoUdf.PathSeed
import AlgoUdf.AlgoGlue
import AlgoUdf.AlgoBfsReg
import AlgoUdf.UdfTraverse
import AlgoUdf.UdfClasses
import AlgoUdf.UdfNodeView
import AlgoUdf.UdfContext
import AlgoUdf.UdfGlobals
import AlgoUdf.UdfRepoOps
import AlgoUdf.Betweenness
import AlgoUdf.CostProp
import AlgoUdf.LagContract
import AlgoUdf.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/runtime/functions/algo_procedures.rs `extract_vector_f64` [AXIOMATISED] GrB_Vector_extractTuples_FP64: (index,value) pairs
-- RUST graph/src/runtime/functions/algo_procedures.rs `extract_vector_i64` [AXIOMATISED] GrB_Vector_extractTuples_INT64: (index,value) pairs
-- RUST graph/src/runtime/functions/algo_procedures.rs `build_bool_pattern` [AXIOMATISED] GxB_Matrix_build_Scalar iso build, duplicates collapse
