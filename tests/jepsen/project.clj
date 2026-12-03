(defproject jepsen.falkordb "0.1.0-SNAPSHOT"
  :description "Jepsen tests for FalkorDB's MVCC: Elle list-append over GRAPH.QUERY, with index, pause and kill faults"
  :main jepsen.falkordb.core
  :dependencies [[org.clojure/clojure "1.12.0"]
                 [jepsen "0.3.16"]
                 [redis.clients/jedis "6.0.0" :exclusions [org.slf4j/slf4j-api]]
                 [org.slf4j/slf4j-api "2.0.17"]]
  :jvm-opts ["-Xmx8g" "-Djava.awt.headless=true"]
  :repl-options {:init-ns jepsen.falkordb.core})
