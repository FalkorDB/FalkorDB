(ns jepsen.falkordb.core
  "Jepsen tests of FalkorDB's MVCC, on one local server.

  Workload: Elle list-append. Every transaction is ONE Cypher query: an append is
  a MERGE that extends a node's list property, a read is an OPTIONAL MATCH that
  returns it, chained with WITH so each micro-op sees the ones before it. Reads-
  only transactions go through GRAPH.RO_QUERY (the snapshot-read path); others
  through GRAPH.QUERY, a fraction of them inside MULTI/EXEC so they run inline on
  the main thread and overtake the queued writers (the re-run path). Elle checks
  the history for strict serializability.

  The server is a local process (--server, --module), or a published image run
  in Docker (--image), which is what CI runs.

  Faults (--faults, comma-separated):
    index  create and drop a Range index on the key (builds beside writers, reads
           served by it once built) and a Fulltext index (turns the write lock on
           and off), with GRAPH.DEBUG INDEX_BUILD making builds take many batches
    pause  SIGSTOP / SIGCONT the server (docker pause / unpause)
    kill   kill -9 and restart it (docker kill / start); with appendfsync
           always, every acknowledged write must survive"
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.java.shell :refer [sh]]
            [clojure.string :as str]
            [clojure.tools.logging :refer [info warn]]
            [jepsen [checker :as checker]
                    [cli :as cli]
                    [client :as client]
                    [db :as db]
                    [generator :as gen]
                    [nemesis :as n]
                    [tests :as tests]]
            [jepsen.checker.timeline :as timeline]
            [jepsen.history :as h]
            [jepsen.nemesis.combined :as nc]
            [jepsen.tests.cycle.append :as append])
  (:import (java.util List)
           (redis.clients.jedis Jedis Transaction)
           (redis.clients.jedis.commands ProtocolCommand)
           (redis.clients.jedis.exceptions JedisConnectionException
                                           JedisDataException)))

;; ---------------------------------------------------------------------------
;; Commands

(defn- command [^String name]
  (reify ProtocolCommand
    (getRaw [_] (.getBytes name "UTF-8"))))

(def graph-query    (command "GRAPH.QUERY"))
(def graph-ro-query (command "GRAPH.RO_QUERY"))
(def graph-debug    (command "GRAPH.DEBUG"))

(def graph-name "jepsen")

(defn- s [x] (if (bytes? x) (String. ^bytes x "UTF-8") x))

(defn connect ^Jedis [test]
  (doto (Jedis. "127.0.0.1" (int (:port test)) (int 5000))
    (.connect)))

(defn send! [^Jedis j cmd & args]
  (.sendCommand j ^ProtocolCommand cmd ^"[Ljava.lang.String;" (into-array String args)))

(defn rows
  "The rows of a GRAPH.QUERY reply (header, rows, stats; or stats only)."
  [^List reply]
  (if (= 3 (.size reply)) (vec (.get reply 1)) []))

;; ---------------------------------------------------------------------------
;; Local server

(defn- pid [^Process p] (.pid p))

(defn- wait-ready [test]
  (loop [tries 600]
    (let [ok (try (with-open [j (connect test)]
                    (= "PONG" (.ping j)))
                  (catch Exception _ false))]
      (cond ok true
            (zero? tries) (throw (ex-info "server did not come up" {}))
            :else (do (Thread/sleep 50) (recur (dec tries)))))))

(defn- configure! [test]
  ;; Process state, so again after every restart.
  (with-open [j (connect test)]
    (send! j graph-debug "INDEX_BUILD"
           (str (:build-batch test)) (str (:build-delay-ms test)))))

(defn- wait-loaded
  "Waits until the server answers queries: a restarted one may still be loading
  its AOF."
  [test]
  (wait-ready test)
  (loop [tries 2400]
    (when-not (pos? tries)
      (throw (ex-info "Server still loading its AOF after 120 s" {:port (:port test)})))
    (when-not (try (with-open [j (connect test)]
                     (send! j graph-ro-query graph-name "RETURN 1") true)
                   (catch JedisDataException e
                     (not (re-find #"LOADING" (str (.getMessage e))))))
      (Thread/sleep 50)
      (recur (dec tries)))))

(defrecord LocalServer [proc]
  db/DB
  (setup! [this test node]
    (let [dir (io/file (:data-dir test))]
      (sh "rm" "-rf" (.getPath dir))
      (.mkdirs dir))
    (db/start! this test node))

  (teardown! [this test node]
    (when-let [p @proc]
      (.destroyForcibly ^Process p)
      (.waitFor ^Process p)))

  db/Kill
  (start! [this test node]
    (if (some-> @proc (.isAlive))
      :already-running
      (let [dir (:data-dir test)
            pb  (doto (ProcessBuilder.
                       ^List [(:server test)
                              "--port" (str (:port test))
                              "--bind" "127.0.0.1"
                              "--dir" dir
                              "--save" ""
                              "--appendonly" "yes"
                              "--appendfsync" "always"
                              "--enable-debug-command" "yes"
                              "--logfile" "server.log"
                              "--loadmodule" (:module test)])
                  (.redirectErrorStream true)
                  (.redirectOutput (io/file dir "stdout.log")))]
        (reset! proc (.start pb))
        (wait-loaded test)
        (configure! test)
        :started)))

  (kill! [this test node]
    (when-let [p @proc]
      (sh "kill" "-9" (str (pid p)))
      (.waitFor ^Process p)
      :killed))

  db/Pause
  (pause!  [this test node]
    (when-let [p @proc] (sh "kill" "-STOP" (str (pid p))) :paused))
  (resume! [this test node]
    (when-let [p @proc] (sh "kill" "-CONT" (str (pid p))) :resumed)))

(defn local-server [] (LocalServer. (atom nil)))

;; A published image (--image), which is what CI runs, so what is tested is what
;; ships. The image's entrypoint execs the server as PID 1, so `docker kill` is a
;; kill -9 of the server and `docker pause` freezes it as SIGSTOP does. The data
;; lives in a volume, so a killed container restarts from its AOF.

(def container "jepsen-falkordb")
(def volume    "jepsen-falkordb-data")

(defn- docker! [& args]
  (let [{:keys [exit out err]} (apply sh "docker" args)]
    (when-not (zero? exit)
      (throw (ex-info (str "docker " (str/join " " args) ": " err) {:exit exit})))
    (str/trim out)))

(defrecord DockerServer []
  db/DB
  (setup! [this test node]
    (let [dir (io/file (:data-dir test))]
      (sh "rm" "-rf" (.getPath dir))
      (.mkdirs dir))
    (sh "docker" "rm" "-f" container)
    (sh "docker" "volume" "rm" "-f" volume)
    (docker! "run" "-d" "--name" container
             "-p" (str "127.0.0.1:" (:port test) ":6379")
             "-v" (str volume ":/var/lib/falkordb/data")
             "-e" "BROWSER=0"
             ;; run.sh gives VALKEY_ARGS to a Redis image too, when REDIS_ARGS is unset
             "-e" "VALKEY_ARGS=--appendonly yes --appendfsync always --enable-debug-command yes"
             (:image test))
    (wait-loaded test)
    (configure! test))

  (teardown! [this test node]
    ;; Jepsen tears down before setup too, when there is no container yet.
    (let [{:keys [exit out err]} (sh "docker" "logs" container)]
      (when (zero? exit)
        (let [f (io/file (:data-dir test) "server.log")]
          (io/make-parents f)
          (spit f (str out err)))))
    (sh "docker" "rm" "-f" container)
    (sh "docker" "volume" "rm" "-f" volume))

  db/Kill
  (start! [this test node]
    (if (= "true" (docker! "inspect" "-f" "{{.State.Running}}" container))
      :already-running
      (do (docker! "start" container)
          (wait-loaded test)
          (configure! test)
          :started)))

  (kill! [this test node]
    (docker! "kill" container)
    :killed)

  db/Pause
  (pause!  [this test node] (docker! "pause" container) :paused)
  (resume! [this test node] (docker! "unpause" container) :resumed))

;; ---------------------------------------------------------------------------
;; Transactions as Cypher

(defn txn->cypher
  "One query running `txn`'s micro-ops in order. Key and value are integers."
  [txn]
  (let [clauses (map-indexed
                 (fn [i [f k v]]
                   (case f
                     :append (format (str "MERGE (a%d:K {k: %d}) ON CREATE SET a%d.l = [%d] "
                                          "ON MATCH SET a%d.l = a%d.l + [%d] WITH *")
                                     i k i v i i v)
                     :r      (format "OPTIONAL MATCH (a%d:K {k: %d}) WITH *, a%d.l AS r%d"
                                     i k i i)))
                 txn)
        reads   (keep-indexed (fn [i [f]] (when (= f :r) (str "r" i))) txn)]
    (str (str/join " " clauses)
         " RETURN " (if (seq reads) (str/join ", " reads) "1"))))

(defn- parse-list [v]
  (when v (vec (edn/read-string (s v)))))

(defn- fill-reads
  "Fills `txn`'s reads from the one result row."
  [txn row]
  (let [vals (atom (seq row))]
    (mapv (fn [[f k v :as mop]]
            (if (= f :r)
              (let [x (first @vals)]
                (swap! vals next)
                [f k (or (parse-list x) [])])
              mop))
          txn)))

(defn- read-only? [txn] (every? (comp #{:r} first) txn))

;; ---------------------------------------------------------------------------
;; Client

(defn- run-txn [^Jedis j test txn]
  (let [q (txn->cypher txn)]
    (cond
      (read-only? txn)
      (send! j graph-ro-query graph-name q)

      (< (rand) (:multi-fraction test))
      (let [^Transaction t (.multi j)
            _              (.sendCommand t ^ProtocolCommand graph-query
                                         ^"[Ljava.lang.String;" (into-array String [graph-name q]))
            res            (.exec t)
            r              (first res)]
        (if (instance? Throwable r) (throw r) r))

      :else
      (send! j graph-query graph-name q))))

(defrecord Client [conn]
  client/Client
  (open! [this test node]
    (Client. (atom nil)))

  (setup! [this test])

  (invoke! [this test op]
    (try
      (let [j (or @conn (reset! conn (connect test)))]
        (case (:f op)
          :txn
          (let [txn   (:value op)
                reply (run-txn j test txn)
                rs    (rows reply)]
            (if (= 1 (count rs))
              (assoc op :type :ok, :value (fill-reads txn (first rs)))
              ;; More than one row: a key matched more than one node.
              (assoc op :type :info, :error [:rows (count rs)])))

          :stats
          (let [flat (send! j graph-debug "MVCC_STATS")]
            (assoc op :type :ok,
                   :value (into (sorted-map)
                                (map (fn [[k v]] [(keyword (s k)) v]))
                                (partition 2 flat))))

          :dups
          (let [rs (rows (send! j graph-ro-query graph-name
                                (str "MATCH (n:K) WITH n.k AS k, count(n) AS c "
                                     "WHERE c > 1 RETURN k, c")))]
            (assoc op :type :ok, :value (mapv vec rs)))))
      (catch JedisDataException e
        ;; An error reply: the query aborted and published nothing.
        (assoc op :type :fail, :error [:server (.getMessage e)]))
      (catch JedisConnectionException e
        (when-let [j @conn] (try (.close ^Jedis j) (catch Exception _)))
        (reset! conn nil)
        (assoc op
               :type  (if (and (= :txn (:f op)) (not (read-only? (:value op)))) :info :fail)
               :error [:conn (.getMessage e)]))))

  (teardown! [this test])

  (close! [this test]
    (when-let [j @conn] (.close ^Jedis j))))

;; ---------------------------------------------------------------------------
;; Index fault

(def index-ops
  {:range-on     "CREATE INDEX FOR (n:K) ON (n.k)"
   :range-off    "DROP INDEX FOR (n:K) ON (n.k)"
   :fulltext-on  "CREATE FULLTEXT INDEX FOR (n:K) ON (n.s)"
   :fulltext-off "DROP FULLTEXT INDEX FOR (n:K) ON (n.s)"
   ;; A second Fulltext field. Created while the one on `s` is there it is added to that
   ;; index, whose spec the versions before share; dropped, the index gets a new spec. Created
   ;; while it is not, it is an index of its own.
   :fulltext-field-on  "CREATE FULLTEXT INDEX FOR (n:K) ON (n.t)"
   :fulltext-field-off "DROP FULLTEXT INDEX FOR (n:K) ON (n.t)"})

(defn index-nemesis []
  (reify
    n/Reflection
    (fs [_] (set (keys index-ops)))

    n/Nemesis
    (setup! [this test] this)
    (invoke! [this test op]
      (assoc op :value
             (try (with-open [j (connect test)]
                    (send! j graph-query graph-name (index-ops (:f op)))
                    :done)
                  (catch JedisDataException e [:error :server (.getMessage e)])
                  (catch Exception e [:error :conn (.getMessage e)]))))
    (teardown! [this test])))

(defn index-package [opts]
  {:nemesis         (index-nemesis)
   :generator       (->> (gen/mix [(gen/repeat {:type :info, :f :range-on})
                                   (gen/repeat {:type :info, :f :range-off})
                                   (gen/repeat {:type :info, :f :fulltext-on})
                                   (gen/repeat {:type :info, :f :fulltext-off})
                                   (gen/repeat {:type :info, :f :fulltext-field-on})
                                   (gen/repeat {:type :info, :f :fulltext-field-off})])
                         (gen/stagger (:index-interval opts)))
   :final-generator nil
   :perf            #{{:name "index", :fs (set (keys index-ops)), :color "#A0C8E9"}}})

;; ---------------------------------------------------------------------------
;; Checkers

(def ^:private expected-index-error
  "Server errors an index fault expects: it found the index already in the state it asked for,
  or a restarted server still loading."
  #"already indexed|no such index|^LOADING")

(defn index-checker
  "Every index fault was reached: each of `index-ops` succeeded at least once, and none failed
  with a server error other than finding the index already in the state it asked for.
  Connection errors (kill, pause) are expected.

  And the server published versions that ran index DDL (`index_ddl_publish` in its
  `GRAPH.DEBUG MVCC_STATS`): a run whose statements all failed, or that never reached the
  publish, proves nothing about versioned index DDL. Skipped where the counter is not
  comparable: a server that does not have it (an older image), and a leg with `kill`, which
  resets the counters, so they cover only the time since the last restart."
  []
  (reify checker/Checker
    (check [_ test history opts]
      (let [ops        (filter #(and (= :nemesis (:process %)) (contains? index-ops (:f %))
                                     (some? (:value %)))
                               history)
            done       (frequencies (map :f (filter #(= :done (:value %)) ops)))
            unexpected (filter #(let [v (:value %)]
                                  (and (vector? v) (= [:error :server] (subvec v 0 2))
                                       (not (re-find expected-index-error (str (peek v))))))
                               ops)
            missing    (remove #(pos? (get done % 0)) (sort (keys index-ops)))
            stats      (->> history
                            (filter #(and (= :ok (:type %)) (= :stats (:f %))))
                            (map :value)
                            last)
            counted?   (and (contains? stats :index_ddl_publish)
                            (not (contains? (:faults test) :kill)))
            ddl-seen   (get stats :index_ddl_publish)
            no-publish (and counted? (not (pos? ddl-seen)))]
        {:valid?            (and (empty? missing) (empty? unexpected) (not no-publish))
         :done              done
         :never-done        (vec missing)
         :unexpected-errors (vec (take 5 unexpected))
         :ddl-publishes     (if counted? ddl-seen :unavailable)}))))

(defn rows-checker
  "No transaction may see a key held by more than one node, and none may be left."
  []
  (reify checker/Checker
    (check [_ test history opts]
      (let [multi (filter #(= :rows (first (:error %))) history)
            final (filter #(and (= :ok (:type %)) (= :dups (:f %))) history)
            dups  (mapcat :value final)]
        ;; The final duplicate-key check must have run: a failed one proves nothing.
        {:valid?          (and (empty? multi) (seq final) (empty? dups))
         :dups-checked?   (boolean (seq final))
         :mvcc-stats      (->> history
                               (filter #(and (= :ok (:type %)) (= :stats (:f %))))
                               (map :value)
                               last)
         :multi-row-txns  (count multi)
         :duplicate-keys  (vec dups)
         :examples        (vec (take 5 multi))}))))

(defn txns-only
  "`chk` on the history's :txn operations only."
  [chk]
  (reify checker/Checker
    (check [_ test history opts]
      (checker/check chk test (h/filter-f :txn history) opts))))

;; ---------------------------------------------------------------------------
;; Test

(defn falkordb-test [opts]
  (let [faults   (:faults opts)
        db       (if (:image opts) (DockerServer.) (local-server))
        workload (append/test {:key-count          (:key-count opts)
                               :min-txn-length     1
                               :max-txn-length     (:max-txn-length opts)
                               :max-writes-per-key (:max-writes-per-key opts)
                               :consistency-models [:strict-serializable]})
        pkgs     (cond-> []
                   (some #{:kill :pause} faults)
                   (conj (nc/db-package {:db       db
                                         :faults   (set (filter #{:kill :pause} faults))
                                         :interval (:nemesis-interval opts)
                                         :kill     {:targets [:all]}
                                         :pause    {:targets [:all]}}))
                   (contains? faults :index)
                   (conj (index-package opts)))
        pkg      (nc/compose-packages pkgs)]
    (merge tests/noop-test
           opts
           {:name      (str "falkordb-append"
                            (when (seq faults) (str "-" (str/join "," (map name (sort faults))))))
            :nodes     ["localhost"]
            :ssh       {:dummy? true}
            :data-dir  (.getCanonicalPath (io/file "data"))
            :db        db
            :client    (Client. nil)
            :nemesis   (or (:nemesis pkg) n/noop)
            :checker   (checker/compose
                        (cond-> {:perf       (checker/perf {:nemeses (:perf pkg)})
                                 :timeline   (timeline/html)
                                 :stats      (checker/stats)
                                 :exceptions (checker/unhandled-exceptions)
                                 :elle       (txns-only (:checker workload))
                                 :rows       (rows-checker)}
                          (contains? faults :index) (assoc :index (index-checker))))
            :generator ((:wrap-generator workload)
                        (gen/phases
                         (->> (:generator workload)
                              (gen/stagger (/ (:rate opts)))
                              (gen/nemesis (:generator pkg))
                              (gen/time-limit (:time-limit opts)))
                         (gen/nemesis (:final-generator pkg))
                         (gen/sleep 2)
                         (gen/clients (:final-generator workload))
                         ;; Until it runs: the server may still be loading after a kill.
                         (gen/clients (->> (gen/repeat {:f :dups})
                                           (gen/stagger 1)
                                           (gen/until-ok)
                                           (gen/time-limit 120)))
                         (gen/clients {:f :stats})))})))

(defn- parse-faults [s]
  (->> (str/split s #",") (remove str/blank?) (map keyword) set))

(def cli-opts
  [[nil "--faults FAULTS" "Comma-separated faults: index, pause, kill."
    :default #{} :parse-fn parse-faults]
   [nil "--port PORT" "Server port." :default 6411 :parse-fn parse-long]
   [nil "--image IMAGE" "Run this FalkorDB server image in Docker instead of --server and --module."]
   [nil "--server BIN" "Server binary." :default "/usr/local/bin/valkey-server"]
   [nil "--module PATH" "FalkorDB module." :default (.getCanonicalPath
                (io/file (if (str/includes? (str/lower-case (System/getProperty "os.name")) "mac")
                           "bin/libfalkordb.dylib"
                           "bin/libfalkordb.so")))]
   [nil "--rate HZ" "Client operations per second." :default 500.0 :parse-fn parse-double]
   [nil "--multi-fraction F" "Writes sent inside MULTI/EXEC." :default 0.2 :parse-fn parse-double]
   [nil "--key-count N" "Keys active at once." :default 8 :parse-fn parse-long]
   [nil "--max-txn-length N" "Micro-ops per transaction." :default 4 :parse-fn parse-long]
   [nil "--max-writes-per-key N" "Appends per key before it retires." :default 64 :parse-fn parse-long]
   [nil "--nemesis-interval S" "Seconds between pause/kill faults." :default 5 :parse-fn parse-double]
   [nil "--index-interval S" "Seconds between index faults." :default 0.5 :parse-fn parse-double]
   [nil "--build-batch N" "GRAPH.DEBUG INDEX_BUILD batch." :default 2 :parse-fn parse-long]
   [nil "--build-delay-ms N" "GRAPH.DEBUG INDEX_BUILD delay." :default 2 :parse-fn parse-long]])

(defn -main [& args]
  (cli/run! (merge (cli/single-test-cmd {:test-fn  falkordb-test
                                         :opt-spec cli-opts})
                   (cli/serve-cmd))
            args))
