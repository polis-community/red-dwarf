(require '[polismath.math.clusters :as clusters]
         '[polismath.math.named-matrix :as nm]
         '[clojure.core.matrix :as matrix]
         '[cheshire.core :as json])

(defn max-k-fn [data max-max-k]
  (min max-max-k (+ 2 (int (/ (count (nm/rownames data)) 12)))))

(defn run-one [{:keys [pids xy]}]
  ;; Same steps as conversation.clj :base-clusters .. :group-clusterings-silhouettes,
  ;; with no last-clusters (cold start).
  (let [proj (nm/named-matrix pids [:x :y] (matrix/matrix xy))
        base (sort-by :id (clusters/kmeans proj 100 :max-iters 100))
        base-proj (clusters/xy-clusters-to-nmat2 base)
        bucket-dists (clusters/named-dist-matrix base-proj)
        weights (into {} (map (fn [c] [(:id c) (count (:members c))]) base))
        ks (range 2 (inc (max-k-fn base-proj 5)))
        groups (into {} (for [k ks]
                          [k (sort-by :id (clusters/kmeans base-proj k :weights weights))]))
        sils (into {} (for [[k g] groups] [k (clusters/silhouette bucket-dists g)]))
        simplify (fn [cs] (map (fn [c] {:id (:id c) :members (vec (:members c)) :center (vec (:center c))}) cs))]
    {:base (simplify base)
     :groups (into {} (for [[k g] groups] [k (simplify g)]))
     :silhouettes sils
     :best-k (apply max-key sils (keys groups))}))

(let [[in-path out-path] *command-line-args*
      data (json/parse-string (slurp in-path) true)]
  (spit out-path (json/generate-string (into {} (for [[k v] data] [k (run-one v)]))))
  (println "wrote" out-path))
