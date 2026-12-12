#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>
#include <string>
#include "embedding_table.h"
#include "hash_table.h"

namespace py = pybind11;
namespace hashemb {

// ===========================================================================
// OptimizerConfig conversion helpers
// ===========================================================================

inline OptimizerConfig config_from_kwargs(const std::string& opt,
                                           float lr, float beta1,
                                           float beta2, float eps) {
  OptimizerConfig cfg;
  cfg.lr = lr;
  if (opt == "adam") {
    cfg.type = OptimizerConfig::ADAM;
    cfg.beta1 = beta1;
    cfg.beta2 = beta2;
    cfg.eps = eps;
  }
  return cfg;
}

// ===========================================================================
// Probe-distance benchmark (diagnostic).
// Inserts the key range [start, start+n) into a bare HashTable (no embedding
// storage), so it can be run at scales like 1e8 without allocating embeddings.
// Returns the probe-distance distribution (== successful-lookup cost).
// ===========================================================================

inline uint64_t finalize64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline uint64_t splitmix64(uint64_t& state) {
  return finalize64(state += 0x9e3779b97f4a7c15ULL);
}

// `random_mode=true` fills keys with pseudo-random non-negative int64 values
// (via splitmix64) instead of the sequential range [start, start+n), to test
// how a non-uniform-with-stride key distribution affects collisions.
inline py::dict bench_hash_probe_range(int64_t start, int64_t n,
                                        int64_t batch_size,
                                        int64_t initial_capacity,
                                        int64_t hist_cap,
                                        bool random_mode,
                                        bool decoupled,
                                        int64_t n_queries) {
  if (batch_size <= 0) batch_size = 1 << 20;
  if (initial_capacity <= 0) initial_capacity = n;
  if (hist_cap <= 0) hist_cap = 65536;

  HashTable ht(initial_capacity, decoupled);
  std::vector<int64_t> kbuf(static_cast<size_t>(batch_size));
  std::vector<int32_t> slots(static_cast<size_t>(batch_size));

  uint64_t rng_state = static_cast<uint64_t>(start);  // deterministic seed
  auto t0 = std::chrono::steady_clock::now();
  for (int64_t off = 0; off < n; off += batch_size) {
    int64_t m = std::min(batch_size, n - off);
    if (random_mode) {
      for (int64_t i = 0; i < m; ++i) {
        // 63-bit non-negative; HashTable skips negative keys.
        kbuf[i] = static_cast<int64_t>(splitmix64(rng_state) >> 1);
      }
    } else {
      for (int64_t i = 0; i < m; ++i) kbuf[i] = start + off + i;
    }
    ht.find_or_create(kbuf.data(), slots.data(), m);
  }
  auto t1 = std::chrono::steady_clock::now();
  double insert_s = std::chrono::duration<double>(t1 - t0).count();

  // ── Lookup timing: query existing keys in random order (all hits) ──
  // find_only partitions by bucket then probes under shared locks; it does
  // NOT sort or insert, so its cost is dominated by the probe walks. The
  // legacy-vs-decoupled delta therefore isolates the probe-distance effect.
  double lookup_s = -1.0;
  double raw_find_s = -1.0;
  int64_t lookup_miss = 0;
  if (n_queries > 0 && n > 0) {
    std::vector<int64_t> query(static_cast<size_t>(n_queries));
    std::vector<int32_t> qslots(static_cast<size_t>(n_queries));
    uint64_t qstate = 0x12345678ABCDEF01ULL;
    for (int64_t i = 0; i < n_queries; ++i) {
      uint64_t idx = splitmix64(qstate) % static_cast<uint64_t>(n);
      if (random_mode) {
        // Reproduce the idx-th inserted key: output(idx) = finalize(seed+(idx+1)*C).
        uint64_t x = static_cast<uint64_t>(start) +
                     (idx + 1) * 0x9e3779b97f4a7c15ULL;
        query[i] = static_cast<int64_t>(finalize64(x) >> 1);
      } else {
        query[i] = start + static_cast<int64_t>(idx);
      }
    }
    // find_only: partitioned + shared-lock, the "real" pipeline cost.
    auto q0 = std::chrono::steady_clock::now();
    ht.find_only(query.data(), qslots.data(), n_queries);
    auto q1 = std::chrono::steady_clock::now();
    lookup_s = std::chrono::duration<double>(q1 - q0).count();
    for (int64_t i = 0; i < n_queries; ++i)
      if (qslots[i] < 0) ++lookup_miss;

    // raw_find: no partition/sort/locks — pure probe walk in insertion order.
    // Isolates probe+memory cost from pipeline overhead.
    auto r0 = std::chrono::steady_clock::now();
    ht.raw_find(query.data(), qslots.data(), n_queries);
    auto r1 = std::chrono::steady_clock::now();
    raw_find_s = std::chrono::duration<double>(r1 - r0).count();
  }

  ProbeDistanceStats st = ht.probe_distance_stats(hist_cap);

  auto np_hist = py::array_t<int64_t>(static_cast<ssize_t>(st.hist.size()));
  std::memcpy(np_hist.request().ptr, st.hist.data(),
              sizeof(int64_t) * st.hist.size());
  auto np_bsize = py::array_t<int64_t>(static_cast<ssize_t>(st.bucket_size.size()));
  std::memcpy(np_bsize.request().ptr, st.bucket_size.data(),
              sizeof(int64_t) * st.bucket_size.size());
  auto np_bcap = py::array_t<int64_t>(static_cast<ssize_t>(st.bucket_cap.size()));
  std::memcpy(np_bcap.request().ptr, st.bucket_cap.data(),
              sizeof(int64_t) * st.bucket_cap.size());

  py::dict d;
  d["n_entries"] = st.n_entries;
  d["num_entries"] = ht.num_entries();
  d["max_dist"] = st.max_dist;
  d["mean_dist"] = st.mean_dist;
  d["hist"] = np_hist;
  d["hist_cap"] = hist_cap;
  d["bucket_size"] = np_bsize;
  d["bucket_cap"] = np_bcap;
  d["insert_s"] = insert_s;
  d["lookup_s"] = lookup_s;
  d["raw_find_s"] = raw_find_s;
  d["lookup_miss"] = lookup_miss;
  d["n_queries"] = n_queries;
  return d;
}

// ===========================================================================
// Python wrapper
// ===========================================================================

class PyHashEmbedding {
 public:
  PyHashEmbedding(int64_t initial_capacity, int32_t embedding_dim,
                  const std::string& opt = "sgd",
                  float lr = 0.01f,
                  float beta1 = 0.9f, float beta2 = 0.999f,
                  float eps = 1e-8f, int64_t block_size = 10'000'000,
                  float initial_scale = 0.0f)
      : table_(initial_capacity, embedding_dim,
               config_from_kwargs(opt, lr, beta1, beta2, eps),
               block_size, initial_scale) {}

  // ── Lookup ──────────────────────────────────────────────────────────

  py::tuple lookup_and_gather(py::array_t<int64_t> keys) {
    py::buffer_info buf = keys.request();
    int64_t n = buf.shape[0];
    auto* keys_ptr = static_cast<const int64_t*>(buf.ptr);

    auto embeddings = make_float_array(n, table_.embedding_dim());
    auto slot_indices = py::array_t<int32_t>(static_cast<ssize_t>(n));

    auto* emb_ptr = static_cast<float*>(embeddings.request().ptr);
    auto* slot_ptr = static_cast<int32_t*>(slot_indices.request().ptr);

    table_.lookup_and_gather(keys_ptr, emb_ptr, slot_ptr, n);
    return py::make_tuple(embeddings, slot_indices);
  }

  py::array_t<float> lookup_existing(py::array_t<int64_t> keys) {
    py::buffer_info buf = keys.request();
    int64_t n = buf.shape[0];
    auto* keys_ptr = static_cast<const int64_t*>(buf.ptr);

    auto embeddings = make_float_array(n, table_.embedding_dim());
    auto* emb_ptr = static_cast<float*>(embeddings.request().ptr);

    table_.lookup_existing(keys_ptr, emb_ptr, n);
    return embeddings;
  }

  py::array_t<int32_t> find_or_create(py::array_t<int64_t> keys) {
    py::buffer_info buf = keys.request();
    int64_t n = buf.shape[0];
    auto* keys_ptr = static_cast<const int64_t*>(buf.ptr);

    auto slot_indices = py::array_t<int32_t>(static_cast<ssize_t>(n));
    auto* slot_ptr = static_cast<int32_t*>(slot_indices.request().ptr);

    table_.find_or_create(keys_ptr, slot_ptr, n);
    return slot_indices;
  }

  py::array_t<float> lookup(py::array_t<int32_t> slot_indices) {
    py::buffer_info buf = slot_indices.request();
    int64_t n = buf.shape[0];
    auto* slot_ptr = static_cast<const int32_t*>(buf.ptr);

    auto embeddings = make_float_array(n, table_.embedding_dim());
    auto* emb_ptr = static_cast<float*>(embeddings.request().ptr);

    table_.lookup(slot_ptr, emb_ptr, n);
    return embeddings;
  }

  // ── Gradient / Optimiser ────────────────────────────────────────────

  void scatter_add_grad(py::array_t<int32_t> slot_indices,
                        py::array_t<float> grads) {
    py::buffer_info si_buf = slot_indices.request();
    py::buffer_info g_buf = grads.request();
    int64_t n = si_buf.shape[0];
    table_.scatter_add_grad(
        static_cast<const int32_t*>(si_buf.ptr),
        static_cast<const float*>(g_buf.ptr), n);
  }

  void step() { table_.step(); }
  void zero_grad() { table_.zero_grad(); }

  // ── Binary save / load ────────────────────────────────────────

  int64_t save(const std::string& path,
            uint32_t min_count = 0,
            uint32_t max_idle_steps = 0,
            const std::string& combine = "") const {
    return table_.save(path, min_count, max_idle_steps, combine);
  }
  void load(const std::string& path) { table_.load(path); }

  py::dict export_arrays() {
    std::vector<int64_t> keys;
    std::vector<float> embeddings;
    table_.export_key_weight_arrays(keys, embeddings);

    return make_export_dict(keys, embeddings);
  }

  py::dict export_bucket_arrays(int bucket_idx) {
    std::vector<int64_t> keys;
    std::vector<float> embeddings;
    table_.export_bucket_key_weight_arrays(bucket_idx, keys, embeddings);

    return make_export_dict(keys, embeddings);
  }

  // ── Serialisation ───────────────────────────────────────────────────

  py::dict state_dict() {
    std::vector<int64_t> keys;
    std::vector<int32_t> slots;
    std::vector<float> weight, grad, m, v;
    int64_t t = 0;
    std::string opt_type;

    table_.state_dict_arrays(keys, slots, weight, grad, m, v, t, opt_type);

    int64_t n = static_cast<int64_t>(keys.size());
    int32_t D = table_.embedding_dim();

    auto np_keys   = py::array_t<int64_t>(static_cast<ssize_t>(n));
    auto np_slots  = py::array_t<int32_t>(static_cast<ssize_t>(n));
    auto np_weight = make_float_array(n, D);
    auto np_grad   = make_float_array(n, D);
    auto np_m      = make_float_array(n, D);
    auto np_v      = make_float_array(n, D);

    std::memcpy(np_keys.request().ptr,   keys.data(),   sizeof(int64_t) * n);
    std::memcpy(np_slots.request().ptr,  slots.data(),  sizeof(int32_t) * n);
    std::memcpy(np_weight.request().ptr, weight.data(), sizeof(float) * n * D);
    std::memcpy(np_grad.request().ptr,   grad.data(),   sizeof(float) * n * D);
    std::memcpy(np_m.request().ptr,      m.data(),      sizeof(float) * n * D);
    std::memcpy(np_v.request().ptr,      v.data(),      sizeof(float) * n * D);

    py::dict d;
    d["keys"]       = np_keys;
    d["slots"]      = np_slots;
    d["weight"]     = np_weight;
    d["grad"]       = np_grad;
    d["m"]          = np_m;
    d["v"]          = np_v;
    d["t"]          = py::int_(t);
    d["opt_type"]   = py::str(opt_type);
    d["dim"]        = py::int_(table_.embedding_dim());
    return d;
  }

  void load_state_dict(py::dict d) {
    auto np_keys   = d["keys"].cast<py::array_t<int64_t>>();
    auto np_slots  = d["slots"].cast<py::array_t<int32_t>>();
    auto np_weight = d["weight"].cast<py::array_t<float>>();
    auto np_grad   = d["grad"].cast<py::array_t<float>>();
    auto np_m      = d["m"].cast<py::array_t<float>>();
    auto np_v      = d["v"].cast<py::array_t<float>>();
    int64_t t      = d["t"].cast<int64_t>();
    std::string opt_type = d["opt_type"].cast<std::string>();
    int64_t n = np_keys.request().size;

    table_.load_state_dict_arrays(
        n,
        static_cast<const int64_t*>(np_keys.request().ptr),
        static_cast<const int32_t*>(np_slots.request().ptr),
        static_cast<const float*>(np_weight.request().ptr),
        static_cast<const float*>(np_grad.request().ptr),
        static_cast<const float*>(np_m.request().ptr),
        static_cast<const float*>(np_v.request().ptr),
        t, opt_type);
  }

  // ── Accessors ───────────────────────────────────────────────────────

  int64_t capacity() const { return table_.initial_capacity(); }
  int32_t embedding_dim() const { return table_.embedding_dim(); }
  int64_t num_entries() const { return table_.num_entries(); }

  // Profiling: last C++ operation duration in microseconds.
  int64_t last_find_or_create_us() const { return table_.last_find_or_create_us(); }
  int64_t last_lookup_us() const { return table_.last_lookup_us(); }
  int64_t last_scatter_add_grad_us() const { return table_.last_scatter_add_grad_us(); }
  int64_t last_step_us() const { return table_.last_step_us(); }

 private:
  EmbeddingTable table_;

  static py::array_t<float> make_float_array(int64_t n, int32_t d) {
    std::vector<ssize_t> shape = {static_cast<ssize_t>(n), static_cast<ssize_t>(d)};
    return py::array_t<float>(shape);
  }

  py::dict make_export_dict(const std::vector<int64_t>& keys,
                            const std::vector<float>& embeddings) const {
    int64_t n = static_cast<int64_t>(keys.size());
    int32_t D = table_.embedding_dim();

    auto np_keys = py::array_t<int64_t>(static_cast<ssize_t>(n));
    auto np_embeddings = make_float_array(n, D);

    if (n > 0) {
      std::memcpy(np_keys.request().ptr, keys.data(), sizeof(int64_t) * n);
      std::memcpy(np_embeddings.request().ptr, embeddings.data(), sizeof(float) * n * D);
    }

    py::dict d;
    d["keys"] = np_keys;
    d["embeddings"] = np_embeddings;
    return d;
  }
};

}  // namespace hashemb

PYBIND11_MODULE(_hashemb_cpp, m) {
  m.doc() = "HashEmb C++ extension";

  // Diagnostic: probe-distance distribution for a bare hash table (no
  // embedding storage). Inserts keys [start, start+n) and reports the
  // distance-from-home histogram (== successful-lookup probe cost).
  m.def("bench_hash_probe_range", &hashemb::bench_hash_probe_range,
        py::arg("start"), py::arg("n"),
        py::arg("batch_size") = 0,
        py::arg("initial_capacity") = 0,
        py::arg("hist_cap") = 65536,
        py::arg("random_mode") = false,
        py::arg("decoupled") = false,
        py::arg("n_queries") = 0);

  py::class_<hashemb::PyHashEmbedding>(m, "HashEmbeddingTable")
      .def(py::init<int64_t, int32_t, std::string, float, float, float, float, int64_t, float>(),
           py::arg("capacity"), py::arg("embedding_dim"),
           py::arg("optimizer") = "sgd",
           py::arg("lr") = 0.01f,
           py::arg("beta1") = 0.9f,
           py::arg("beta2") = 0.999f,
           py::arg("eps") = 1e-8f,
           py::arg("block_size") = 10'000'000,
           py::arg("initial_scale") = 0.0f)

      // Lookup
      .def("lookup_and_gather", &hashemb::PyHashEmbedding::lookup_and_gather,
           py::arg("keys"))
      .def("find_or_create", &hashemb::PyHashEmbedding::find_or_create,
           py::arg("keys"))
      .def("lookup", &hashemb::PyHashEmbedding::lookup,
           py::arg("slot_indices"))
      .def("lookup_existing", &hashemb::PyHashEmbedding::lookup_existing,
           py::arg("keys"))

      // Optimizer
      .def("scatter_add_grad", &hashemb::PyHashEmbedding::scatter_add_grad,
           py::arg("slot_indices"), py::arg("grads"))
      .def("step", &hashemb::PyHashEmbedding::step)
      .def("zero_grad", &hashemb::PyHashEmbedding::zero_grad)

      // Serialization
      .def("state_dict", &hashemb::PyHashEmbedding::state_dict)
      .def("load_state_dict", &hashemb::PyHashEmbedding::load_state_dict,
           py::arg("state_dict"))

      // Binary save/load (bucket-by-bucket, zero extra memory)
      .def("save", &hashemb::PyHashEmbedding::save,
           py::arg("path"),
           py::arg("min_count") = 0,
           py::arg("max_idle_steps") = 0,
           py::arg("combine") = "")
      .def("load", &hashemb::PyHashEmbedding::load, py::arg("path"))
      .def("export_arrays", &hashemb::PyHashEmbedding::export_arrays)
      .def("export_bucket_arrays", &hashemb::PyHashEmbedding::export_bucket_arrays,
           py::arg("bucket_idx"))

      // Properties
      .def_property_readonly("capacity", &hashemb::PyHashEmbedding::capacity)
      .def_property_readonly("embedding_dim", &hashemb::PyHashEmbedding::embedding_dim)
      .def_property_readonly("num_entries", &hashemb::PyHashEmbedding::num_entries)
      .def_property_readonly("last_find_or_create_us", &hashemb::PyHashEmbedding::last_find_or_create_us)
      .def_property_readonly("last_lookup_us", &hashemb::PyHashEmbedding::last_lookup_us)
      .def_property_readonly("last_scatter_add_grad_us", &hashemb::PyHashEmbedding::last_scatter_add_grad_us)
      .def_property_readonly("last_step_us", &hashemb::PyHashEmbedding::last_step_us);
}
