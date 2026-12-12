#pragma once

#include <atomic>
#include <cstdint>
#include <shared_mutex>
#include <cstring>
#include <vector>
#include <utility>

namespace hashemb {

constexpr int kNumBuckets = 16;
constexpr int32_t kMaxLoadNumerator = 3;
constexpr int32_t kMaxLoadDenominator = 4;  // grow before load factor exceeds 0.75

/// SplitMix64 finaliser: a fast full-avalanche 64-bit mixer.
inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/// Home slot within a bucket.
/// `decoupled=false` (legacy): home = key & mask — reuses the same low bits as
/// the bucket selector (key & 0xF), so home ≡ bucket (mod 16) and the effective
/// home space is only capacity/16.
/// `decoupled=true`: home = mix64(key) & mask — independent of the bucket bits.
inline int32_t home_of(int64_t key, int32_t mask, bool decoupled) {
  if (decoupled) {
    return static_cast<int32_t>(mix64(static_cast<uint64_t>(key)) &
                                static_cast<uint64_t>(mask));
  }
  return static_cast<int32_t>(static_cast<int64_t>(key) & mask);
}

/// Per-bucket data for Robin Hood open-addressing hash map.
struct Bucket {
  std::vector<int64_t> keys;           // [capacity]; -1 = empty
  std::vector<int32_t> slot_indices;   // [capacity]
  std::vector<int32_t> dists;          // [capacity]; probe distance from home
  int32_t capacity = 0;                // allocated capacity
  int32_t size = 0;                    // live entries
  bool decoupled_home = false;         // see home_of()
  mutable std::shared_mutex mtx;

  Bucket() = default;
  Bucket(const Bucket&) = delete;
  Bucket& operator=(const Bucket&) = delete;

  // No destructor needed — vectors handle cleanup automatically.

  void allocate(int32_t cap);
  bool insert(int64_t key, int32_t slot_idx);
  const int32_t* find(int64_t key) const;
  void grow();  // double capacity and rehash all entries
  bool has_insert_capacity(int64_t additional = 1) const;
};

/// Probe-distance distribution across all live entries.
/// `dists[i]` already stores each entry's distance from its home slot, which
/// equals the number of probes a successful lookup performs to find that key.
/// So scanning it yields the lookup-cost distribution with zero hot-path cost.
struct ProbeDistanceStats {
  int64_t n_entries = 0;       // live entries measured
  int64_t max_dist = 0;        // worst probe distance seen
  double mean_dist = 0.0;      // average probe distance
  // hist[d] = count with dist == d for d < hist_cap;
  // hist[hist_cap] = count with dist >= hist_cap (overflow bin).
  std::vector<int64_t> hist;
  std::vector<int64_t> bucket_size;  // live entries per bucket
  std::vector<int64_t> bucket_cap;   // capacity per bucket
};

/// 16-way sharded hash map: feat_id → slot_index.
/// Buckets auto-grow when full; no hard capacity limit.
class HashTable {
 public:
  explicit HashTable(int64_t initial_capacity_hint,
                     bool decoupled_home = false);
  ~HashTable() = default;

  HashTable(const HashTable&) = delete;
  HashTable& operator=(const HashTable&) = delete;

  int64_t find_or_create(const int64_t* keys, int32_t* slot_indices, int64_t n);

  /// Find existing keys without creating.  Unknown keys → slot_indices[i] = -1.
  void find_only(const int64_t* keys, int32_t* slot_indices, int64_t n) const;

  /// Get all (key, slot_index) pairs currently stored.
  std::vector<std::pair<int64_t, int32_t>> dump() const;

  /// Get entries in a single bucket (avoids allocating a vector for all 16 buckets).
  std::vector<std::pair<int64_t, int32_t>> dump_bucket(int bucket_idx) const;

  /// Bulk-insert pre-existing entries (used when loading a checkpoint).
  /// Keys must NOT already exist.  Returns number of entries inserted.
  int64_t bulk_insert(const int64_t* keys, const int32_t* slots, int64_t n);

  /// Direct batch insert for cold-start load. All keys must hash to bucket_idx
  /// and must NOT already exist. One lock, no per-key lookup.
  /// Returns starting slot index; key[i] -> slot = return + i.
  int32_t insert_all(int bucket_idx, const int64_t* keys, int64_t n);

  int64_t num_entries() const { return num_entries_.load(std::memory_order_relaxed); }

  /// Diagnostics: histogram of per-entry probe distances (see ProbeDistanceStats).
  ProbeDistanceStats probe_distance_stats(int64_t hist_cap = 65536) const;

  /// Diagnostics: raw single-key probe loop with NO partition/sort/locking.
  /// Used to isolate the pure probe+memory cost (benchmark only, not thread-safe).
  void raw_find(const int64_t* keys, int32_t* slot_indices, int64_t n) const;

 private:
  Bucket buckets_[kNumBuckets];
  std::atomic<int64_t> num_entries_{0};
};

inline int32_t next_pow2(int32_t x) {
  if (x <= 1) return 2;
  int32_t v = x - 1;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1;
}

}  // namespace hashemb
