#include "hash_table.h"
#include "thread_pool.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace hashemb {

// ---------------------------------------------------------------------------
// Bucket
// ---------------------------------------------------------------------------

void Bucket::allocate(int32_t cap) {
  capacity = cap;
  keys.assign(cap, -1LL);          // -1 = empty
  slot_indices.resize(cap);        // 0-initialised, insert() will overwrite
  dists.assign(cap, 0);            // probe distance 0
}

bool Bucket::insert(int64_t key, int32_t slot_idx) {
  if (!has_insert_capacity()) return false;

  int32_t mask = capacity - 1;
  int32_t home = home_of(key, mask, decoupled_home);
  int32_t idx = home;
  int32_t probe_dist = 0;

  int64_t curr_key = key;
  int32_t curr_slot = slot_idx;
  int32_t curr_dist = 0;

  while (true) {
    if (keys[idx] == -1) {
      // Empty slot — place here.
      keys[idx] = curr_key;
      slot_indices[idx] = curr_slot;
      dists[idx] = curr_dist;
      ++size;
      return true;
    }

    // Robin Hood: if current entry is closer to home, swap.
    if (dists[idx] < curr_dist) {
      // Swap.
      std::swap(keys[idx], curr_key);
      std::swap(slot_indices[idx], curr_slot);
      std::swap(dists[idx], curr_dist);
    }

    ++probe_dist;
    ++curr_dist;
    idx = (home + probe_dist) & mask;
  }
}

bool Bucket::has_insert_capacity(int64_t additional) const {
  return (static_cast<int64_t>(size) + additional) * kMaxLoadDenominator <=
         static_cast<int64_t>(capacity) * kMaxLoadNumerator;
}

void Bucket::grow() {
  // Guard against int32_t overflow.
  int32_t new_cap;
  if (capacity > std::numeric_limits<int32_t>::max() / 2) {
    throw std::overflow_error("Bucket capacity overflow in grow()");
  }
  new_cap = capacity * 2;

  // Local vectors: if any allocation throws, previously allocated ones
  // are automatically destroyed — no leak.
  std::vector<int64_t> new_keys(new_cap, -1LL);
  std::vector<int32_t> new_slots(new_cap);
  std::vector<int32_t> new_dists(new_cap, 0);

  int32_t new_mask = new_cap - 1;

  for (int32_t i = 0; i < capacity; ++i) {
    if (keys[i] == -1) continue;

    int64_t key = keys[i];
    int32_t slot = slot_indices[i];
    int32_t home = home_of(key, new_mask, decoupled_home);
    int32_t idx = home;
    int32_t probe_dist = 0;

    while (true) {
      if (new_keys[idx] == -1) {
        new_keys[idx] = key;
        new_slots[idx] = slot;
        new_dists[idx] = probe_dist;
        break;
      }
      if (new_dists[idx] < probe_dist) {
        std::swap(new_keys[idx], key);
        std::swap(new_slots[idx], slot);
        std::swap(new_dists[idx], probe_dist);
      }
      ++probe_dist;
      idx = (home + probe_dist) & new_mask;
    }
  }

  // Commit — noexcept (vector move is noexcept, integral assignments noexcept).
  keys = std::move(new_keys);
  slot_indices = std::move(new_slots);
  dists = std::move(new_dists);
  capacity = new_cap;
  // size stays the same
}

const int32_t* Bucket::find(int64_t key) const {
  int32_t mask = capacity - 1;
  int32_t home = home_of(key, mask, decoupled_home);
  int32_t idx = home;
  int32_t probe_dist = 0;

  while (true) {
    if (keys[idx] == -1) return nullptr;
    if (dists[idx] < static_cast<int32_t>(probe_dist)) return nullptr;
    if (keys[idx] == key) return &slot_indices[idx];

    ++probe_dist;
    idx = (home + probe_dist) & mask;
  }
}

// ---------------------------------------------------------------------------
// HashTable
// ---------------------------------------------------------------------------

HashTable::HashTable(int64_t initial_capacity_hint, bool decoupled_home) {
  // Per-bucket capacity = ceil(initial_capacity_hint / 16), rounded to power-of-2.
  int64_t per_bucket = (initial_capacity_hint + kNumBuckets - 1) / kNumBuckets;
  // Size for target max load factor.
  per_bucket = (per_bucket * kMaxLoadDenominator + kMaxLoadNumerator - 1) /
               kMaxLoadNumerator;
  per_bucket = next_pow2(static_cast<int32_t>(per_bucket + 1));

  for (int i = 0; i < kNumBuckets; ++i) {
    buckets_[i].decoupled_home = decoupled_home;
    buckets_[i].allocate(static_cast<int32_t>(per_bucket));
  }
}

int64_t HashTable::find_or_create(const int64_t* keys, int32_t* slot_indices, int64_t n) {
  // ── Step 1: Partition keys by bucket ─────────────────────────────
  // bucket_groups[b] = vector of (original_index, key) for keys that
  // hash to bucket b.  Negative keys are handled inline.
  struct IndexedKey { int64_t idx; int64_t key; };
  std::vector<IndexedKey> bucket_groups[kNumBuckets];
  for (int b = 0; b < kNumBuckets; ++b) {
    bucket_groups[b].reserve(static_cast<size_t>(n / kNumBuckets + 16));
  }

  for (int64_t i = 0; i < n; ++i) {
    int64_t key = keys[i];
    if (key < 0) {
      slot_indices[i] = -1;
      continue;
    }
    int b = static_cast<int>(key & 0xF);
    bucket_groups[b].push_back({i, key});
  }

  // ── Step 2: Process each bucket in parallel ─────────────────────
  // Each bucket has its own mutex, so 16 buckets can be processed
  // concurrently.  slot_indices[] writes are non-overlapping (each key
  // hashes to exactly one bucket).  num_entries_ is already atomic.
  std::atomic<int64_t> new_count{0};

  ThreadPool::instance().parallel_for(kNumBuckets, [&](size_t b) {
    auto& group = bucket_groups[b];
    if (group.empty()) return;

    // Sort by key to group duplicates together (replaces unordered_map
    // dedup — avoids per-key heap node allocation).
    std::sort(group.begin(), group.end(),
              [](const IndexedKey& a, const IndexedKey& b) {
                return a.key < b.key;
              });

    // Build unique-key ranges: each range covers all entries in group[]
    // that share the same key.  slot is filled in Pass 1/2 below.
    struct KeyRange { int64_t key; int64_t start; int64_t end; int32_t slot; };
    std::vector<KeyRange> ranges;
    ranges.reserve(group.size() / 2 + 1);
    int64_t i = 0;
    while (i < static_cast<int64_t>(group.size())) {
      int64_t start = i;
      int64_t key = group[i].key;
      while (i < static_cast<int64_t>(group.size()) && group[i].key == key)
        ++i;
      ranges.push_back({key, start, i, -1});
    }

    // ── Pass 1: shared (read) lock, resolve all existing keys
    std::vector<int64_t> pending;  // indices into ranges[] needing insertion
    {
      std::shared_lock lock(buckets_[b].mtx);
      for (int64_t ri = 0; ri < static_cast<int64_t>(ranges.size()); ++ri) {
        const int32_t* found = buckets_[b].find(ranges[ri].key);
        if (found) {
          ranges[ri].slot = *found;
        } else {
          pending.push_back(ri);
        }
      }
    }  // shared_lock released

    // ── Pass 2: exclusive (write) lock, insert new keys in batch
    if (!pending.empty()) {
      std::unique_lock lock(buckets_[b].mtx);
      for (int64_t ri : pending) {
        // Double-check (another thread may have inserted between passes)
        const int32_t* found = buckets_[b].find(ranges[ri].key);
        if (found) {
          ranges[ri].slot = *found;
          continue;
        }

        int32_t new_slot = static_cast<int32_t>(
            num_entries_.fetch_add(1, std::memory_order_acq_rel));

        while (!buckets_[b].insert(ranges[ri].key, new_slot)) {
          buckets_[b].grow();
        }
        ranges[ri].slot = new_slot;
        new_count.fetch_add(1, std::memory_order_relaxed);
      }
    }

    // ── Backfill: write slot_indices for all original indices
    for (const auto& r : ranges) {
      for (int64_t j = r.start; j < r.end; ++j) {
        slot_indices[group[j].idx] = r.slot;
      }
    }
  });

  return new_count.load(std::memory_order_relaxed);
}

void HashTable::find_only(const int64_t* keys, int32_t* slot_indices, int64_t n) const {
  // Partition keys by bucket, then process each bucket under a single
  // shared lock (16 locks total instead of one per key).
  struct IndexedKey { int64_t idx; int64_t key; };
  std::vector<IndexedKey> bucket_groups[kNumBuckets];
  for (int b = 0; b < kNumBuckets; ++b) {
    bucket_groups[b].reserve(static_cast<size_t>(n / kNumBuckets + 16));
  }

  for (int64_t i = 0; i < n; ++i) {
    int64_t key = keys[i];
    if (key < 0) {
      slot_indices[i] = -1;
      continue;
    }
    int b = static_cast<int>(key & 0xF);
    bucket_groups[b].push_back({i, key});
  }

  // Process each bucket in parallel (read-only, shared locks only).
  ThreadPool::instance().parallel_for(kNumBuckets, [&](size_t b) {
    auto& group = bucket_groups[b];
    if (group.empty()) return;

    std::shared_lock lock(buckets_[b].mtx);
    for (const auto& ik : group) {
      const int32_t* found = buckets_[b].find(ik.key);
      slot_indices[ik.idx] = found ? *found : -1;
    }
  });
}

std::vector<std::pair<int64_t, int32_t>> HashTable::dump() const {
  std::vector<std::pair<int64_t, int32_t>> result;
  result.reserve(num_entries_.load(std::memory_order_relaxed));
  for (int b = 0; b < kNumBuckets; ++b) {
    std::shared_lock lock(buckets_[b].mtx);
    for (int32_t i = 0; i < buckets_[b].capacity; ++i) {
      if (buckets_[b].keys[i] != -1) {
        result.emplace_back(buckets_[b].keys[i], buckets_[b].slot_indices[i]);
      }
    }
  }
  return result;
}

std::vector<std::pair<int64_t, int32_t>> HashTable::dump_bucket(int bucket_idx) const {
  std::vector<std::pair<int64_t, int32_t>> result;
  std::shared_lock lock(buckets_[bucket_idx].mtx);
  result.reserve(buckets_[bucket_idx].size);
  for (int32_t i = 0; i < buckets_[bucket_idx].capacity; ++i) {
    if (buckets_[bucket_idx].keys[i] != -1) {
      result.emplace_back(buckets_[bucket_idx].keys[i], buckets_[bucket_idx].slot_indices[i]);
    }
  }
  return result;
}

int64_t HashTable::bulk_insert(const int64_t* keys, const int32_t* slots,
                                int64_t n) {
  int64_t inserted = 0;
  for (int64_t i = 0; i < n; ++i) {
    int64_t key = keys[i];
    int32_t slot = slots[i];
    int b = static_cast<int>(key & 0xF);
    std::unique_lock lock(buckets_[b].mtx);
    // Only insert if key doesn't already exist (idempotent load).
    const int32_t* found = buckets_[b].find(key);
    if (found) continue;
    // Auto-grow if full and retry.
    while (!buckets_[b].insert(key, slot)) {
      buckets_[b].grow();
    }
    ++inserted;
  }
  num_entries_.fetch_add(inserted, std::memory_order_acq_rel);
  return inserted;
}

int32_t HashTable::insert_all(int bucket_idx, const int64_t* keys, int64_t n) {
  int32_t start_slot = static_cast<int32_t>(
      num_entries_.fetch_add(n, std::memory_order_acq_rel));
  Bucket& bucket = buckets_[bucket_idx];
  std::unique_lock lock(bucket.mtx);

  int32_t before_size = bucket.size;
  int32_t before_cap  = bucket.capacity;
  double before_lf = before_cap > 0 ? (double)before_size / before_cap : 0.0;

  // Pre-grow to final capacity to avoid per-insert grow/rehash.
  int32_t needed = bucket.size + static_cast<int32_t>(n);
  int64_t target_cells =
      (static_cast<int64_t>(needed) * kMaxLoadDenominator + kMaxLoadNumerator - 1) /
      kMaxLoadNumerator;
  int32_t target = next_pow2(static_cast<int32_t>(target_cells + 1));
  int32_t grows = 0;
  while (bucket.capacity < target) {
    bucket.grow();
    ++grows;
  }

  std::fprintf(stderr,
      "[load] bucket %d insert_all: existing=%d cap=%d->%d lf=%.2f"
      "  new=%ld  target=%d  grows=%d\n",
      bucket_idx, before_size, before_cap, bucket.capacity,
      before_lf, (long)n, target, grows);

  int64_t fail_count = 0;
  for (int64_t i = 0; i < n; ++i) {
    int32_t slot = start_slot + static_cast<int32_t>(i);
    if (!bucket.insert(keys[i], slot)) {
      ++fail_count;
      bucket.grow();
    }
  }
  if (fail_count > 0) {
    std::fprintf(stderr,
        "[load] bucket %d WARNING: %ld/%ld inserts needed extra grow"
        " (final cap=%d)\n",
        bucket_idx, (long)fail_count, (long)n, bucket.capacity);
  }
  return start_slot;
}

void HashTable::raw_find(const int64_t* keys, int32_t* slot_indices, int64_t n) const {
  for (int64_t i = 0; i < n; ++i) {
    int64_t k = keys[i];
    int b = static_cast<int>(k & 0xF);
    const int32_t* found = buckets_[b].find(k);
    slot_indices[i] = found ? *found : -1;
  }
}

ProbeDistanceStats HashTable::probe_distance_stats(int64_t hist_cap) const {
  if (hist_cap <= 0) hist_cap = 65536;
  ProbeDistanceStats st;
  st.hist.assign(static_cast<size_t>(hist_cap + 1), 0);
  st.bucket_size.assign(kNumBuckets, 0);
  st.bucket_cap.assign(kNumBuckets, 0);

  int64_t total = 0;
  int64_t max_dist = 0;
  double sum = 0.0;

  for (int b = 0; b < kNumBuckets; ++b) {
    std::shared_lock lock(buckets_[b].mtx);
    const Bucket& bk = buckets_[b];
    st.bucket_cap[b] = bk.capacity;
    int64_t live = 0;
    for (int32_t i = 0; i < bk.capacity; ++i) {
      if (bk.keys[i] == -1) continue;
      ++live;
      int32_t d = bk.dists[i];
      if (d < 0) d = 0;
      if (d > max_dist) max_dist = d;
      sum += d;
      int64_t bin = (d < hist_cap) ? d : hist_cap;
      st.hist[bin]++;
    }
    st.bucket_size[b] = live;
    total += live;
  }

  st.n_entries = total;
  st.max_dist = max_dist;
  st.mean_dist = (total > 0) ? (sum / static_cast<double>(total)) : 0.0;
  return st;
}

}  // namespace hashemb
